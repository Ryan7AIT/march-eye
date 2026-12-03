"""Fine-tune DINOv3 with metric learning so lookalike SKUs separate.

Quick experiment script: is fine-tuning the right path?

Training data (SKU = (packaging, sku_id), same folder layout as the gallery):
    data/single_products/{bottle|can|carton}/{sku_id}/*.jpg     (default)
    + optional extra folders via --extra (e.g. data/train)

NEVER train on data/eval. Any training image whose bytes are identical to a
file under data/eval is skipped automatically (leak guard).

Recipe:
  * freeze the backbone, unfreeze only the last N transformer blocks (+ final norm)
  * P x K batches (P SKUs, K crops each). --sampler legacy: about half the SKUs
    share a brand. --sampler catalog: size siblings (same flavor, other volume)
    and flavor siblings (same volume, other flavor) are forced into each batch
    using sku_attributes.py
  * --loss supcon (default): supervised contrastive loss on the L2-normalized CLS token
  * --loss supcon+arcface / supcon+cosface: adds a class-centre margin head
    (s=30, m=0.35) so each SKU keeps a minimum cosine gap to its siblings
  * shelf-like augmentation (blur, glare, color, small crop/rotation; no flips)

Output is a regular Hugging Face folder, so the existing scripts accept it:
    python train_embedder.py --out runs/dinov3_ft
    python train_embedder.py --sampler catalog --out runs/dinov3_sampler
    python train_embedder.py --sampler catalog --loss supcon+arcface --out runs/dinov3_sampler_arcface
    python eval_similarity.py --dinov3-model runs/dinov3_ft
    python benchmark_stage2.py --models today=runs/dinov3_ft new=runs/dinov3_sampler
    python embed_gallery.py --model runs/dinov3_ft --out gallery_ft

eval_similarity.py re-embeds the gallery with whatever model you pass, so you
do not need to rebuild gallery/ just to evaluate.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import random
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageFilter
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from tqdm import tqdm

from embed_gallery import (
    DINOV3_MODEL,
    IMAGE_EXTENSIONS,
    PACKAGING_CLASSES,
    canvas_for_patch,
    letterbox_rect,
    patch_size_of,
    resolve_model_id,
)
from sku_attributes import (
    DEFAULT_CATALOG_CSV,
    SkuAttributes,
    build_sibling_groups,
    classify_pair_relationship,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Metric-learning fine-tune of DINOv3.")
    p.add_argument("--source", type=Path, default=Path("data/single_products"))
    p.add_argument("--extra", type=Path, nargs="*", default=[], help="More SKU-layout folders")
    p.add_argument("--eval-dir", type=Path, default=Path("data/eval"), help="Leak guard only")
    p.add_argument("--model", default=DINOV3_MODEL)
    p.add_argument("--out", type=Path, default=Path("runs/dinov3_ft"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--steps", type=int, default=300, help="Optimizer steps")
    p.add_argument("--skus-per-batch", type=int, default=8, help="P")
    p.add_argument("--imgs-per-sku", type=int, default=4, help="K")
    p.add_argument("--unfreeze-blocks", type=int, default=4, help="Last N blocks to train")
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--temperature", type=float, default=0.07)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--workers", type=int, default=0, help="0 is safest on Windows")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-amp", action="store_true", help="Disable fp16 autocast")

    g = p.add_argument_group("batch sampler")
    g.add_argument(
        "--sampler",
        choices=("legacy", "catalog"),
        default="legacy",
        help="legacy: half the SKUs share a brand. catalog: force size + flavor siblings "
        "(from data/catalog.csv and folder names) into the same batch",
    )
    g.add_argument(
        "--sibling-mode",
        choices=tuple(SIBLING_SLOT_FRACTIONS),
        default="both",
        help="Which sibling types the catalog sampler forces into batches",
    )
    g.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG_CSV, help="data/catalog.csv")

    g = p.add_argument_group("loss")
    g.add_argument(
        "--loss",
        choices=("supcon", "arcface", "cosface", "supcon+arcface", "supcon+cosface"),
        default="supcon",
        help="supcon is the original recipe; +arcface/+cosface adds a per-SKU class-centre "
        "margin head (training only, the saved checkpoint is unchanged in format)",
    )
    g.add_argument("--scale", type=float, default=30.0, help="Margin head scale s")
    g.add_argument("--arc-margin", type=float, default=0.35, help="Margin m (0.3-0.4 typical)")
    g.add_argument("--margin-weight", type=float, default=0.5,
                   help="Weight of the margin loss when combined with supcon")
    g.add_argument("--head-lr", type=float, default=1e-3, help="Learning rate of the class centres")
    g.add_argument("--sub-centers", type=int, default=1, help="Centres per SKU (sub-center ArcFace)")
    g.add_argument("--no-head-warmstart", action="store_true",
                   help="Random centre init instead of per-SKU mean embeddings of the base model")
    return p.parse_args()


# ---------------------------------------------------------------------- #
# Data


def file_md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_train(roots: list[Path], eval_dir: Path) -> list[tuple[Path, int]]:
    eval_hashes: set[str] = set()
    if eval_dir.is_dir():
        for p in eval_dir.rglob("*"):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
                eval_hashes.add(file_md5(p))

    products: dict[tuple[str, str], list[Path]] = defaultdict(list)
    leaked = 0
    for root in roots:
        for packaging in PACKAGING_CLASSES:
            class_dir = root / packaging
            if not class_dir.is_dir():
                continue
            for sku_dir in sorted(d for d in class_dir.iterdir() if d.is_dir()):
                for p in sorted(sku_dir.iterdir()):
                    if not (p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS):
                        continue
                    if eval_hashes and file_md5(p) in eval_hashes:
                        leaked += 1
                        continue
                    products[(sku_dir.name, packaging)].append(p)
    if leaked:
        logging.warning("Skipped %d training images identical to eval files", leaked)
    if not products:
        raise FileNotFoundError(f"No training images under {roots}")

    items: list[tuple[Path, int]] = []
    for label, key in enumerate(sorted(products)):
        for p in products[key]:
            items.append((p, label))
    return items


def family_of(sku_id: str, packaging: str) -> str:
    """Rough family for hard negatives: packaging + brand token (legacy sampler)."""
    return f"{packaging}:{sku_id.split('_')[0]}"


class _PxKSampler:
    """Shared P x K batch machinery plus sibling-pair statistics.

    Subclasses implement ``choose_labels()`` (P SKU labels for one batch). The
    statistics (how many size-sibling / flavor-sibling SKU pairs ended up in the
    same batch) are tracked for every sampler so the legacy and catalog
    samplers can be compared on the same scale in ``train_info.json``.
    """

    def __init__(
        self,
        labels: list[int],
        keys: list[tuple[str, str]],
        p: int,
        k: int,
        steps: int,
        seed: int,
        catalog_path: Path | None = DEFAULT_CATALOG_CSV,
    ):
        self.by_label: dict[int, list[int]] = defaultdict(list)
        for idx, lab in enumerate(labels):
            self.by_label[lab].append(idx)
        self.p, self.k, self.steps = p, k, steps
        self.rng = random.Random(seed)
        self.labels = sorted(self.by_label)
        self.keys = keys
        self.sibling_info = build_sibling_groups(keys, catalog_path)
        self.attrs: list[SkuAttributes] = self.sibling_info["attributes"]
        self.stats = {
            "batches": 0,
            "size_sibling_pairs": 0,
            "flavor_sibling_pairs": 0,
            "batches_with_size_pair": 0,
            "batches_with_flavor_pair": 0,
        }

    def __len__(self) -> int:
        return self.steps

    def choose_labels(self) -> list[int]:
        raise NotImplementedError

    def _record(self, chosen: list[int]) -> None:
        size_pairs = flavor_pairs = 0
        uniq = sorted(set(chosen))
        for i, a in enumerate(uniq):
            for b in uniq[i + 1 :]:
                rel = classify_pair_relationship(self.attrs[a], self.attrs[b])
                if rel == "size_sibling":
                    size_pairs += 1
                elif rel == "flavor_sibling":
                    flavor_pairs += 1
        self.stats["batches"] += 1
        self.stats["size_sibling_pairs"] += size_pairs
        self.stats["flavor_sibling_pairs"] += flavor_pairs
        self.stats["batches_with_size_pair"] += int(size_pairs > 0)
        self.stats["batches_with_flavor_pair"] += int(flavor_pairs > 0)

    def summary(self) -> dict:
        n = max(self.stats["batches"], 1)
        return {
            **self.stats,
            "avg_size_sibling_pairs_per_batch": round(self.stats["size_sibling_pairs"] / n, 3),
            "avg_flavor_sibling_pairs_per_batch": round(self.stats["flavor_sibling_pairs"] / n, 3),
        }

    def _expand(self, chosen: list[int]) -> list[int]:
        batch: list[int] = []
        for lab in chosen:
            pool = self.by_label[lab]
            if len(pool) >= self.k:
                batch += self.rng.sample(pool, self.k)
            else:  # few photos: repeat, augmentation makes each view differ
                batch += [self.rng.choice(pool) for _ in range(self.k)]
        return batch

    def _fill_random(self, chosen: list[int]) -> list[int]:
        need = self.p - len(chosen)
        if need > 0:
            taken = set(chosen)
            rest = [lab for lab in self.labels if lab not in taken]
            chosen = chosen + self.rng.sample(rest, min(need, len(rest)))
        return chosen[: self.p]

    def __iter__(self):
        for _ in range(self.steps):
            chosen = self.choose_labels()
            self._record(chosen)
            yield self._expand(chosen)


class SkuBatchSampler(_PxKSampler):
    """Legacy sampler: about half the SKUs in a batch share one brand family."""

    def __init__(self, labels, keys, p, k, steps, seed, catalog_path: Path | None = DEFAULT_CATALOG_CSV):
        super().__init__(labels, keys, p, k, steps, seed, catalog_path)
        self.by_family: dict[str, list[int]] = defaultdict(list)
        for lab in self.labels:
            sku, pack = keys[lab]
            self.by_family[family_of(sku, pack)].append(lab)
        self.families = [f for f, v in self.by_family.items() if len(v) >= 2]

    def choose_labels(self) -> list[int]:
        chosen: list[int] = []
        if self.families:
            fam = self.by_family[self.rng.choice(self.families)]
            chosen += self.rng.sample(fam, min(len(fam), max(2, self.p // 2)))
        return self._fill_random(chosen)


# Share of the P SKU slots reserved per sibling type, by --sibling-mode.
SIBLING_SLOT_FRACTIONS = {
    "both": (0.30, 0.40),  # (size slot, flavor slot); the rest is diversity
    "size": (0.50, 0.0),
    "flavor": (0.0, 0.60),
}


class CatalogBatchSampler(_PxKSampler):
    """P x K sampler that forces confusable catalog siblings into the same batch.

    Each batch of P SKUs is assembled from three slots:
      * size slot    - one SKU per volume of the same (packaging, brand, line,
                       flavor), e.g. Ramy orange 1.25 L next to Ramy orange 2 L
      * flavor slot  - SKUs of one (packaging, brand, line, volume) family,
                       preferring flavors that share tokens with an anchor
                       (orange_peche vs orange_abricot vs orange_banane)
      * diversity    - random other SKUs so the batch still has easy negatives
    """

    def __init__(
        self,
        labels,
        keys,
        p,
        k,
        steps,
        seed,
        sibling_mode: str = "both",
        catalog_path: Path | None = DEFAULT_CATALOG_CSV,
    ):
        if sibling_mode not in SIBLING_SLOT_FRACTIONS:
            raise ValueError(f"sibling_mode must be one of {sorted(SIBLING_SLOT_FRACTIONS)}")
        super().__init__(labels, keys, p, k, steps, seed, catalog_path)
        self.sibling_mode = sibling_mode
        present = set(self.labels)
        self.size_groups = [
            [lab for lab in idxs if lab in present]
            for idxs in self.sibling_info["size_sibling_groups"].values()
        ]
        self.size_groups = [g for g in self.size_groups if len(g) >= 2]
        self.flavor_groups = [
            [lab for lab in idxs if lab in present]
            for idxs in self.sibling_info["flavor_sibling_groups"].values()
        ]
        self.flavor_groups = [g for g in self.flavor_groups if len(g) >= 2]

        frac_size, frac_flavor = SIBLING_SLOT_FRACTIONS[sibling_mode]
        self.n_size = self._slot_size(frac_size) if self.size_groups else 0
        self.n_flavor = self._slot_size(frac_flavor) if self.flavor_groups else 0
        while self.n_size + self.n_flavor > self.p:
            if self.n_flavor >= self.n_size and self.n_flavor > 0:
                self.n_flavor -= 1
            else:
                self.n_size -= 1

    def _slot_size(self, fraction: float) -> int:
        if fraction <= 0 or self.p < 2:
            return 0
        return min(self.p, max(2, round(fraction * self.p)))

    def _pick_size_slot(self, n: int, taken: set[int]) -> list[int]:
        picked: list[int] = []
        for _ in range(4):
            if len(picked) >= n:
                break
            group = self.rng.choice(self.size_groups)
            by_volume: dict[int | None, list[int]] = defaultdict(list)
            for lab in group:
                if lab not in taken and lab not in picked:
                    by_volume[self.attrs[lab].volume_ml].append(lab)
            volumes = list(by_volume)
            if len(volumes) < 2:
                continue
            self.rng.shuffle(volumes)
            for vol in volumes[: n - len(picked)]:
                picked.append(self.rng.choice(by_volume[vol]))
        return picked

    def _pick_flavor_slot(self, n: int, taken: set[int]) -> list[int]:
        for _ in range(8):
            group = [lab for lab in self.rng.choice(self.flavor_groups) if lab not in taken]
            if len(group) < 2:
                continue
            anchor = self.rng.choice(group)
            anchor_tokens = set(self.attrs[anchor].flavor_tokens)
            others = [lab for lab in group if lab != anchor]
            self.rng.shuffle(others)  # random tie-break before the stable sort
            others.sort(
                key=lambda lab: len(anchor_tokens & set(self.attrs[lab].flavor_tokens)),
                reverse=True,
            )
            return [anchor] + others[: n - 1]
        return []

    def choose_labels(self) -> list[int]:
        chosen: list[int] = []
        if self.n_size:
            chosen += self._pick_size_slot(self.n_size, set(chosen))
        if self.n_flavor:
            chosen += self._pick_flavor_slot(self.n_flavor, set(chosen))
        return self._fill_random(chosen)


class RandomBlur:
    def __init__(self, p: float = 0.4, max_radius: float = 1.8):
        self.p, self.max_radius = p, max_radius

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() < self.p:
            return img.filter(ImageFilter.GaussianBlur(random.uniform(0.3, self.max_radius)))
        return img


class RandomGlare:
    """Soft bright blob, imitates shelf lighting / plastic reflections."""

    def __init__(self, p: float = 0.3):
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return img
        w, h = img.size
        arr = np.asarray(img).astype(np.float32)
        cx, cy = random.uniform(0, w), random.uniform(0, h)
        sigma = random.uniform(0.15, 0.4) * max(w, h)
        yy, xx = np.mgrid[0:h, 0:w]
        blob = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma**2)))
        arr = arr + blob[..., None] * random.uniform(40, 120)
        return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


class RandomDownscale:
    """Low-resolution shelf crops: shrink then upsample."""

    def __init__(self, p: float = 0.4):
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return img
        w, h = img.size
        s = random.uniform(0.3, 0.8)
        small = img.resize((max(8, int(w * s)), max(8, int(h * s))), Image.BILINEAR)
        return small.resize((w, h), Image.BICUBIC)


class SkuDataset(Dataset):
    def __init__(self, items: list[tuple[Path, int]], width: int, height: int, mean, std,
                 augment: bool = True):
        self.items = items
        self.augment = augment
        self.width, self.height = width, height
        self.mean = torch.tensor(mean).view(3, 1, 1)
        self.std = torch.tensor(std).view(3, 1, 1)
        self.aug = T.Compose(
            [
                # mild geometry: keep label/volume text visible, no flips (they break text)
                T.RandomAffine(degrees=4, translate=(0.04, 0.04), scale=(0.9, 1.1)),
                T.ColorJitter(brightness=0.35, contrast=0.35, saturation=0.3, hue=0.02),
                RandomGlare(),
                RandomDownscale(),
                RandomBlur(),
            ]
        )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        path, label = self.items[idx]
        img = Image.open(path).convert("RGB")
        w, h = img.size
        if self.augment:
            # random border trim, imitates imperfect detector boxes
            l, r = int(w * random.uniform(0, 0.06)), int(w * random.uniform(0, 0.06))
            t, b = int(h * random.uniform(0, 0.04)), int(h * random.uniform(0, 0.04))
            if w - l - r > 8 and h - t - b > 8:
                img = img.crop((l, t, w - r, h - b))
            img = self.aug(img)
        img = letterbox_rect(img, self.width, self.height)
        x = torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1).float() / 255.0
        x = (x - self.mean) / self.std
        return x, label


# ---------------------------------------------------------------------- #
# Model + loss


def freeze_all_but_last_blocks(model, n_blocks: int) -> list[str]:
    total = int(model.config.num_hidden_layers)
    first = total - n_blocks
    trainable: list[str] = []
    for name, param in model.named_parameters():
        train = False
        parts = name.split(".")
        if name.startswith("norm."):
            train = True  # final layernorm
        elif "layer" in parts:  # e.g. model.layer.11.attention.k_proj.weight
            i = parts.index("layer") + 1
            train = i < len(parts) and parts[i].isdigit() and int(parts[i]) >= first
        param.requires_grad = train
        if train:
            trainable.append(name)
    if not trainable:
        raise RuntimeError("Nothing to train; check the parameter names of this checkpoint.")
    return trainable


def supcon_loss(z: torch.Tensor, labels: torch.Tensor, temperature: float) -> torch.Tensor:
    sim = (z @ z.T) / temperature
    n = z.shape[0]
    eye = torch.eye(n, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(eye, float("-inf"))
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    pos = (labels[:, None] == labels[None, :]) & ~eye
    has_pos = pos.any(dim=1)
    mean_log_pos = (log_prob.masked_fill(~pos, 0.0)).sum(dim=1) / pos.sum(dim=1).clamp(min=1)
    return -(mean_log_pos[has_pos]).mean()


class MarginClassifierHead(nn.Module):
    """ArcFace / CosFace head: one learnable unit-norm centre per SKU.

    ``forward(z, labels)`` returns scaled logits where the true class has the
    margin applied, so ``F.cross_entropy(logits, labels)`` demands
    ``cos(z, centre_y) - m`` (CosFace) or ``cos(theta_y + m)`` (ArcFace) to beat
    every other centre. With ``sub_centers > 1`` each SKU owns several centres
    and the best one counts (sub-center ArcFace). Only used during training.
    """

    def __init__(
        self,
        num_classes: int,
        embed_dim: int,
        kind: str = "arcface",
        scale: float = 30.0,
        margin: float = 0.35,
        sub_centers: int = 1,
    ):
        super().__init__()
        if kind not in ("arcface", "cosface"):
            raise ValueError(f"kind must be arcface or cosface, got {kind!r}")
        if sub_centers < 1:
            raise ValueError("sub_centers must be >= 1")
        self.num_classes, self.kind = num_classes, kind
        self.scale, self.margin, self.sub_centers = scale, margin, sub_centers
        self.weight = nn.Parameter(torch.randn(num_classes * sub_centers, embed_dim) * 0.02)
        # ArcFace constants (cos(theta + m) stays monotonic past theta + m > pi)
        self.cos_m, self.sin_m = math.cos(margin), math.sin(margin)
        self.threshold = math.cos(math.pi - margin)
        self.mm = math.sin(math.pi - margin) * margin

    @torch.no_grad()
    def warm_start(self, centers: torch.Tensor, noise: float = 0.02) -> None:
        """Initialise centres from per-SKU mean embeddings, shape (num_classes, dim)."""
        centers = F.normalize(centers.float(), dim=-1)
        rep = centers.repeat_interleave(self.sub_centers, dim=0)
        if self.sub_centers > 1:  # break the symmetry between the sub-centres
            rep = F.normalize(rep + noise * torch.randn_like(rep), dim=-1)
        self.weight.copy_(rep.to(self.weight.device))

    def cosine(self, z: torch.Tensor) -> torch.Tensor:
        """(B, num_classes) cosine to the best centre of every SKU."""
        cos = F.normalize(z, dim=-1) @ F.normalize(self.weight, dim=-1).T
        if self.sub_centers > 1:
            cos = cos.view(z.shape[0], self.num_classes, self.sub_centers).max(dim=2).values
        return cos

    def forward(self, z: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        cos = self.cosine(z)
        onehot = F.one_hot(labels, self.num_classes).bool()
        if self.kind == "cosface":
            return self.scale * torch.where(onehot, cos - self.margin, cos)
        cos = cos.clamp(-1 + 1e-6, 1 - 1e-6)
        sin = torch.sqrt(1.0 - cos * cos)
        phi = cos * self.cos_m - sin * self.sin_m  # cos(theta + m)
        phi = torch.where(cos > self.threshold, phi, cos - self.mm)
        return self.scale * torch.where(onehot, phi, cos)


def margin_loss(head: MarginClassifierHead, z: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(head(z, labels), labels)


def parse_loss_spec(spec: str) -> tuple[bool, str | None]:
    """``'supcon+arcface'`` -> (use_supcon=True, margin_kind='arcface')."""
    parts = spec.split("+")
    use_supcon = "supcon" in parts
    kinds = [p for p in parts if p in ("arcface", "cosface")]
    if not use_supcon and not kinds:
        raise ValueError(f"Unknown loss spec {spec!r}")
    return use_supcon, (kinds[0] if kinds else None)


@torch.no_grad()
def compute_label_centers(
    model, dataset: "SkuDataset", num_classes: int, device: str, use_amp: bool, batch_size: int = 16
) -> torch.Tensor:
    """Mean L2-normalised CLS embedding per SKU, no augmentation (head warm start)."""
    was_training = model.training
    model.eval()
    sums: torch.Tensor | None = None
    counts = torch.zeros(num_classes)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    for x, y in tqdm(loader, desc="Class centres"):
        with torch.autocast(device_type="cuda" if device.startswith("cuda") else "cpu",
                            dtype=torch.float16, enabled=use_amp):
            cls = model(pixel_values=x.to(device)).last_hidden_state[:, 0]
        z = F.normalize(cls.float(), dim=-1).cpu()
        if sums is None:
            sums = torch.zeros(num_classes, z.shape[1])
        sums.index_add_(0, y, z)
        counts.index_add_(0, y, torch.ones(len(y)))
    model.train(was_training)
    assert sums is not None
    return F.normalize(sums / counts.clamp(min=1).unsqueeze(1), dim=-1)


def batch_recall_at_1(z: torch.Tensor, labels: torch.Tensor) -> float:
    """How often a crop's nearest neighbor in the batch is the same SKU."""
    sim = z @ z.T
    sim.fill_diagonal_(float("-inf"))
    nearest = sim.argmax(dim=1)
    return float((labels[nearest] == labels).float().mean().item())


def plot_training(rows: list[dict], out_png: Path) -> None:
    """Loss, learning rate and in-batch recall@1 vs step."""
    if not rows:
        return
    steps = [r["step"] for r in rows]
    fig, (ax_loss, ax_rec) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

    ax_loss.plot(steps, [r["loss"] for r in rows], color="#90caf9", alpha=0.6, label="loss (per step)")
    ax_loss.plot(steps, [r["ema_loss"] for r in rows], color="#1565c0", linewidth=2, label="loss (smoothed)")
    ax_loss.set_ylabel("contrastive loss")
    ax_loss.set_title("Training loss (lower is better)")
    ax_loss.grid(alpha=0.3)
    ax_lr = ax_loss.twinx()
    ax_lr.plot(steps, [r["lr"] for r in rows], color="#fb8c00", linestyle="--", label="learning rate")
    ax_lr.set_ylabel("learning rate")
    h1, l1 = ax_loss.get_legend_handles_labels()
    h2, l2 = ax_lr.get_legend_handles_labels()
    ax_loss.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8)

    window = min(25, len(rows))
    rec = np.array([r["batch_recall1"] for r in rows], dtype=np.float32)
    smooth = np.convolve(rec, np.ones(window) / window, mode="valid")
    ax_rec.plot(steps, rec, color="#a5d6a7", alpha=0.6, label="in-batch recall@1")
    ax_rec.plot(steps[window - 1 :], smooth, color="#2e7d32", linewidth=2, label=f"{window}-step average")
    ax_rec.set_ylim(-0.02, 1.02)
    ax_rec.set_ylabel("recall@1")
    ax_rec.set_xlabel("step")
    ax_rec.set_title("Is the nearest crop in the batch the same SKU? (higher is better)")
    ax_rec.grid(alpha=0.3)
    ax_rec.legend(loc="lower right", fontsize=8)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=120)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        logging.warning("CUDA unavailable; falling back to cpu (this will be slow)")
        device = "cpu"
    use_amp = device.startswith("cuda") and not args.no_amp

    from transformers import AutoImageProcessor, AutoModel

    model_id = resolve_model_id(args.model)
    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id).to(device)
    width, height = canvas_for_patch(patch_size_of(model))

    trainable = freeze_all_but_last_blocks(model, args.unfreeze_blocks)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logging.info("Trainable: %d tensors, %.1fM params (last %d blocks + norm)",
                 len(trainable), n_train / 1e6, args.unfreeze_blocks)

    items = collect_train([args.source, *args.extra], args.eval_dir)
    labels = [lab for _, lab in items]
    # Rebuild readable keys in label order for family grouping
    keys: dict[int, tuple[str, str]] = {}
    for path, lab in items:
        keys[lab] = (path.parent.name, path.parent.parent.name)
    key_list = [keys[i] for i in range(len(keys))]
    sizes = defaultdict(int)
    for lab in labels:
        sizes[lab] += 1
    logging.info("Train: %d images, %d SKUs (%d with a single image)",
                 len(items), len(keys), sum(1 for v in sizes.values() if v == 1))

    dataset = SkuDataset(items, width, height, processor.image_mean, processor.image_std)
    if args.sampler == "catalog":
        sampler = CatalogBatchSampler(
            labels, key_list, args.skus_per_batch, args.imgs_per_sku, args.steps, args.seed,
            sibling_mode=args.sibling_mode, catalog_path=args.catalog,
        )
        logging.info(
            "Catalog sampler (%s): %d size-sibling groups, %d flavor families; "
            "slots per batch: %d size, %d flavor, %d diverse",
            args.sibling_mode, len(sampler.size_groups), len(sampler.flavor_groups),
            sampler.n_size, sampler.n_flavor,
            args.skus_per_batch - sampler.n_size - sampler.n_flavor,
        )
    else:
        sampler = SkuBatchSampler(labels, key_list, args.skus_per_batch, args.imgs_per_sku,
                                  args.steps, args.seed, catalog_path=args.catalog)
    loader = DataLoader(dataset, batch_sampler=sampler, num_workers=args.workers,
                        pin_memory=device.startswith("cuda"))

    use_supcon, margin_kind = parse_loss_spec(args.loss)
    head: MarginClassifierHead | None = None
    backbone_params = [p for p in model.parameters() if p.requires_grad]
    param_groups = [{"params": backbone_params, "lr": args.lr, "base_lr": args.lr,
                     "weight_decay": args.weight_decay}]
    if margin_kind is not None:
        embed_dim = int(model.config.hidden_size)
        head = MarginClassifierHead(
            len(keys), embed_dim, kind=margin_kind, scale=args.scale,
            margin=args.arc_margin, sub_centers=args.sub_centers,
        ).to(device)
        if not args.no_head_warmstart:
            plain = SkuDataset(items, width, height, processor.image_mean, processor.image_std,
                               augment=False)
            head.warm_start(compute_label_centers(model, plain, len(keys), device, use_amp))
            logging.info("Margin head warm-started from per-SKU mean embeddings")
        # centres live on the unit sphere, so no weight decay
        param_groups.append({"params": list(head.parameters()), "lr": args.head_lr,
                             "base_lr": args.head_lr, "weight_decay": 0.0})
        logging.info("Loss: %s (%s s=%.1f m=%.2f, weight %.2f, %d centre(s)/SKU)",
                     args.loss, margin_kind, args.scale, args.arc_margin,
                     args.margin_weight if use_supcon else 1.0, args.sub_centers)
    else:
        logging.info("Loss: supcon (T=%.3f)", args.temperature)
    optimizer = torch.optim.AdamW(param_groups)
    clip_params = [p for g in param_groups for p in g["params"]]

    def lr_factor(step: int) -> float:
        if step < args.warmup:
            return (step + 1) / args.warmup
        prog = (step - args.warmup) / max(1, args.steps - args.warmup)
        return 0.5 * (1 + float(np.cos(np.pi * prog)))

    def lr_at(step: int) -> float:
        return args.lr * lr_factor(step)

    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    model.train()
    ema = None
    args.out.mkdir(parents=True, exist_ok=True)
    log_rows: list[dict] = []
    log_fields = ["step", "loss", "ema_loss", "lr", "batch_recall1", "supcon_loss", "margin_loss"]
    csv_file = (args.out / "loss.csv").open("w", encoding="utf-8", newline="")
    csv_writer = csv.DictWriter(csv_file, fieldnames=log_fields)
    csv_writer.writeheader()
    pbar = tqdm(enumerate(loader), total=args.steps, desc="Training")
    for step, (x, y) in pbar:
        factor = lr_factor(step)
        for g in optimizer.param_groups:
            g["lr"] = g["base_lr"] * factor
        x, y = x.to(device, non_blocking=True), y.to(device)
        with torch.autocast(device_type="cuda" if device.startswith("cuda") else "cpu",
                            dtype=torch.float16, enabled=use_amp):
            cls = model(pixel_values=x).last_hidden_state[:, 0]
        z = F.normalize(cls.float(), dim=-1)
        supcon_val = margin_val = 0.0
        loss = z.new_zeros(())
        if use_supcon:
            sc = supcon_loss(z, y, args.temperature)
            supcon_val = float(sc.item())
            loss = loss + sc
        if head is not None:
            ml = margin_loss(head, z, y)
            margin_val = float(ml.item())
            loss = loss + (args.margin_weight * ml if use_supcon else ml)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(clip_params, 1.0)
        scaler.step(optimizer)
        scaler.update()
        loss_val = float(loss.item())
        ema = loss_val if ema is None else 0.95 * ema + 0.05 * loss_val
        recall = batch_recall_at_1(z.detach(), y)
        row = {
            "step": step + 1,
            "loss": round(loss_val, 6),
            "ema_loss": round(ema, 6),
            "lr": lr_at(step),
            "batch_recall1": round(recall, 4),
            "supcon_loss": round(supcon_val, 6),
            "margin_loss": round(margin_val, 6),
        }
        log_rows.append(row)
        csv_writer.writerow(row)
        pbar.set_postfix(loss=f"{ema:.3f}", rec=f"{recall:.2f}", lr=f"{lr_at(step):.1e}")
        if (step + 1) % 25 == 0:
            csv_file.flush()
            plot_training(log_rows, args.out / "loss.png")  # refresh while training

    csv_file.close()
    plot_training(log_rows, args.out / "loss.png")
    logging.info("Wrote %s and %s", args.out / "loss.csv", args.out / "loss.png")

    model.eval()
    model.save_pretrained(args.out)
    processor.save_pretrained(args.out)
    (args.out / "train_info.json").write_text(
        json.dumps(
            {
                "base_model": model_id,
                "steps": args.steps,
                "skus_per_batch": args.skus_per_batch,
                "imgs_per_sku": args.imgs_per_sku,
                "unfreeze_blocks": args.unfreeze_blocks,
                "lr": args.lr,
                "temperature": args.temperature,
                "loss": args.loss,
                "margin_head": None
                if head is None
                else {
                    "kind": margin_kind,
                    "scale": args.scale,
                    "margin": args.arc_margin,
                    "margin_weight": args.margin_weight if use_supcon else 1.0,
                    "head_lr": args.head_lr,
                    "sub_centers": args.sub_centers,
                    "warm_start": not args.no_head_warmstart,
                },
                "sampler": args.sampler,
                "sibling_mode": args.sibling_mode if args.sampler == "catalog" else None,
                "sampler_stats": sampler.summary(),
                "train_images": len(items),
                "train_skus": len(keys),
                "final_ema_loss": None if not log_rows else log_rows[-1]["ema_loss"],
                "final_batch_recall1": None
                if not log_rows
                else round(float(np.mean([r["batch_recall1"] for r in log_rows[-50:]])), 4),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    logging.info("Saved fine-tuned model to %s", args.out)
    print()
    print("Next, evaluate it (re-embeds the gallery with the new model):")
    print(f"  python eval_similarity.py --dinov3-model {args.out.as_posix()}")
    print("Or compare against today's model side by side:")
    print(f"  python benchmark_stage2.py --models today=runs/dinov3_ft new={args.out.as_posix()}")


if __name__ == "__main__":
    main()
