import math
import unittest
from collections import Counter

import torch
import torch.nn.functional as F

from sku_attributes import (
    build_sibling_groups,
    classify_pair_relationship,
    parse_sku_name,
    parse_volume_token,
)
from train_embedder import (
    CatalogBatchSampler,
    MarginClassifierHead,
    SkuBatchSampler,
    margin_loss,
    parse_loss_spec,
)


class SkuAttributeTests(unittest.TestCase):
    def test_volume_tokens(self) -> None:
        self.assertEqual(parse_volume_token("125l"), 1250)
        self.assertEqual(parse_volume_token("125"), 1250)
        self.assertEqual(parse_volume_token("1.25l"), 1250)
        self.assertEqual(parse_volume_token("2l"), 2000)
        self.assertEqual(parse_volume_token("1ml"), 1000)  # folder typo for 1 L
        self.assertEqual(parse_volume_token("300ml"), 300)
        self.assertEqual(parse_volume_token("25cl"), 250)
        self.assertEqual(parse_volume_token("20cl"), 200)
        self.assertIsNone(parse_volume_token("orange"))

    def test_typo_variants_share_canonical_flavor(self) -> None:
        a = parse_sku_name("ramy_125l_orange_bannane", "bottle")
        b = parse_sku_name("ramy_2l_orange_banane", "bottle")
        self.assertEqual((a.volume_ml, b.volume_ml), (1250, 2000))
        self.assertEqual(a.flavor, b.flavor)
        self.assertEqual(classify_pair_relationship(a, b), "size_sibling")

        ananas = {
            parse_sku_name(s, "bottle").flavor
            for s in ("ramy_125l_annans", "ramy_2l_annanas", "ramy_25cl_annans")
        }
        self.assertEqual(len(ananas), 1)

        cocktail = {
            parse_sku_name(s, "bottle").flavor
            for s in ("ramy_125l_coctail_tropical", "ramy_300ml_coctain_tropical")
        }
        self.assertEqual(len(cocktail), 1)

    def test_line_and_brand(self) -> None:
        milky = parse_sku_name("ramy_300ml_milky_fraise", "bottle")
        plain = parse_sku_name("ramy_300ml_fraise", "bottle")
        self.assertEqual(milky.line, "milky")
        self.assertEqual(milky.flavor, plain.flavor)
        self.assertEqual(classify_pair_relationship(milky, plain), "same_brand_other_line")
        self.assertEqual(
            classify_pair_relationship(plain, parse_sku_name("rouiba_1l_orange", "bottle")),
            "other_brand",
        )

    def test_flavor_sibling_and_duplicate(self) -> None:
        orange = parse_sku_name("ramy_125l_orange", "bottle")
        peche = parse_sku_name("ramy_125l_orange_peche", "bottle")
        self.assertEqual(classify_pair_relationship(orange, peche), "flavor_sibling")
        dup_a = parse_sku_name("ramy_1l_orange", "carton")
        dup_b = parse_sku_name("ramy_orange_1l", "carton")
        self.assertEqual(classify_pair_relationship(dup_a, dup_b), "duplicate_sku_folder")

    def test_sibling_groups(self) -> None:
        keys = [
            ("ramy_125l_orange", "bottle"),
            ("ramy_2l_orange", "bottle"),
            ("ramy_125l_orange_peche", "bottle"),
            ("ramy_125l_mangue", "bottle"),
            ("rouiba_1l_orange", "bottle"),
        ]
        info = build_sibling_groups(keys, catalog_path=None)
        size_groups = [sorted(v) for v in info["size_sibling_groups"].values()]
        self.assertEqual(size_groups, [[0, 1]])
        flavor_groups = [sorted(v) for v in info["flavor_sibling_groups"].values()]
        self.assertEqual(flavor_groups, [[0, 2, 3]])


def _synthetic_catalog(images_per_sku: int = 3):
    """Ramy bottles in two sizes plus unrelated brands; returns (labels, keys)."""
    skus = [
        "ramy_125l_orange",
        "ramy_2l_orange",
        "ramy_125l_orange_peche",
        "ramy_2l_orange_peche",
        "ramy_125l_orange_abricot",
        "ramy_125l_mangue",
        "ramy_300ml_orange",
        "ramy_300ml_peche",
        "ramy_300ml_milky_fraise",
        "ramy_300ml_milky_mango",
        "rouiba_1l_orange",
        "rouiba_1l_ananas",
        "frutty_1l_orange",
        "frutty_1l_annans",
        "ifruit_1l_mangue",
        "ifruit_1l_citron",
        "shweps_300ml",
        "tchina",
    ]
    keys = [(s, "bottle") for s in skus]
    labels = [lab for lab in range(len(keys)) for _ in range(images_per_sku)]
    return labels, keys


class CatalogSamplerTests(unittest.TestCase):
    P, K, STEPS = 6, 2, 60

    def _catalog(self, mode: str = "both") -> CatalogBatchSampler:
        labels, keys = _synthetic_catalog()
        return CatalogBatchSampler(
            labels, keys, self.P, self.K, self.STEPS, seed=0, sibling_mode=mode, catalog_path=None
        )

    def test_batch_shape_and_label_balance(self) -> None:
        labels, _ = _synthetic_catalog()
        sampler = self._catalog()
        batches = list(sampler)
        self.assertEqual(len(batches), self.STEPS)
        for batch in batches:
            self.assertEqual(len(batch), self.P * self.K)
            counts = Counter(labels[i] for i in batch)
            self.assertEqual(len(counts), self.P)  # P distinct SKUs
            self.assertTrue(all(c == self.K for c in counts.values()))

    def test_every_batch_has_both_sibling_types(self) -> None:
        sampler = self._catalog("both")
        list(sampler)
        stats = sampler.summary()
        self.assertEqual(stats["batches"], self.STEPS)
        self.assertEqual(stats["batches_with_size_pair"], self.STEPS)
        self.assertEqual(stats["batches_with_flavor_pair"], self.STEPS)

    def test_sibling_modes(self) -> None:
        size_only = self._catalog("size")
        list(size_only)
        self.assertEqual(size_only.n_flavor, 0)
        self.assertEqual(size_only.summary()["batches_with_size_pair"], self.STEPS)

        flavor_only = self._catalog("flavor")
        list(flavor_only)
        self.assertEqual(flavor_only.n_size, 0)
        self.assertEqual(flavor_only.summary()["batches_with_flavor_pair"], self.STEPS)

    def test_size_slot_spans_two_volumes(self) -> None:
        sampler = self._catalog("size")
        for _ in range(30):
            chosen = sampler.choose_labels()
            volumes_by_flavor: dict[str, set] = {}
            for lab in chosen:
                a = sampler.attrs[lab]
                volumes_by_flavor.setdefault(a.flavor, set()).add(a.volume_ml)
            self.assertTrue(any(len(v) >= 2 for v in volumes_by_flavor.values()))

    def test_catalog_beats_legacy_on_sibling_pairs(self) -> None:
        labels, keys = _synthetic_catalog()
        catalog = self._catalog("both")
        legacy = SkuBatchSampler(labels, keys, self.P, self.K, self.STEPS, seed=0, catalog_path=None)
        list(catalog)
        list(legacy)
        c, l = catalog.summary(), legacy.summary()
        self.assertGreater(c["avg_size_sibling_pairs_per_batch"], l["avg_size_sibling_pairs_per_batch"])
        self.assertGreaterEqual(c["batches_with_size_pair"], l["batches_with_size_pair"])

    def test_invalid_mode_rejected(self) -> None:
        labels, keys = _synthetic_catalog()
        with self.assertRaises(ValueError):
            CatalogBatchSampler(labels, keys, 6, 2, 1, 0, sibling_mode="nope", catalog_path=None)

    def test_catalog_without_siblings_still_fills_batches(self) -> None:
        keys = [("ramy_125l_orange", "bottle"), ("rouiba_1l_ananas", "bottle"), ("shweps_300ml", "bottle")]
        labels = [0, 1, 2]
        sampler = CatalogBatchSampler(labels, keys, 3, 1, 5, seed=1, catalog_path=None)
        self.assertEqual((sampler.n_size, sampler.n_flavor), (0, 0))
        for batch in sampler:
            self.assertEqual(sorted(batch), [0, 1, 2])


class MarginHeadTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)

    def _head(self, kind: str, margin: float = 0.35, sub_centers: int = 1) -> MarginClassifierHead:
        return MarginClassifierHead(4, 8, kind=kind, scale=30.0, margin=margin, sub_centers=sub_centers)

    def test_parse_loss_spec(self) -> None:
        self.assertEqual(parse_loss_spec("supcon"), (True, None))
        self.assertEqual(parse_loss_spec("arcface"), (False, "arcface"))
        self.assertEqual(parse_loss_spec("supcon+cosface"), (True, "cosface"))
        with self.assertRaises(ValueError):
            parse_loss_spec("triplet")

    def test_cosface_subtracts_margin_from_true_class_only(self) -> None:
        head = self._head("cosface", margin=0.3)
        z = F.normalize(torch.randn(5, 8), dim=-1)
        y = torch.tensor([0, 1, 2, 3, 0])
        cos = head.cosine(z)
        logits = head(z, y)
        onehot = F.one_hot(y, 4).bool()
        self.assertTrue(torch.allclose(logits[~onehot], 30.0 * cos[~onehot], atol=1e-5))
        self.assertTrue(torch.allclose(logits[onehot], 30.0 * (cos[onehot] - 0.3), atol=1e-5))

    def test_arcface_true_logit_is_cos_theta_plus_m(self) -> None:
        head = self._head("arcface", margin=0.35)
        z = F.normalize(torch.randn(6, 8), dim=-1)
        y = torch.randint(0, 4, (6,))
        cos = head.cosine(z).clamp(-1 + 1e-6, 1 - 1e-6)
        theta = torch.acos(cos)
        logits = head(z, y)
        idx = torch.arange(6)
        expected = torch.where(
            theta[idx, y] + 0.35 < math.pi,
            torch.cos(theta[idx, y] + 0.35),
            cos[idx, y] - head.mm,
        )
        self.assertTrue(torch.allclose(logits[idx, y], 30.0 * expected, atol=1e-4))

    def test_margin_raises_loss_for_same_embeddings(self) -> None:
        z = F.normalize(torch.randn(16, 8), dim=-1)
        y = torch.arange(16) % 4
        base = self._head("arcface", margin=0.0)
        for kind in ("arcface", "cosface"):
            strict = self._head(kind, margin=0.4)
            strict.load_state_dict(base.state_dict())
            self.assertGreater(margin_loss(strict, z, y).item(), margin_loss(base, z, y).item() - 1e-6)

    def test_gradients_reach_embeddings_and_centres(self) -> None:
        for kind in ("arcface", "cosface"):
            head = self._head(kind)
            z = F.normalize(torch.randn(6, 8), dim=-1).requires_grad_(True)
            y = torch.tensor([0, 1, 2, 3, 0, 1])
            margin_loss(head, z, y).backward()
            self.assertIsNotNone(z.grad)
            self.assertGreater(float(z.grad.abs().sum()), 0.0)
            self.assertIsNotNone(head.weight.grad)
            self.assertGreater(float(head.weight.grad.abs().sum()), 0.0)

    def test_warm_start_makes_loss_low_for_class_means(self) -> None:
        centers = F.normalize(torch.eye(4, 8) + 0.01 * torch.randn(4, 8), dim=-1)
        head = self._head("arcface", margin=0.35)
        random_loss = margin_loss(head, centers, torch.arange(4)).item()
        head.warm_start(centers)
        self.assertTrue(torch.allclose(F.normalize(head.weight, dim=-1), centers, atol=1e-5))
        warm_loss = margin_loss(head, centers, torch.arange(4)).item()
        self.assertLess(warm_loss, random_loss)
        self.assertLess(warm_loss, 1e-3)  # orthogonal centres, s=30: margin is easily met

    def test_sub_centers_take_best_center_per_class(self) -> None:
        head = self._head("cosface", sub_centers=3)
        self.assertEqual(tuple(head.weight.shape), (12, 8))
        z = F.normalize(torch.randn(5, 8), dim=-1)
        cos = head.cosine(z)
        self.assertEqual(tuple(cos.shape), (5, 4))
        raw = F.normalize(z, dim=-1) @ F.normalize(head.weight, dim=-1).T
        self.assertTrue(torch.allclose(cos, raw.view(5, 4, 3).max(dim=2).values))

    def test_invalid_kind(self) -> None:
        with self.assertRaises(ValueError):
            MarginClassifierHead(4, 8, kind="softmax")


if __name__ == "__main__":
    unittest.main()
