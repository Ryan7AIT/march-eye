"""SKU attribute parser and sibling-group builder for Stage-2 training and evaluation.

Parses ``(brand, line, volume_ml, canonical_flavor, packaging)`` from
``data/catalog.csv`` when available and deterministically from SKU folder names
otherwise, normalizing common spelling variations across folder names so size
siblings (e.g. ``ramy_125l_orange_bannane`` vs ``ramy_2l_orange_banane``) and
flavor siblings (e.g. ``ramy_125l_orange`` vs ``ramy_125l_orange_peche``) group
cleanly.

CLI diagnostic:
    python sku_attributes.py
    python sku_attributes.py --source data/single_products --catalog data/catalog.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
PACKAGING_CLASSES = ("bottle", "can", "carton")

DEFAULT_CATALOG_CSV = Path("data/catalog.csv")
DEFAULT_SOURCE_DIR = Path("data/single_products")

BRAND_ALIASES = {
    "schweppes": "shweps",
}

LINE_TOKENS = {
    "milky": "milky",
    "excellence": "excellence",
    "nectar": "nectar",
    "light": "light",
}

PACKAGING_NOISE_TOKENS = {
    "bottle",
    "can",
    "carton",
}

VOLUME_TOKEN_MAP: dict[str, int] = {
    "125l": 1250,
    "1.25l": 1250,
    "125": 1250,
    "1250ml": 1250,
    "2l": 2000,
    "2000ml": 2000,
    "15l": 1500,
    "1.5l": 1500,
    "1500ml": 1500,
    "1l": 1000,
    "1ml": 1000,  # known folder typo: ramy_1ml_milky_fraise -> 1L
    "1000ml": 1000,
    "50cl": 500,
    "500ml": 500,
    "33cl": 330,
    "330ml": 330,
    "300ml": 300,
    "30cl": 300,
    "25cl": 250,
    "250ml": 250,
    "20cl": 200,
    "200ml": 200,
    "125ml": 125,
}

VOLUME_RE = re.compile(r"^(?P<num>\d+(?:\.\d+)?)(?P<unit>ml|cl|l)$", re.IGNORECASE)

FLAVOR_TOKEN_ALIASES: dict[str, str] = {
    "annans": "ananas",
    "annanas": "ananas",
    "annas": "ananas",
    "anans": "ananas",
    "pineapple": "ananas",
    "bannane": "banane",
    "banan": "banane",
    "banana": "banane",
    "coctail": "cocktail",
    "coctain": "cocktail",
    "franboise": "framboise",
    "fransboise": "framboise",
    "franbois": "framboise",
    "raspberry": "framboise",
    "mangue": "mango",
    "mongue": "mango",
    "mongo": "mango",
    "grandin": "grenadine",
    "grandine": "grenadine",
    "granadin": "grenadine",
    "grenade": "grenadine",
    "menth": "menthe",
    "mint": "menthe",
    "risin": "raisin",
    "grape": "raisin",
    "carotte": "carrot",
    "peach": "peche",
    "apricot": "abricot",
    "strawberry": "fraise",
    "apple": "pomme",
}


@dataclass(frozen=True)
class SkuAttributes:
    sku_id: str
    packaging: str
    brand: str
    line: str
    volume_ml: int | None
    flavor: str
    flavor_tokens: tuple[str, ...]
    source: str = "parsed"

    @property
    def key(self) -> tuple[str, str]:
        """Standard ``(sku_id, packaging_type)`` product identity."""
        return (self.sku_id, self.packaging)

    @property
    def size_sibling_key(self) -> tuple[str, str, str, str]:
        """Same packaging, brand, line, and canonical flavor (varies only in volume_ml)."""
        return (self.packaging, self.brand, self.line, self.flavor)

    @property
    def flavor_sibling_key(self) -> tuple[str, str, str, int | None]:
        """Same packaging, brand, line, and volume_ml (varies only in flavor)."""
        return (self.packaging, self.brand, self.line, self.volume_ml)

    @property
    def canonical_identity_key(self) -> tuple[str, str, str, int | None, str]:
        """Full canonical product identity; identical keys indicate duplicate SKU folders."""
        return (self.packaging, self.brand, self.line, self.volume_ml, self.flavor)


def _read_text_with_fallback(path: Path) -> str:
    """Read a CSV that may be UTF-16 (with or without BOM) or UTF-8."""
    raw = path.read_bytes()
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16")
    if b"\x00" in raw[:128]:
        try:
            return raw.decode("utf-16-le")
        except UnicodeDecodeError:
            pass
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def parse_volume_token(token: str) -> int | None:
    tok = token.strip().lower()
    if not tok:
        return None
    if tok in VOLUME_TOKEN_MAP:
        return VOLUME_TOKEN_MAP[tok]
    if tok.isdigit():
        val = int(tok)
        if val in (200, 250, 300, 330, 500, 1000, 1250, 1500, 2000):
            return val
        return None
    m = VOLUME_RE.match(tok)
    if not m:
        return None
    num = float(m.group("num"))
    unit = m.group("unit").lower()
    if unit == "ml":
        return int(round(num))
    if unit == "cl":
        return int(round(num * 10))
    if unit == "l":
        if num >= 10:  # e.g. "125l" meaning 1.25L
            return int(round(num * 10))
        return int(round(num * 1000))
    return None


def canonicalize_flavor_tokens(tokens: list[str]) -> tuple[str, ...]:
    cleaned: list[str] = []
    for raw in tokens:
        for part in raw.lower().split("_"):
            part = part.strip()
            if not part or part in PACKAGING_NOISE_TOKENS:
                continue
            canon = FLAVOR_TOKEN_ALIASES.get(part, part)
            if canon not in cleaned:
                cleaned.append(canon)
    if not cleaned:
        return ("original",)
    return tuple(sorted(cleaned))


def parse_sku_name(sku_id: str, packaging: str) -> SkuAttributes:
    """Parse ``(brand, line, volume_ml, flavor)`` from a folder name and packaging."""
    raw_tokens = [t.strip().lower() for t in sku_id.split("_") if t.strip()]
    if not raw_tokens:
        return SkuAttributes(
            sku_id=sku_id,
            packaging=packaging,
            brand="unknown",
            line="",
            volume_ml=None,
            flavor="original",
            flavor_tokens=("original",),
            source="parsed",
        )

    brand = BRAND_ALIASES.get(raw_tokens[0], raw_tokens[0])
    rest = raw_tokens[1:]

    lines: list[str] = []
    volume_ml: int | None = None
    flavor_raw: list[str] = []

    for tok in rest:
        if tok in PACKAGING_NOISE_TOKENS:
            continue
        if tok in LINE_TOKENS:
            line_val = LINE_TOKENS[tok]
            if line_val not in lines:
                lines.append(line_val)
            continue
        vol = parse_volume_token(tok)
        if vol is not None and volume_ml is None:
            volume_ml = vol
            continue
        flavor_raw.append(tok)

    flavor_tokens = canonicalize_flavor_tokens(flavor_raw)
    return SkuAttributes(
        sku_id=sku_id,
        packaging=packaging,
        brand=brand,
        line="_".join(lines),
        volume_ml=volume_ml,
        flavor="_".join(flavor_tokens),
        flavor_tokens=flavor_tokens,
        source="parsed",
    )


def load_catalog_csv(
    catalog_path: Path | None = DEFAULT_CATALOG_CSV,
) -> dict[tuple[str, str], SkuAttributes]:
    """Load explicit ``(sku_id, packaging)`` attribute overrides from ``catalog.csv``."""
    out: dict[tuple[str, str], SkuAttributes] = {}
    if catalog_path is None or not catalog_path.is_file():
        return out

    text = _read_text_with_fallback(catalog_path)
    reader = csv.DictReader(line for line in text.splitlines() if line.strip())
    for row in reader:
        sku_id = (row.get("sku_id") or "").strip()
        packaging = (row.get("packaging") or "").strip().lower()
        if not sku_id or packaging not in PACKAGING_CLASSES:
            continue

        fallback = parse_sku_name(sku_id, packaging)

        raw_brand = (row.get("brand") or "").strip().lower()
        brand = BRAND_ALIASES.get(raw_brand, raw_brand) if raw_brand else fallback.brand

        raw_line = (row.get("line") or "").strip().lower()
        line = LINE_TOKENS.get(raw_line, raw_line) if raw_line else fallback.line

        raw_vol = (row.get("volume_ml") or "").strip()
        volume_ml = parse_volume_token(raw_vol) if raw_vol else fallback.volume_ml
        if volume_ml is None:
            volume_ml = fallback.volume_ml

        raw_flavor = (row.get("flavor") or "").strip().lower()
        if raw_flavor and raw_flavor != "mixed":
            flavor_tokens = canonicalize_flavor_tokens([raw_flavor])
        else:
            flavor_tokens = fallback.flavor_tokens

        out[(sku_id, packaging)] = SkuAttributes(
            sku_id=sku_id,
            packaging=packaging,
            brand=brand,
            line=line,
            volume_ml=volume_ml,
            flavor="_".join(flavor_tokens),
            flavor_tokens=flavor_tokens,
            source="catalog_csv",
        )
    return out


def resolve_sku_attributes(
    sku_id: str,
    packaging: str,
    catalog_map: dict[tuple[str, str], SkuAttributes] | None = None,
) -> SkuAttributes:
    """Return catalog-backed or parsed attributes for ``(sku_id, packaging)``."""
    if catalog_map and (sku_id, packaging) in catalog_map:
        return catalog_map[(sku_id, packaging)]
    return parse_sku_name(sku_id, packaging)


def build_attribute_map(
    keys: list[tuple[str, str]],
    catalog_path: Path | None = DEFAULT_CATALOG_CSV,
) -> dict[tuple[str, str], SkuAttributes]:
    """Build ``{(sku_id, packaging): SkuAttributes}`` for a list of product keys."""
    catalog_map = load_catalog_csv(catalog_path)
    return {
        (sku_id, packaging): resolve_sku_attributes(sku_id, packaging, catalog_map)
        for sku_id, packaging in keys
    }


def build_sibling_groups(
    keys: list[tuple[str, str]],
    catalog_path: Path | None = DEFAULT_CATALOG_CSV,
) -> dict:
    """Group ``keys`` (positions 0..N-1, i.e. training labels) into sibling sets.

    Returns a dictionary containing:
      * ``attributes``: list of ``SkuAttributes`` aligned with ``keys``
      * ``size_sibling_groups``: ``(packaging, brand, line, flavor)`` -> indices, only
        groups that span at least 2 distinct ``volume_ml`` values
      * ``flavor_sibling_groups``: ``(packaging, brand, line, volume_ml)`` -> indices, only
        groups that span at least 2 distinct flavors
      * ``flavor_token_subgroups``: ``(packaging, brand, line, volume_ml, token)`` -> indices
        sharing one flavor token (e.g. ``orange``) at the same size
      * ``duplicate_groups``: identical canonical attributes (likely duplicate folders)
    """
    catalog_map = load_catalog_csv(catalog_path)
    attrs = [resolve_sku_attributes(sku, pack, catalog_map) for sku, pack in keys]

    by_size_key: dict[tuple[str, str, str, str], list[int]] = defaultdict(list)
    by_flavor_key: dict[tuple[str, str, str, int | None], list[int]] = defaultdict(list)
    by_token_key: dict[tuple[str, str, str, int | None, str], list[int]] = defaultdict(list)
    by_canon_key: dict[tuple[str, str, str, int | None, str], list[int]] = defaultdict(list)

    for idx, attr in enumerate(attrs):
        by_size_key[attr.size_sibling_key].append(idx)
        by_flavor_key[attr.flavor_sibling_key].append(idx)
        by_canon_key[attr.canonical_identity_key].append(idx)
        for tok in attr.flavor_tokens:
            by_token_key[(*attr.flavor_sibling_key, tok)].append(idx)

    size_sibling_groups = {
        k: idxs
        for k, idxs in by_size_key.items()
        if len({attrs[i].volume_ml for i in idxs if attrs[i].volume_ml is not None}) >= 2
    }
    flavor_sibling_groups = {
        k: idxs
        for k, idxs in by_flavor_key.items()
        if len({attrs[i].flavor for i in idxs}) >= 2
    }
    flavor_token_subgroups = {
        k: idxs
        for k, idxs in by_token_key.items()
        if len({attrs[i].flavor for i in idxs}) >= 2
    }
    duplicate_groups = {k: idxs for k, idxs in by_canon_key.items() if len(idxs) >= 2}

    return {
        "attributes": attrs,
        "size_sibling_groups": size_sibling_groups,
        "flavor_sibling_groups": flavor_sibling_groups,
        "flavor_token_subgroups": flavor_token_subgroups,
        "duplicate_groups": duplicate_groups,
    }


def classify_pair_relationship(a: SkuAttributes, b: SkuAttributes) -> str:
    """Classify how two SKUs relate, for error analysis and batch statistics.

    Returns one of: ``same_sku``, ``other_brand``, ``same_brand_other_packaging``,
    ``same_brand_other_line``, ``duplicate_sku_folder`` (identical canonical
    attributes), ``size_sibling`` (same flavor, other volume), ``flavor_sibling``
    (same volume, other flavor) or ``same_brand_line_other`` (both differ).
    """
    if a.key == b.key:
        return "same_sku"
    if a.brand != b.brand:
        return "other_brand"
    if a.packaging != b.packaging:
        return "same_brand_other_packaging"
    if a.line != b.line:
        return "same_brand_other_line"
    same_flavor = a.flavor == b.flavor
    same_volume = a.volume_ml == b.volume_ml
    if same_flavor and same_volume:
        return "duplicate_sku_folder"
    if same_flavor:
        return "size_sibling"
    if same_volume:
        return "flavor_sibling"
    return "same_brand_line_other"


def collect_source_keys(source: Path) -> list[tuple[str, str]]:
    """Return sorted ``(sku_id, packaging)`` keys for all non-empty SKU folders."""
    keys: list[tuple[str, str]] = []
    if not source.is_dir():
        return keys
    for packaging in PACKAGING_CLASSES:
        class_dir = source / packaging
        if not class_dir.is_dir():
            continue
        for sku_dir in sorted(d for d in class_dir.iterdir() if d.is_dir()):
            if any(p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS for p in sku_dir.iterdir()):
                keys.append((sku_dir.name, packaging))
    return sorted(set(keys))


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect parsed SKU attributes and sibling groups.")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG_CSV)
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    keys = collect_source_keys(args.source)
    info = build_sibling_groups(keys, args.catalog)
    attrs: list[SkuAttributes] = info["attributes"]
    size_groups: dict = info["size_sibling_groups"]
    flavor_groups: dict = info["flavor_sibling_groups"]
    token_groups: dict = info["flavor_token_subgroups"]
    dup_groups: dict = info["duplicate_groups"]

    print("=" * 76)
    print(f"SKU ATTRIBUTES & SIBLING AUDIT ({len(attrs)} active SKUs from {args.source.as_posix()})")
    print("=" * 76)
    n_csv = sum(1 for a in attrs if a.source == "catalog_csv")
    print(f"  Catalog CSV matches : {n_csv}")
    print(f"  Parsed from folder  : {len(attrs) - n_csv}")
    print(f"  Size-sibling groups : {len(size_groups)} (same brand+line+flavor, diff volume)")
    print(f"  Flavor-sibling fams : {len(flavor_groups)} (same brand+line+volume, diff flavor)")
    print(f"  Shared-token subfams: {len(token_groups)} (e.g. orange_* at same size)")
    print(f"  Duplicate folders   : {len(dup_groups)} (identical canonical attributes)")
    print()

    print("SIZE-SIBLING GROUPS (hard size pairs forced into batches):")
    for k, idxs in sorted(size_groups.items()):
        pack, brand, line, flavor = k
        prefix = f"{pack}/{brand}" + (f":{line}" if line else "")
        members = ", ".join(f"{attrs[i].sku_id} ({attrs[i].volume_ml}ml)" for i in idxs)
        print(f"  [{prefix} | flavor={flavor}] -> {members}")
    print()

    print("FLAVOR-SIBLING FAMILIES (same size, different flavor):")
    for k, idxs in sorted(flavor_groups.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2], kv[0][3] or 0)):
        pack, brand, line, vol = k
        prefix = f"{pack}/{brand}" + (f":{line}" if line else "")
        names = ", ".join(attrs[i].sku_id for i in idxs[:6])
        if len(idxs) > 6:
            names += f", ... (+{len(idxs) - 6} more)"
        print(f"  [{prefix} | {vol if vol is not None else '?'}ml] ({len(idxs)} SKUs) -> {names}")

    if dup_groups:
        print()
        print("POTENTIAL DUPLICATE SKU FOLDERS (same canonical identity):")
        for k, idxs in sorted(dup_groups.items(), key=lambda kv: str(kv[0])):
            members = ", ".join(f"{attrs[i].packaging}/{attrs[i].sku_id}" for i in idxs)
            print(f"  {k} -> {members}")
    print("=" * 76)

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "n_skus": len(attrs),
            "skus": [asdict(a) for a in attrs],
            "size_sibling_groups": [
                {"key": list(k), "skus": [attrs[i].sku_id for i in idxs]}
                for k, idxs in sorted(size_groups.items())
            ],
            "flavor_sibling_groups": [
                {"key": list(k), "skus": [attrs[i].sku_id for i in idxs]}
                for k, idxs in sorted(flavor_groups.items(), key=lambda kv: str(kv[0]))
            ],
            "duplicate_groups": [
                {"key": list(k), "skus": [attrs[i].sku_id for i in idxs]}
                for k, idxs in sorted(dup_groups.items(), key=lambda kv: str(kv[0]))
            ],
        }
        args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
