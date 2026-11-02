import unittest

import numpy as np

import recognize
from pipeline import PipelineConfig
from recognize import (
    DEFAULT_MARGIN,
    DEFAULT_THRESHOLD,
    build_sku_prototypes,
    decide_match,
    l2_normalize,
    rank_skus_from_hits,
)


def _entry(sku: str, i: int) -> dict:
    return {"sku_id": sku, "packaging_type": "bottle", "image_path": f"bottle/{sku}/{i}.jpg"}


def _unit(*xs: float) -> np.ndarray:
    return l2_normalize(np.array(xs, dtype=np.float32))


class PrototypeTests(unittest.TestCase):
    def test_few_images_use_mean_prototype(self) -> None:
        vectors = np.stack([_unit(1, 0), _unit(0, 1)])
        entries = [_entry("a", 0), _entry("a", 1)]
        protos = build_sku_prototypes(vectors, entries)
        self.assertEqual(protos[("a", "bottle")].shape, (1, 2))

        query = _unit(1, 0)
        hits = [(0, 1.0), (1, 0.0)]
        ranks = rank_skus_from_hits(hits, entries, query, protos)
        mean = _unit(1, 1)
        self.assertAlmostEqual(ranks[0]["similarity"], float(mean @ query), places=5)
        self.assertLess(ranks[0]["similarity"], 1.0)  # not the max-over-images score
        self.assertEqual(ranks[0]["match_path"], "bottle/a/0.jpg")

    def test_without_prototypes_falls_back_to_max(self) -> None:
        entries = [_entry("a", 0), _entry("a", 1)]
        ranks = rank_skus_from_hits([(0, 0.9), (1, 0.4)], entries)
        self.assertAlmostEqual(ranks[0]["similarity"], 0.9)

    def test_many_images_get_kmeans_subprototypes(self) -> None:
        rng = np.random.default_rng(0)
        a = _unit(1, 0, 0) + rng.normal(0, 0.02, (6, 3)).astype(np.float32)
        b = _unit(0, 1, 0) + rng.normal(0, 0.02, (6, 3)).astype(np.float32)
        vectors = l2_normalize(np.vstack([a, b]))
        entries = [_entry("a", i) for i in range(12)]
        protos = build_sku_prototypes(vectors, entries)[("a", "bottle")]
        self.assertGreaterEqual(len(protos), 2)
        self.assertLessEqual(len(protos), 3)

        query = _unit(1, 0, 0)
        hits = [(0, float(vectors[0] @ query))]
        score = rank_skus_from_hits(hits, entries, query, {("a", "bottle"): protos})[0][
            "similarity"
        ]
        global_mean = l2_normalize(vectors.mean(axis=0))
        self.assertGreater(score, float(global_mean @ query))
        self.assertGreater(score, 0.95)

    def test_exclude_drops_rows(self) -> None:
        vectors = np.stack([_unit(1, 0), _unit(0, 1)])
        entries = [_entry("a", 0), _entry("b", 1)]
        protos = build_sku_prototypes(vectors, entries, exclude={1})
        self.assertIn(("a", "bottle"), protos)
        self.assertNotIn(("b", "bottle"), protos)


class DecisionTests(unittest.TestCase):
    @staticmethod
    def _ranks(top: float, second: float) -> list[dict]:
        return [
            {"sku_id": "a", "packaging_type": "bottle", "match_path": "a.jpg", "similarity": top},
            {"sku_id": "b", "packaging_type": "bottle", "match_path": "b.jpg", "similarity": second},
        ]

    def test_threshold_and_margin(self) -> None:
        t, m = DEFAULT_THRESHOLD, DEFAULT_MARGIN
        below = decide_match(self._ranks(0.80, 0.50), t, m)
        self.assertEqual((below["status"], below["reason"]), ("unknown", "below_threshold"))
        low = decide_match(self._ranks(0.90, 0.89), t, m)
        self.assertEqual((low["status"], low["reason"]), ("unknown", "low_margin"))
        ok = decide_match(self._ranks(0.90, 0.80), t, m)
        self.assertEqual(ok["status"], "recognized")

    def test_defaults_are_shared(self) -> None:
        self.assertEqual(DEFAULT_THRESHOLD, 0.85)
        self.assertEqual(DEFAULT_MARGIN, 0.02)
        cfg = PipelineConfig()
        self.assertEqual(cfg.threshold, DEFAULT_THRESHOLD)
        self.assertEqual(cfg.margin, DEFAULT_MARGIN)
        self.assertEqual(recognize.parse_args.__module__, "recognize")


if __name__ == "__main__":
    unittest.main()
