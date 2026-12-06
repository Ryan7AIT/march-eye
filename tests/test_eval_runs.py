import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi import HTTPException
from PIL import Image

from eval_runs import resolve_media, scan_runs


def _png(path: Path, color: tuple[int, int, int] = (20, 40, 80)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8), color).save(path)


class EvalRunsTests(unittest.TestCase):
    def test_scan_classifies_runs_and_reads_last_epoch(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            yolo = root / "sku_test"
            yolo.mkdir()
            (yolo / "results.csv").write_text(
                "epoch,metrics/precision(B),metrics/recall(B),metrics/mAP50(B),metrics/mAP50-95(B)\n"
                "1,0.50,0.40,0.45,0.90\n"
                "2,0.80,0.70,0.75,0.55\n",
                encoding="utf-8",
            )
            (yolo / "args.yaml").write_text(
                "epochs: 10\nimgsz: 940\nmodel: C:\\models\\yolo26s.pt\nbatch: 4\n",
                encoding="utf-8",
            )
            (yolo / "weights").mkdir()
            (yolo / "weights" / "best.pt").write_bytes(b"weights")
            _png(yolo / "results.png")
            _png(yolo / "train_batch0.jpg", (1, 2, 3))
            _png(yolo / "val_batch0_labels.jpg", (4, 5, 6))
            _png(yolo / "val_batch0_pred.jpg", (7, 8, 9))

            bare = root / "weights_only"
            (bare / "weights").mkdir(parents=True)
            (bare / "weights" / "last.pt").write_bytes(b"last")

            both = root / "both_markers"
            both.mkdir()
            (both / "train_info.json").write_text("{}", encoding="utf-8")
            (both / "results.csv").write_text("epoch,metrics/mAP50(B)\n1,0.1\n", encoding="utf-8")

            nested = root / "detect" / "runs" / "shelf_nano"
            nested.mkdir(parents=True)
            (nested / "results.csv").write_text(
                "epoch,metrics/precision(B),metrics/recall(B),metrics/mAP50(B),metrics/mAP50-95(B)\n"
                "3,0.10,0.20,0.10,0.05\n",
                encoding="utf-8",
            )

            emb = root / "dinov3_test"
            emb.mkdir()
            (emb / "train_info.json").write_text(
                json.dumps(
                    {
                        "steps": 10,
                        "final_ema_loss": 1.5,
                        "final_batch_recall1": 0.9,
                        "train_skus": 4,
                        "train_images": 12,
                        "sampler": "catalog",
                        "loss": "supcon+arcface",
                        "base_model": "facebook/dinov3",
                    }
                ),
                encoding="utf-8",
            )
            _png(emb / "loss.png", (0, 180, 0))

            _png(root / "detect" / "predict-10" / "shelf.jpg", (0, 0, 200))
            _png(root / "detect" / "predict-10" / "crops" / "object" / "crop.jpg", (200, 0, 0))
            _png(root / "detect" / "predict-2" / "annotated.jpg", (0, 0, 100))
            (root / "image.png").write_bytes(b"not-a-run")

            data = scan_runs(root)

            detector_ids = [row["id"] for row in data["detectors"]]
            self.assertEqual(detector_ids, ["detect/runs/shelf_nano", "sku_test", "weights_only"])
            self.assertNotIn("both_markers", detector_ids)

            sku = next(row for row in data["detectors"] if row["id"] == "sku_test")
            self.assertEqual(sku["epochs_ran"], 2)
            self.assertEqual(sku["epochs"], 10)
            self.assertEqual(sku["imgsz"], 940)
            self.assertEqual(sku["model"], "yolo26s.pt")
            self.assertEqual(sku["batch"], 4)
            self.assertTrue(sku["weights"])
            self.assertEqual(sku["metrics"]["precision"], 0.8)
            self.assertEqual(sku["metrics"]["recall"], 0.7)
            self.assertEqual(sku["metrics"]["map50"], 0.75)
            self.assertEqual(sku["metrics"]["map50_95"], 0.55)
            self.assertEqual(sku["metrics"]["best_map50_95"], 0.9)
            self.assertEqual(sku["metrics"]["best_epoch"], 1)
            names = [image["name"] for image in sku["images"]]
            self.assertIn("results.png", names)
            self.assertNotIn("train_batch0.jpg", names)
            val = [image for image in sku["images"] if image["role"].startswith("val_")]
            self.assertEqual([image["role"] for image in val], ["val_labels", "val_pred"])
            self.assertEqual(val[0]["batch"], 0)
            self.assertTrue(val[0]["url"].endswith("sku_test/val_batch0_labels.jpg"))

            bare_row = next(row for row in data["detectors"] if row["id"] == "weights_only")
            self.assertIsNone(bare_row["metrics"])
            self.assertTrue(bare_row["weights"])

            self.assertEqual([row["id"] for row in data["embedders"]], ["both_markers", "dinov3_test"])
            embedder = next(row for row in data["embedders"] if row["id"] == "dinov3_test")
            self.assertEqual(embedder["final_ema_loss"], 1.5)
            self.assertEqual(embedder["final_batch_recall1"], 0.9)
            self.assertEqual(embedder["steps"], 10)
            self.assertEqual(embedder["train_skus"], 4)
            self.assertEqual(embedder["train_images"], 12)
            self.assertEqual(embedder["sampler"], "catalog")
            self.assertEqual(embedder["loss"], "supcon+arcface")
            self.assertEqual([image["role"] for image in embedder["images"]], ["loss"])

            self.assertEqual(
                [row["id"] for row in data["predicts"]],
                ["detect/predict-2", "detect/predict-10"],
            )
            predict = data["predicts"][1]
            self.assertEqual([image["name"] for image in predict["images"]], ["shelf.jpg"])

            self.assertEqual(data["summary"]["n_detectors"], 3)
            self.assertEqual(data["summary"]["n_embedders"], 2)
            self.assertEqual(data["summary"]["n_predicts"], 2)
            self.assertEqual(data["summary"]["best_map50"]["id"], "sku_test")
            self.assertEqual(data["summary"]["best_map50"]["value"], 0.75)
            self.assertEqual(data["summary"]["best_batch_recall1"]["id"], "dinov3_test")
            self.assertEqual(data["summary"]["best_batch_recall1"]["value"], 0.9)

    def test_media_sandbox_rejects_paths_outside_runs(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "runs"
            root.mkdir()
            _png(root / "ok.png")
            (root / "notes.txt").write_text("secret", encoding="utf-8")
            (root / "not_file.png").mkdir()
            outside = Path(tmp) / "secret.png"
            _png(outside, (255, 0, 0))

            resolved = resolve_media(root, "ok.png")
            self.assertEqual(resolved, (root / "ok.png").resolve())

            for rel in ("../secret.png", "..\\secret.png", "notes.txt", "not_file.png", "missing.png"):
                with self.subTest(rel=rel):
                    with self.assertRaises(HTTPException) as caught:
                        resolve_media(root, rel)
                    self.assertEqual(caught.exception.status_code, 404)
