import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from reports import (
    ReportError,
    create_report,
    delete_report,
    get_report,
    list_reports,
    media_file,
)


def _jpeg(color: tuple[int, int, int], size: tuple[int, int] = (40, 80)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG")
    return buf.getvalue()


def _write_jpeg(path: Path, color: tuple[int, int, int], size: tuple[int, int] = (40, 80)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_jpeg(color, size))


def _analysis(results_root: Path, request_id: str = "20261102_120000_abc123") -> str:
    folder = results_root / request_id
    _write_jpeg(folder / "plain.jpg", (20, 40, 80), (80, 60))
    _write_jpeg(folder / "annotated.jpg", (30, 50, 90), (80, 60))
    _write_jpeg(folder / "crops" / "0003_0.91.jpg", (200, 10, 10), (30, 60))
    return request_id


class ReportsTests(unittest.TestCase):
    def test_shelf_report_copies_photo_and_lists(self) -> None:
        with TemporaryDirectory() as tmp:
            results = Path(tmp) / "results"
            reports = Path(tmp) / "reports"
            request_id = _analysis(results)
            created = create_report(
                results_root=results,
                reports_root=reports,
                payload={
                    "kind": "shelf",
                    "request_id": request_id,
                    "reason": "missing_products",
                    "note": "far aisle bottles missing",
                    "source_filename": "aisle.jpg",
                    "summary": {"total_detections": 12, "recognized": 9, "unknown": 3},
                },
            )
            self.assertEqual(created["kind"], "shelf")
            self.assertEqual(created["reason"], "missing_products")
            self.assertTrue(created["shelf_url"].endswith("/shelf.jpg"))
            self.assertTrue((reports / created["id"] / "shelf.jpg").is_file())
            listed = list_reports(reports)
            self.assertEqual(listed["counts"]["total"], 1)
            self.assertEqual(listed["counts"]["shelf"], 1)
            self.assertEqual(listed["reports"][0]["id"], created["id"])

    def test_crop_report_copies_crop_and_shelf(self) -> None:
        with TemporaryDirectory() as tmp:
            results = Path(tmp) / "results"
            reports = Path(tmp) / "reports"
            request_id = _analysis(results)
            created = create_report(
                results_root=results,
                reports_root=reports,
                payload={
                    "kind": "crop",
                    "request_id": request_id,
                    "reason": "wrong_sku",
                    "crop_name": "0003_0.91.jpg",
                    "crop_id": 3,
                    "predicted": {
                        "status": "recognized",
                        "sku_id": "ramy_2l_orange",
                        "packaging": "bottle",
                        "similarity": 0.91,
                    },
                    "expected_sku": "ramy_125l_orange",
                    "expected_packaging": "bottle",
                },
            )
            self.assertEqual(created["kind"], "crop")
            self.assertEqual(created["crop_name"], "0003_0.91.jpg")
            self.assertTrue((reports / created["id"] / "crop.jpg").is_file())
            self.assertTrue((reports / created["id"] / "shelf.jpg").is_file())
            self.assertEqual(created["predicted"]["sku_id"], "ramy_2l_orange")
            loaded = get_report(reports, created["id"])
            self.assertEqual(loaded["expected_sku"], "ramy_125l_orange")
            path = media_file(reports, created["id"], "crop.jpg")
            self.assertTrue(path.is_file())

    def test_other_requires_note(self) -> None:
        with TemporaryDirectory() as tmp:
            results = Path(tmp) / "results"
            reports = Path(tmp) / "reports"
            request_id = _analysis(results)
            with self.assertRaises(ReportError):
                create_report(
                    results_root=results,
                    reports_root=reports,
                    payload={
                        "kind": "shelf",
                        "request_id": request_id,
                        "reason": "other",
                    },
                )

    def test_rejects_unknown_reason_and_missing_crop(self) -> None:
        with TemporaryDirectory() as tmp:
            results = Path(tmp) / "results"
            reports = Path(tmp) / "reports"
            request_id = _analysis(results)
            with self.assertRaises(ReportError):
                create_report(
                    results_root=results,
                    reports_root=reports,
                    payload={
                        "kind": "shelf",
                        "request_id": request_id,
                        "reason": "not_a_real_reason",
                    },
                )
            with self.assertRaises(ReportError):
                create_report(
                    results_root=results,
                    reports_root=reports,
                    payload={
                        "kind": "crop",
                        "request_id": request_id,
                        "reason": "wrong_sku",
                    },
                )
            with self.assertRaises(ReportError):
                create_report(
                    results_root=results,
                    reports_root=reports,
                    payload={
                        "kind": "crop",
                        "request_id": request_id,
                        "reason": "wrong_sku",
                        "crop_name": "../secret.jpg",
                    },
                )

    def test_filter_and_delete(self) -> None:
        with TemporaryDirectory() as tmp:
            results = Path(tmp) / "results"
            reports = Path(tmp) / "reports"
            request_id = _analysis(results)
            shelf = create_report(
                results_root=results,
                reports_root=reports,
                payload={
                    "kind": "shelf",
                    "request_id": request_id,
                    "reason": "missing_products",
                },
            )
            crop = create_report(
                results_root=results,
                reports_root=reports,
                payload={
                    "kind": "crop",
                    "request_id": request_id,
                    "reason": "wrong_sku",
                    "crop_name": "0003_0.91.jpg",
                },
            )
            only_crop = list_reports(reports, kind="crop")
            self.assertEqual(len(only_crop["reports"]), 1)
            self.assertEqual(only_crop["reports"][0]["id"], crop["id"])
            self.assertEqual(only_crop["counts"]["total"], 2)
            gone = delete_report(reports, crop["id"])
            self.assertTrue(gone["deleted"])
            self.assertFalse((reports / crop["id"]).exists())
            remaining = list_reports(reports)
            self.assertEqual(remaining["counts"]["total"], 1)
            self.assertEqual(remaining["reports"][0]["id"], shelf["id"])


if __name__ == "__main__":
    unittest.main()
