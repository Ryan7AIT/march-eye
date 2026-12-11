import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi import HTTPException
from fastapi.testclient import TestClient

import auth
import dashboard


class LoadBenchmarkTests(unittest.TestCase):
    def test_reads_saved_report(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "benchmark_stage2.json"
            path.write_text(
                json.dumps(
                    {
                        "threshold": 0.85,
                        "margin": 0.01,
                        "k_search": 32,
                        "results": [{"label": "ft", "model": "runs/dinov3_ft"}],
                    }
                ),
                encoding="utf-8",
            )
            data = dashboard.load_benchmark(path)
            self.assertEqual(data["threshold"], 0.85)
            self.assertEqual(data["margin"], 0.01)
            self.assertEqual(data["k_search"], 32)
            self.assertEqual(data["results"][0]["label"], "ft")
            self.assertTrue(data["saved_at"])

    def test_missing_file_is_404(self) -> None:
        missing = Path("tmp") / "does-not-exist-benchmark.json"
        with self.assertRaises(HTTPException) as caught:
            dashboard.load_benchmark(missing)
        self.assertEqual(caught.exception.status_code, 404)

    def test_latest_example_run(self) -> None:
        path = Path("tmp/benchmark_stage2.json")
        if not path.is_file():
            self.skipTest("no saved benchmark")
        data = dashboard.load_benchmark(path)
        self.assertEqual([row["label"] for row in data["results"]], ["ft", "sampler"])
        self.assertEqual(data["results"][0]["accuracy"]["top1"], 0.8)
        self.assertEqual(data["results"][1]["accuracy"]["recognized_ok_rate"], 0.78)


class BenchmarkRouteTests(unittest.TestCase):
    def test_endpoint_returns_saved_run_after_login(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            report = root / "benchmark_stage2.json"
            report.write_text(
                json.dumps({"threshold": 0.85, "margin": 0.01, "k_search": 32, "results": []}),
                encoding="utf-8",
            )
            db_path = root / "auth.db"
            store = auth.AuthStore(db_path)
            store.ensure_initialized()
            dashboard.app.state.auth_store = store
            auth._rate_limiter = auth._LoginRateLimiter()
            previous = dashboard.BENCH_PATH
            dashboard.BENCH_PATH = report
            try:
                client = TestClient(dashboard.app)
                self.assertEqual(client.get("/api/dashboard/benchmark").status_code, 401)
                login = client.post("/api/auth/login", json={"username": "ramy", "password": "r"})
                self.assertEqual(login.status_code, 200)
                response = client.get("/api/dashboard/benchmark")
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()["k_search"], 32)
                self.assertEqual(response.json()["results"], [])
            finally:
                dashboard.BENCH_PATH = previous
