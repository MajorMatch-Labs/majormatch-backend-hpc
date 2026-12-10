"""Contract tests use isolated SQLite and explicit upstream test doubles only."""
import importlib.util
import json
import os
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
from fastapi.testclient import TestClient


class GatewayIngestionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix="cv-gateway-regression-")
        cls.database = str(Path(cls.temp.name) / "test.db")
        with patch.dict(os.environ, {"MAJORMATCH_DB_PATH": cls.database, "MAJORMATCH_BACKUP_DIR": str(Path(cls.temp.name) / "backups")}):
            spec = importlib.util.spec_from_file_location("cv_gateway_regression", Path(__file__).resolve().parents[1] / "cloud_gateway.py")
            cls.gateway = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = cls.gateway
            spec.loader.exec_module(cls.gateway)
        cls.client = TestClient(cls.gateway.app)

    @classmethod
    def tearDownClass(cls):
        cls.client.close()
        cls.temp.cleanup()

    def setUp(self):
        with sqlite3.connect(self.database) as db:
            db.execute("DELETE FROM user_profiles")

    def upstream(self, response=None, error=None):
        context = AsyncMock()
        if error:
            context.__aenter__.return_value.post.side_effect = error
        else:
            context.__aenter__.return_value.post.return_value = response
        return patch.object(self.gateway.httpx, "AsyncClient", return_value=context), context

    @staticmethod
    def parsed():
        return {"request_id": "synthetic-test", "status": "success", "parsing_duration_ms": 1.0,
                "profile_data": {"is_valid_profile": True, "document_type": "cv", "cumulative_gpa": None,
                                 "total_credits": 0, "courses": [], "detected_skills": ["Python"],
                                 "missing_fields": ["cumulative_gpa", "total_credits"]}}

    def upload(self, data=None):
        return self.client.post("/api/v1/profile/upload-transcript", data=data or {},
                                files={"file": ("synthetic.pdf", b"%PDF-1.7 synthetic test fixture", "application/pdf")})

    def test_anonymous_upload_does_not_write_a_default_student(self):
        mock, _ = self.upstream(httpx.Response(200, json=self.parsed()))
        with mock:
            response = self.upload()
        self.assertEqual(response.status_code, 200)
        with sqlite3.connect(self.database) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM user_profiles").fetchone()[0], 0)

    def test_student_id_and_null_gpa_survive_handoff(self):
        mock, context = self.upstream(httpx.Response(200, json=self.parsed()))
        with mock:
            response = self.upload({"student_id": "SYNTHETIC-CV-TEST"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(context.__aenter__.return_value.post.call_args.kwargs["data"]["student_id"], "SYNTHETIC-CV-TEST")
        with sqlite3.connect(self.database) as db:
            row = db.execute("SELECT student_id, cumulative_gpa, detected_skills FROM user_profiles").fetchone()
        self.assertEqual(row, ("SYNTHETIC-CV-TEST", None, json.dumps(["Python"])))

    def test_unreadable_cv_error_is_preserved_and_not_saved(self):
        error = {"detail": {"code": "NO_READABLE_TEXT", "message": "Upload a clearer PDF"}}
        mock, _ = self.upstream(httpx.Response(422, json=error))
        with mock:
            response = self.upload({"student_id": "SYNTHETIC-CV-TEST"})
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json(), error)
        with sqlite3.connect(self.database) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM user_profiles").fetchone()[0], 0)

    def test_offline_upload_is_503_not_a_sample_profile(self):
        mock, _ = self.upstream(error=httpx.ConnectError("Synthetic offline condition"))
        with mock:
            response = self.upload()
        self.assertEqual(response.status_code, 503)
        self.assertNotIn("profile_data", response.json())

    def test_timed_out_upload_is_504(self):
        mock, _ = self.upstream(error=httpx.ReadTimeout("Synthetic timeout"))
        with mock:
            response = self.upload()
        self.assertEqual(response.status_code, 504)

    def test_offline_assessment_does_not_invent_radar_or_skills(self):
        mock, _ = self.upstream(error=httpx.ConnectError("Synthetic offline condition"))
        with mock:
            response = self.client.post("/api/v1/assessment/calculate-match", json={"courses": [], "detected_skills": []})
        self.assertEqual(response.status_code, 503)
        self.assertNotIn("top_matches", response.json())

    def test_hpc_validation_is_not_converted_to_local_success(self):
        mock, _ = self.upstream(httpx.Response(422, json={"detail": "Invalid skills"}))
        with mock:
            response = self.client.post("/api/v1/assessment/calculate-match", json={})
        self.assertEqual(response.status_code, 422)

    def test_non_pdf_is_rejected_before_forwarding(self):
        response = self.client.post("/api/v1/profile/upload-transcript", files={"file": ("x.txt", b"x", "text/plain")})
        self.assertEqual(response.status_code, 415)


if __name__ == "__main__":
    unittest.main(verbosity=2)
