"""Contract tests use isolated SQLite and explicit upstream test doubles only."""
import importlib.util
from contextlib import closing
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
        cls.secret = patch.dict(os.environ, {"MAJORMATCH_HPC_TOKEN": "test-compute-credential-not-for-deploy"})
        cls.secret.start()
        cls.headers = cls.register("SYNTHETIC-CV-TEST")
        cls.other_headers = cls.register("SYNTHETIC-OTHER")

    @classmethod
    def register(cls, student_id):
        response = cls.client.post("/api/v1/auth/register", json={
            "student_id": student_id, "email": f"{student_id}@example.invalid",
            "full_name": "Test Student", "password": "test-only-password", "cohort": "K23",
        })
        assert response.status_code == 200, response.text
        return {"Authorization": f"Bearer {response.json()['token']}"}

    @classmethod
    def tearDownClass(cls):
        cls.secret.stop()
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

    def upload(self, data=None, authenticated=True):
        return self.client.post("/api/v1/profile/upload-transcript", data=data or {}, headers=self.headers if authenticated else {},
                                files={"file": ("synthetic.pdf", b"%PDF-1.7 synthetic test fixture", "application/pdf")})

    def test_anonymous_upload_does_not_write_a_default_student(self):
        mock, _ = self.upstream(httpx.Response(200, json=self.parsed()))
        with mock:
            response = self.upload(authenticated=False)
        self.assertEqual(response.status_code, 401)
        with sqlite3.connect(self.database) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM user_profiles").fetchone()[0], 0)

    def test_student_id_and_null_gpa_survive_handoff(self):
        mock, context = self.upstream(httpx.Response(200, json=self.parsed()))
        with mock:
            response = self.upload({"student_id": "SYNTHETIC-CV-TEST"})
        self.assertEqual(response.status_code, 200)
        forwarded = context.__aenter__.return_value.post.call_args.kwargs
        self.assertNotIn("student_id", forwarded["data"])
        self.assertNotEqual(forwarded["headers"], self.headers)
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
            response = self.client.post("/api/v1/assessment/calculate-match", headers=self.headers, json={"courses": [], "detected_skills": []})
        self.assertEqual(response.status_code, 503)
        self.assertNotIn("top_matches", response.json())

    def test_hpc_validation_is_not_converted_to_local_success(self):
        mock, _ = self.upstream(httpx.Response(422, json={"detail": "Invalid skills"}))
        with mock:
            response = self.client.post("/api/v1/assessment/calculate-match", headers=self.headers, json={})
        self.assertEqual(response.status_code, 422)

    def test_non_pdf_is_rejected_before_forwarding(self):
        response = self.client.post("/api/v1/profile/upload-transcript", headers=self.headers, files={"file": ("x.txt", b"x", "text/plain")})
        self.assertEqual(response.status_code, 415)

    def test_student_ownership_is_enforced_on_reads_and_writes(self):
        other = "SYNTHETIC-OTHER"
        for prefix, suffix in (("auth/me", ""), ("profile", ""), ("roadmaps", ""), ("roadmap", ""),
                               ("assessment", ""), ("chat/history", ""), ("chat/sessions", ""),
                               ("user", "/full-state"), ("survey/riasec", "")):
            path = f"/api/v1/{prefix}/{other}{suffix}"
            with self.subTest(path=path):
                self.assertEqual(self.client.get(path).status_code, 401)
                self.assertEqual(self.client.get(path, headers=self.headers).status_code, 403)
        for endpoint, data in (("survey/riasec", {}), ("chat/stream", {"message": "Test"}),
                               ("assessment/calculate-match", {}), ("roadmap/generate", {})):
            response = self.client.post(f"/api/v1/{endpoint}", headers=self.headers, json={**data, "student_id": other})
            self.assertEqual(response.status_code, 403, response.text)
        self.assertEqual(self.upload({"student_id": other}).status_code, 403)
        self.assertEqual(self.client.post(f"/api/v1/roadmap/{other}/progress", headers=self.headers,
                                         json={"target_major_id": "A", "completed_items": {}}).status_code, 403)

    def test_logout_and_expiration_invalidate_student_tokens(self):
        headers = self.register("SYNTHETIC-LOGOUT")
        path = "/api/v1/auth/me/SYNTHETIC-LOGOUT"
        self.assertEqual(self.client.get(path, headers=headers).status_code, 200)
        self.assertEqual(self.client.post("/api/v1/auth/logout", headers=headers).status_code, 200)
        self.assertEqual(self.client.get(path, headers=headers).status_code, 401)
        headers = self.register("SYNTHETIC-EXPIRED")
        with sqlite3.connect(self.database) as db:
            db.execute("UPDATE student_sessions SET expires_at = 0 WHERE student_id = 'SYNTHETIC-EXPIRED'")
        self.assertEqual(self.client.get("/api/v1/auth/me/SYNTHETIC-EXPIRED", headers=headers).status_code, 401)

    def test_roadmaps_keep_sources_and_progress_separate_per_major(self):
        for major in ("A", "B"):
            payload = {"target_major_id": major, "target_major": major, "curriculum_cohort_year": 2023,
                       "curriculum_sources": [f"https://example.invalid/{major}"],
                       "job_readiness_percentage": None, "phases": [
                           {"recommended_courses": [{"course_code": f"{major}101"}]}, {}, {},
                       ]}
            mock, context = self.upstream(httpx.Response(200, json=payload))
            with mock:
                response = self.client.post("/api/v1/roadmap/generate", headers=self.headers, json={"target_major_id": major})
            self.assertEqual(response.status_code, 200, response.text)
            forwarded = context.__aenter__.return_value.post.call_args.kwargs["json"]
            self.assertNotIn("student_id", forwarded)
            self.assertEqual(forwarded["curriculum_cohort_year"], 2023)

        path = "/api/v1/roadmap/SYNTHETIC-CV-TEST"
        progress = {"target_major_id": "A", "completed_items": {"A101": True}}
        self.assertEqual(self.client.post(f"{path}/progress", json=progress, headers=self.headers).status_code, 200)
        self.assertEqual(self.client.post(f"{path}/progress", json={**progress, "target_major_id": "B"},
                                         headers=self.headers).status_code, 422)
        state = self.client.get("/api/v1/user/SYNTHETIC-CV-TEST/full-state", headers=self.headers).json()
        roadmaps = {item["target_major_id"]: item for item in state["roadmaps"]}
        self.assertEqual(set(roadmaps), {"A", "B"})
        self.assertEqual(roadmaps["A"]["completed_items"], {"A101": True})
        self.assertEqual(roadmaps["B"]["completed_items"], {})
        self.assertEqual(roadmaps["B"]["curriculum_sources"], ["https://example.invalid/B"])
        self.assertEqual(roadmaps["B"]["curriculum_cohort_year"], 2023)

    def test_legacy_migration_preserves_record_and_leaves_unknown_sources_empty(self):
        with tempfile.TemporaryDirectory() as temp:
            legacy_path = str(Path(temp) / "legacy.db")
            with closing(sqlite3.connect(legacy_path)) as db, db:
                db.execute("""CREATE TABLE roadmaps (student_id TEXT PRIMARY KEY, target_major_id TEXT NOT NULL,
                           target_major_name TEXT NOT NULL, job_readiness_percentage REAL NOT NULL, phases_data TEXT NOT NULL,
                           completed_items TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL)""")
                db.execute("INSERT INTO roadmaps VALUES ('LEGACY','A','A',45,'[]','{}','before','before')")
            with patch.object(self.gateway, "DB_PATH", legacy_path):
                self.gateway.init_db()
                self.gateway.init_db()
                with closing(sqlite3.connect(legacy_path)) as db:
                    row = db.execute("SELECT student_id, target_major_id, curriculum_cohort_year, curriculum_sources FROM roadmaps").fetchone()
            self.assertEqual(row, ("LEGACY", "A", None, "[]"))

    def test_chat_passes_server_owned_profile_and_no_student_token(self):
        owner = "SYNTHETIC-CV-TEST"
        response = self.client.post(f"/api/v1/profile/{owner}", headers=self.headers,
                                    json={"detected_skills": ["Python"], "total_credits": 20})
        self.assertEqual(response.status_code, 200, response.text)
        upstream = AsyncMock()
        upstream.status_code = 200

        async def events():
            yield b'event: message\ndata: {"token":"Test","done":true}\n\n'

        upstream.aiter_bytes = events
        context = AsyncMock()
        client = context.__aenter__.return_value
        stream = client.stream = unittest.mock.MagicMock()
        stream.return_value.__aenter__.return_value = upstream
        with patch.object(self.gateway.httpx, "AsyncClient", return_value=context):
            response = self.client.post("/api/v1/chat/stream", headers=self.headers, json={
                "message": "Ky nang trong ho so cua toi?", "target_major_id": "NO-SAVED-ROADMAP",
                "gateway_profile_context": {"profile": {"detected_skills": ["Wrong student"]}},
            })
        self.assertEqual(response.status_code, 200)
        self.assertIn('"done":true', response.text)
        forwarded = stream.call_args.kwargs
        self.assertNotIn("student_id", forwarded["json"])
        self.assertEqual(forwarded["json"]["gateway_profile_context"]["profile"]["detected_skills"], ["Python"])
        self.assertEqual(forwarded["json"]["gateway_profile_context"]["roadmap"], {})
        self.assertNotEqual(forwarded["headers"], self.headers)


if __name__ == "__main__":
    unittest.main(verbosity=2)
