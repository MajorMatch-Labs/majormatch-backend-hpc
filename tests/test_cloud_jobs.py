from contextlib import closing
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

from fastapi import HTTPException

from cloud_jobs import CloudJobs


class CloudJobTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        import boto3
        from moto import mock_aws

        emulator = mock_aws()
        emulator.start()
        self.addCleanup(emulator.stop)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        database = Path(temporary.name) / "jobs.db"

        def db():
            conn = sqlite3.connect(database)
            conn.row_factory = sqlite3.Row
            return conn

        self.db = db
        self.sqs = boto3.client("sqs", region_name="ap-southeast-1")
        self.url = self.sqs.create_queue(QueueName="jobs")["QueueUrl"]
        self.run_job = AsyncMock(return_value={"profile_data": {"is_valid_profile": True}})

        def store(conn, kind, owner, response):
            conn.execute("INSERT INTO saved VALUES (?, ?)", (owner, kind))

        with closing(db()) as conn:
            CloudJobs.initialize(conn)
            conn.execute("CREATE TABLE saved (owner TEXT, kind TEXT)")
        self.jobs = CloudJobs(db, self.sqs, self.url, self.run_job, store)

    def submit(self):
        response = self.jobs.submit("owner", "Pdf", {"filename": "sample.pdf"}, "a" * 32, b"private pdf")
        self.assertEqual(response.status_code, 202)
        return json.loads(response.body)["job_id"]

    def receive(self):
        return self.sqs.receive_message(QueueUrl=self.url, VisibilityTimeout=30)["Messages"][0]

    async def test_cross_account_and_duplicate_delivery(self):
        job_id = self.submit()
        with self.assertRaises(HTTPException) as other:
            self.jobs.status(job_id, "another account")
        self.assertEqual(other.exception.status_code, 404)
        with self.assertRaises(HTTPException) as duplicate:
            self.submit()
        self.assertEqual(duplicate.exception.status_code, 409)
        self.jobs.publish_pending()
        message = self.receive()
        self.assertEqual(message["Body"], job_id)
        self.sqs.send_message(QueueUrl=self.url, MessageBody=job_id)
        await self.jobs.process(message)
        await self.jobs.process(self.receive())
        self.run_job.assert_awaited_once()
        self.assertEqual(self.jobs.status(job_id, "owner")["status"], "succeeded")
        with closing(self.db()) as conn:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM saved").fetchone()[0], 1)
            self.assertIsNone(conn.execute("SELECT attachment FROM cloud_jobs").fetchone()[0])

    async def test_hpc_outage_retry_and_gateway_restart(self):
        job_id = self.submit()
        self.run_job.side_effect = [HTTPException(503, "HPC offline"), {}]
        self.jobs.publish_pending()
        message = self.receive()
        await self.jobs.process(message)
        self.assertEqual(self.jobs.status(job_id, "owner")["status"], "queued")
        self.sqs.change_message_visibility(QueueUrl=self.url, ReceiptHandle=message["ReceiptHandle"], VisibilityTimeout=0)
        replacement = CloudJobs(self.db, self.sqs, self.url, self.run_job, self.jobs.store)
        await replacement.process(self.receive())
        status = replacement.status(job_id, "owner")
        self.assertEqual((status["status"], status["attempts"]), ("succeeded", 2))

    async def test_terminal_error_is_not_retried_and_pdf_is_removed(self):
        job_id = self.submit()
        self.run_job.side_effect = HTTPException(422, "Invalid document")
        self.jobs.publish_pending()
        await self.jobs.process(self.receive())
        self.assertEqual(self.jobs.status(job_id, "owner")["http_status"], 422)
        with closing(self.db()) as conn:
            row = conn.execute("SELECT attachment, payload FROM cloud_jobs").fetchone()
            self.assertEqual(tuple(row), (None, None))

    async def test_lease_recovery_fences_old_worker(self):
        job_id = self.submit()
        first, _ = self.jobs.claim(job_id)
        with patch("cloud_jobs.time.time", return_value=first["lease_until"] + 1):
            second, _ = self.jobs.claim(job_id)
        self.assertFalse(self.jobs.finish(first, 200, {}))
        self.assertTrue(self.jobs.finish(second, 200, {}))


if __name__ == "__main__":
    unittest.main()
