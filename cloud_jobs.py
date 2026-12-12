"""Durable Gateway jobs dispatched by SQS. Queue messages contain opaque IDs only."""

import asyncio
from contextlib import closing
import json
import logging
import secrets
import time

from fastapi import HTTPException
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from cloud_metrics import metric

MAX_ATTEMPTS = 5
LEASE_SECONDS = 600
RETENTION_SECONDS = 86400
logger = logging.getLogger(__name__)


class CloudJobs:
    def __init__(self, db, sqs, queue_url, run, store):
        self.db, self.sqs, self.queue_url = db, sqs, queue_url
        self.run, self.store = run, store

    @staticmethod
    def initialize(conn):
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS cloud_jobs (
                id TEXT PRIMARY KEY, owner TEXT NOT NULL, kind TEXT NOT NULL,
                request_id TEXT NOT NULL, payload TEXT, attachment BLOB,
                status TEXT NOT NULL DEFAULT 'queued', attempts INTEGER NOT NULL DEFAULT 0,
                published INTEGER NOT NULL DEFAULT 0, lease_until REAL NOT NULL DEFAULT 0,
                created REAL NOT NULL, updated REAL NOT NULL, http_status INTEGER, result TEXT
            );
            CREATE INDEX IF NOT EXISTS cloud_jobs_dispatch ON cloud_jobs(status, published, created);
        """)

    def submit(self, owner, kind, payload, request_id, attachment=None):
        job_id = secrets.token_hex(16)
        now = time.time()
        with closing(self.db()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            pending_count = conn.execute("""
                SELECT count(*) FROM cloud_jobs WHERE status IN ('queued','running')
            """).fetchone()[0]
            if pending_count >= 100:
                raise HTTPException(503, "Hàng đợi đang đầy. Vui lòng thử lại sau.")
            active = conn.execute("""
                SELECT id FROM cloud_jobs WHERE owner=? AND kind=? AND status IN ('queued','running')
                AND (? <> 'Roadmap' OR json_extract(payload, '$.target_major_id')=?)
            """, (owner, kind, kind, payload.get("target_major_id"))).fetchone()
            if active:
                raise HTTPException(409, "Bạn đang có tác vụ cùng loại. Hãy chờ xử lý xong.")
            conn.execute("""
                INSERT INTO cloud_jobs (id, owner, kind, request_id, payload, attachment, created, updated)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (job_id, owner, kind, request_id, json.dumps(payload), attachment, now, now))
        return JSONResponse({"job_id": job_id, "status": "queued"}, status_code=202,
                            headers={"Location": f"/api/v1/jobs/{job_id}", "Retry-After": "2"})

    def status(self, job_id, owner):
        with closing(self.db()) as conn:
            row = conn.execute("""
                SELECT status, attempts, result, http_status FROM cloud_jobs WHERE id=? AND owner=?
            """, (job_id, owner)).fetchone()
        if not row:
            raise HTTPException(404, "Không tìm thấy tác vụ.")
        return {"job_id": job_id, "status": row["status"], "attempts": row["attempts"],
                "http_status": row["http_status"], "result": json.loads(row["result"]) if row["result"] else None}

    def publish_pending(self):
        now = time.time()
        with closing(self.db()) as conn, conn:
            conn.execute("""UPDATE cloud_jobs SET status='failed', payload=NULL, attachment=NULL,
                             http_status=504, result=?, updated=?
                             WHERE status IN ('queued','running') AND created<? AND lease_until<=?""",
                         (json.dumps({"detail": "Tác vụ đã hết hạn. Hãy gửi lại."}), now,
                          now - RETENTION_SECONDS, now))
            conn.execute("DELETE FROM cloud_jobs WHERE status IN ('succeeded','failed') AND updated<?",
                         (now - RETENTION_SECONDS,))
            pending = conn.execute("""SELECT id FROM cloud_jobs WHERE status='queued' AND published=0
                                    ORDER BY created LIMIT 20""").fetchall()
        for row in pending:
            self.sqs.send_message(QueueUrl=self.queue_url, MessageBody=row["id"])
            with closing(self.db()) as conn, conn:
                conn.execute("UPDATE cloud_jobs SET published=1 WHERE id=?", (row["id"],))

    def claim(self, job_id):
        now = time.time()
        with closing(self.db()) as conn, conn:
            row = conn.execute("""
                UPDATE cloud_jobs SET status='running', attempts=attempts+1, updated=?, lease_until=?
                WHERE id=? AND (status='queued' OR (status='running' AND lease_until<=?))
                RETURNING *
            """, (now, now + LEASE_SECONDS, job_id, now)).fetchone()
            if row:
                return row, False
            current = conn.execute("SELECT status FROM cloud_jobs WHERE id=?", (job_id,)).fetchone()
            return None, not current or current["status"] in ("succeeded", "failed")

    def finish(self, row, status_code, result, retry=False):
        now = time.time()
        success = status_code == 200
        with closing(self.db()) as conn, conn:
            cur = conn.execute("""
                UPDATE cloud_jobs SET status=?, updated=?, lease_until=0, http_status=?, result=?,
                attachment=CASE WHEN ? THEN attachment ELSE NULL END,
                payload=CASE WHEN ? THEN payload ELSE NULL END
                WHERE id=? AND status='running' AND attempts=?
            """, ("queued" if retry else "succeeded" if success else "failed", now,
                  None if retry else status_code, None if retry else json.dumps(result, ensure_ascii=False),
                  retry, retry, row["id"], row["attempts"]))
            if not cur.rowcount:
                return False
            if success:
                saved = self.store(conn, row["kind"], row["owner"], result)
                if saved is not None:
                    conn.execute("UPDATE cloud_jobs SET result=? WHERE id=?",
                                 (json.dumps(saved, ensure_ascii=False), row["id"]))
        return True

    async def process(self, message):
        receipt = message["ReceiptHandle"]
        row, remove = await run_in_threadpool(self.claim, message["Body"])
        if not row:
            if remove:
                await run_in_threadpool(self.sqs.delete_message, QueueUrl=self.queue_url, ReceiptHandle=receipt)
            return
        started = time.monotonic()
        wait_ms = max(0, (time.time() - row["created"]) * 1000)
        try:
            if row["attempts"] > MAX_ATTEMPTS:
                raise HTTPException(503, "Tác vụ đã hết số lần thử.")
            result = await self.run(row["kind"], row["owner"], json.loads(row["payload"]),
                                    row["attachment"], row["request_id"])
            status_code = 200
        except HTTPException as exc:
            status_code, result = exc.status_code, {"detail": exc.detail}
        except Exception as exc:
            logger.error("Job processing failed request_id=%s error_type=%s", row["request_id"], type(exc).__name__)
            status_code, result = 500, {"detail": "Không thể xử lý tác vụ. Hãy thử lại."}
        retry = status_code in (429, 500, 502, 503, 504) and row["attempts"] < MAX_ATTEMPTS
        if not await run_in_threadpool(self.finish, row, status_code, result, retry):
            return
        metric("Gateway", row["kind"], row["request_id"], JobDurationMs=(time.monotonic() - started) * 1000,
               JobWaitMs=wait_ms,
               JobCompleted=int(status_code == 200), JobRetried=int(retry),
               JobFailed=int(status_code != 200 and not retry))
        if retry:
            await run_in_threadpool(self.sqs.change_message_visibility, QueueUrl=self.queue_url,
                                    ReceiptHandle=receipt, VisibilityTimeout=min(300, 15 * 2 ** (row["attempts"] - 1)))
        else:
            await run_in_threadpool(self.sqs.delete_message, QueueUrl=self.queue_url, ReceiptHandle=receipt)

    async def dispatch(self):
        while True:
            try:
                await run_in_threadpool(self.publish_pending)
            except Exception as exc:
                logger.error("Job publishing failed error_type=%s", type(exc).__name__)
                metric("Gateway", "Queue", None, QueueErrors=1)
            await asyncio.sleep(2)

    async def consume(self):
        while True:
            try:
                received = await run_in_threadpool(self.sqs.receive_message, QueueUrl=self.queue_url,
                                                   MaxNumberOfMessages=1, WaitTimeSeconds=10,
                                                   VisibilityTimeout=LEASE_SECONDS)
                for message in received.get("Messages", []):
                    await self.process(message)
            except Exception as exc:
                logger.error("Job queue loop failed error_type=%s", type(exc).__name__)
                metric("Gateway", "Queue", None, QueueErrors=1)
                await asyncio.sleep(5)

    async def serve(self):
        await asyncio.gather(self.dispatch(), self.consume())
