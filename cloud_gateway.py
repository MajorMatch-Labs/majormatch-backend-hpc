"""
Cloud Gateway Persistence Service - MajorMatch AWS Cloud Tier.
Chạy trên AWS EC2, đóng vai trò Cổng Lưu trữ Bền vững & Điều phối Hybrid Cloud:
- Đọc/Ghi trực tiếp CSDL SQLite trên AWS EC2 (bảo toàn 100% dữ liệu khi HPC Node ngoại tuyến).
- Chuyển tiếp tác vụ AI nặng (LLM, RAG, Cosine Matrix) về Private HPC Compute Node (Legion PC).
"""

import asyncio
import os
import sqlite3
import json
import time
import hashlib
import hmac
import re
import secrets
from contextlib import asynccontextmanager, closing, suppress
from typing import Dict, Any, Optional, List

from fastapi import FastAPI, Request, HTTPException, status, UploadFile, File, Form, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
import httpx
from starlette.concurrency import run_in_threadpool
from cloud_jobs import CloudJobs
from cloud_metrics import metric, request_id, request_id_context
from pydantic import BaseModel, ConfigDict, Field

HPC_BASE_URL = os.getenv("HPC_BASE_URL", "http://127.0.0.1:8000")
DB_PATH = os.getenv("MAJORMATCH_DB_PATH", os.path.expanduser("~/data/majormatch.db"))
BACKUP_DIR = os.getenv("MAJORMATCH_BACKUP_DIR", os.path.expanduser("~/data/backups"))
STUDENT_SESSION_SECONDS = 24 * 60 * 60
HPC_ANALYSIS_TIMEOUT = 275.0
HPC_ROADMAP_TIMEOUT = 120.0
os.makedirs(os.path.dirname(os.path.abspath(DB_PATH)), exist_ok=True)

JOB_QUEUE_URL = os.getenv("MAJORMATCH_JOB_QUEUE_URL", "")

@asynccontextmanager
async def lifespan(app):
    task = probe = None
    try:
        app.state.jobs = None
        if JOB_QUEUE_URL:
            import boto3
            from botocore.config import Config
            sqs = boto3.client("sqs", endpoint_url=os.getenv("MAJORMATCH_SQS_ENDPOINT") or None,
                               config=Config(connect_timeout=3, read_timeout=15,
                                             retries={"total_max_attempts": 2}))
            app.state.jobs = CloudJobs(get_db, sqs, JOB_QUEUE_URL, run_cloud_job, store_cloud_job)
            task = asyncio.create_task(app.state.jobs.serve())
        if os.getenv("MAJORMATCH_METRICS_NAMESPACE"):
            probe = asyncio.create_task(monitor_hpc())
        yield
    finally:
        for pending in (task, probe):
            if pending:
                pending.cancel()
                with suppress(asyncio.CancelledError):
                    await pending


app = FastAPI(
    lifespan=lifespan,
    title="MajorMatch Cloud Gateway Persistence Engine",
    description="Dịch vụ lưu trữ bền vững trên AWS EC2 kết hợp điều phối tính toán Hybrid Cloud.",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def prevent_private_response_caching(request: Request, call_next):
    identity = request_id()
    request.state.request_id = identity
    context = request_id_context.set(identity)
    start = time.monotonic()
    try:
        response = await call_next(request)
    finally:
        request_id_context.reset(context)
    response.headers["X-Request-ID"] = identity
    operation = getattr(request.scope.get("route"), "name", "Unmatched")
    metric("Gateway", operation, identity, RequestDurationMs=(time.monotonic() - start) * 1000,
           Requests=1, ServerErrors=int(response.status_code >= 500))
    if request.url.path.startswith("/api/") and request.url.path != "/api/v1/health":
        response.headers["Cache-Control"] = "no-store, no-transform"
    return response


# =============================================================================
# QUẢN TRỊ CSDL SQLITE TRÊN AWS EC2
# =============================================================================

def get_db():
    conn = sqlite3.connect(DB_PATH, timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA synchronous = NORMAL;")
    return conn


def init_db():
    conn = get_db()
    with conn:
        conn.execute("BEGIN IMMEDIATE")
        columns = conn.execute("PRAGMA table_info(roadmaps)").fetchall()
        legacy_roadmaps = bool(columns) and not any(row["name"] == "target_major_id" and row["pk"] for row in columns)
        if legacy_roadmaps:
            conn.execute("ALTER TABLE roadmaps RENAME TO roadmaps_legacy")
        conn.execute("""
        CREATE TABLE IF NOT EXISTS roadmaps (
            student_id TEXT NOT NULL,
            target_major_id TEXT NOT NULL,
            target_major_name TEXT NOT NULL,
            job_readiness_percentage REAL,
            initial_readiness_score REAL,
            curriculum_cohort_year INTEGER,
            curriculum_sources TEXT NOT NULL DEFAULT '[]',
            phases_data TEXT NOT NULL,
            completed_items TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            PRIMARY KEY (student_id, target_major_id)
        );
        """)
        if legacy_roadmaps:
            old_columns = {row["name"] for row in columns}
            cohort = "curriculum_cohort_year" if "curriculum_cohort_year" in old_columns else "NULL"
            sources = "COALESCE(curriculum_sources, '[]')" if "curriculum_sources" in old_columns else "'[]'"
            conn.execute(f"""
                INSERT INTO roadmaps (student_id, target_major_id, target_major_name,
                    job_readiness_percentage, initial_readiness_score, curriculum_cohort_year, curriculum_sources,
                    phases_data, completed_items, created_at, updated_at)
                SELECT student_id, target_major_id, target_major_name,
                    job_readiness_percentage, job_readiness_percentage, {cohort}, {sources},
                    phases_data, completed_items, created_at, updated_at
                FROM roadmaps_legacy
            """)
            conn.execute("DROP TABLE roadmaps_legacy")
        elif columns and not any(row["name"] == "initial_readiness_score" for row in columns):
            conn.execute("ALTER TABLE roadmaps ADD COLUMN initial_readiness_score REAL")
            conn.execute("UPDATE roadmaps SET initial_readiness_score = job_readiness_percentage")
        conn.execute("""
        CREATE TABLE IF NOT EXISTS assessments (
            student_id TEXT PRIMARY KEY,
            target_career TEXT NOT NULL,
            assessment_data TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        """)
        conn.execute("""
        CREATE TABLE IF NOT EXISTS user_profiles (
            student_id TEXT PRIMARY KEY,
            full_name TEXT,
            cumulative_gpa REAL,
            total_credits INTEGER,
            courses_data TEXT,
            detected_skills TEXT,
            riasec_scores TEXT,
            career_tags TEXT,
            updated_at TEXT NOT NULL
        );
        """)
        conn.execute("""
        CREATE TABLE IF NOT EXISTS chat_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            session_id TEXT DEFAULT 'default',
            created_at TEXT NOT NULL
        );
        """)
        conn.execute("""
        CREATE TABLE IF NOT EXISTS riasec_surveys (
            student_id TEXT PRIMARY KEY,
            answers_json TEXT NOT NULL,
            scores_json TEXT NOT NULL,
            dominant_code TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        """)
        conn.execute("""
        CREATE TABLE IF NOT EXISTS users (
            student_id TEXT PRIMARY KEY,
            email TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            full_name TEXT NOT NULL,
            university TEXT DEFAULT 'Trường Đại học CNTT & TT Việt - Hàn (VKU)',
            major TEXT DEFAULT 'Khoa học Dữ liệu & Trí tuệ Nhân tạo',
            cohort TEXT DEFAULT 'K23',
            role TEXT DEFAULT 'student',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        """)
        conn.execute("""
        CREATE TABLE IF NOT EXISTS admin_audit (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            actor TEXT NOT NULL,
            action TEXT NOT NULL,
            resource TEXT NOT NULL,
            detail TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL
        );
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS student_sessions (
                token_hash TEXT PRIMARY KEY,
                student_id TEXT NOT NULL,
                expires_at INTEGER NOT NULL
            )
        """)
        try:
            conn.execute("ALTER TABLE chat_history ADD COLUMN session_id TEXT DEFAULT 'default';")
        except Exception:
            pass
        try:
            conn.execute("ALTER TABLE users ADD COLUMN role TEXT DEFAULT 'student';")
        except Exception:
            pass
        try:
            r = conn.execute("SELECT student_id FROM users WHERE student_id = 'admin';").fetchone()
            admin_password = os.getenv("MAJORMATCH_ADMIN_PASSWORD")
            if not r and admin_password:
                admin_pwd = hash_password(admin_password)
                now_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                conn.execute("""
                INSERT INTO users (student_id, email, password_hash, full_name, university, major, cohort, role, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """, ("admin", "admin@majormatch.vku.udn.vn", admin_pwd, "Quản trị viên Hệ thống (Site Admin)", "VKU - MajorMatch Core Team", "Quản trị Hệ thống & Đào tạo", "ADMIN", "admin", now_iso, now_iso))
        except Exception:
            pass
    conn.close()

ADMIN_ALLOWED_TABLES = ["users", "user_profiles", "roadmaps", "assessments", "chat_history", "riasec_surveys"]
ADMIN_DELETABLE_TABLES = ["user_profiles", "roadmaps", "assessments", "chat_history", "riasec_surveys"]


def student_token_hash(request: Request) -> str:
    scheme, _, token = request.headers.get("authorization", "").partition(" ")
    if scheme.casefold() != "bearer" or not token.startswith("mm_student_v1.") or len(token) != 57:
        raise HTTPException(401, "Vui lòng đăng nhập lại để tiếp tục.")
    return hashlib.sha256(token.encode()).hexdigest()


def issue_student_session(student_id: str) -> str:
    token = f"mm_student_v1.{secrets.token_urlsafe(32)}"
    now = int(time.time())
    with closing(get_db()) as conn, conn:
        conn.execute("DELETE FROM student_sessions WHERE expires_at <= ?", (now,))
        conn.execute("INSERT INTO student_sessions VALUES (?, ?, ?)", (
            hashlib.sha256(token.encode()).hexdigest(), student_id, now + STUDENT_SESSION_SECONDS,
        ))
    return token


def require_student(request: Request) -> str:
    token_hash = student_token_hash(request)
    with closing(get_db()) as conn:
        row = conn.execute("""
            SELECT s.student_id FROM student_sessions s JOIN users u ON u.student_id = s.student_id
            WHERE s.token_hash = ? AND s.expires_at > ? AND COALESCE(u.role, 'student') = 'student'
        """, (token_hash, int(time.time()))).fetchone()
    if not row:
        raise HTTPException(401, "Phiên đăng nhập đã hết hạn. Vui lòng đăng nhập lại.")
    return row["student_id"]


def verify_student_id(student_id: str, requested_id: Any) -> None:
    if requested_id is not None and requested_id != student_id:
        raise HTTPException(403, "Bạn không có quyền truy cập hồ sơ này.")


def require_owner(student_id: str, owner: str = Depends(require_student)) -> str:
    verify_student_id(owner, student_id)
    return owner


def hpc_headers() -> dict[str, str]:
    token = os.getenv("MAJORMATCH_HPC_TOKEN", "")
    if len(token) < 32:
        raise HTTPException(503, "Kết nối riêng tới node HPC chưa được cấu hình.")
    headers = {"Authorization": f"Bearer {token}"}
    identity = request_id_context.get()
    if identity:
        headers["X-Request-ID"] = identity
    return headers


async def json_object(request: Request) -> dict[str, Any]:
    try:
        data = await request.json()
    except ValueError:
        data = None
    if not isinstance(data, dict):
        raise HTTPException(400, "Dữ liệu JSON không hợp lệ.")
    return data


def student_cohort(student_id: str, recorded_cohort: Optional[str]) -> Optional[int]:
    match = re.fullmatch(r"(\d{2})[A-Z]{2,4}\d+", student_id, re.I)
    if match:
        return 2000 + int(match[1])
    match = re.fullmatch(r"K?(?:20)?(\d{2})", (recorded_cohort or "").strip(), re.I)
    return 2000 + int(match[1]) if match else None


def profile_record(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "student_id": row["student_id"], "full_name": row["full_name"],
        "cumulative_gpa": row["cumulative_gpa"], "total_credits": row["total_credits"],
        "courses": json.loads(row["courses_data"] or "[]"),
        "detected_skills": json.loads(row["detected_skills"] or "[]"),
        "riasec_scores": json.loads(row["riasec_scores"] or "{}"),
        "career_tags": json.loads(row["career_tags"] or "[]"), "updated_at": row["updated_at"],
    }


def roadmap_record(row: sqlite3.Row) -> dict[str, Any]:
    phases = json.loads(row["phases_data"])
    return {
        "student_id": row["student_id"], "target_major_id": row["target_major_id"],
        "target_major": row["target_major_name"], "curriculum_cohort_year": row["curriculum_cohort_year"],
        "curriculum_sources": json.loads(row["curriculum_sources"]),
        "job_readiness_percentage": row["job_readiness_percentage"],
        "readiness_score": row["job_readiness_percentage"], "phases": phases, "semesters": phases,
        "initial_readiness_score": row["initial_readiness_score"],
        "completed_items": json.loads(row["completed_items"]),
        "created_at": row["created_at"], "updated_at": row["updated_at"],
    }


def student_roadmaps(conn: sqlite3.Connection, student_id: str) -> list[dict[str, Any]]:
    rows = conn.execute("""
        SELECT * FROM roadmaps WHERE student_id = ? ORDER BY updated_at DESC, target_major_id
    """, (student_id,))
    return [roadmap_record(row) for row in rows]


def roadmap_for_major(conn: sqlite3.Connection, student_id: str, major_id: Optional[str]) -> Optional[dict[str, Any]]:
    if major_id:
        row = conn.execute("SELECT * FROM roadmaps WHERE student_id = ? AND target_major_id = ?", (student_id, major_id)).fetchone()
    else:
        row = conn.execute("SELECT * FROM roadmaps WHERE student_id = ? ORDER BY updated_at DESC, target_major_id LIMIT 1", (student_id,)).fetchone()
    return roadmap_record(row) if row is not None else None


def issue_admin_token(password_hash: str) -> str:
    """Create an eight-hour admin session signed with the stored credential hash."""
    expires = int(time.time()) + 8 * 60 * 60
    nonce = secrets.token_hex(16)
    payload = f"{expires}.{nonce}"
    signature = hmac.new(password_hash.encode(), payload.encode(), hashlib.sha256).hexdigest()
    return f"mm_admin_v1.{payload}.{signature}"


def require_admin(request: Request) -> None:
    """Reject missing, expired, or forged admin bearer tokens."""
    unauthorized = HTTPException(status_code=401, detail="Phiên quản trị không hợp lệ hoặc đã hết hạn. Vui lòng đăng nhập lại.")
    authorization = request.headers.get("authorization", "")
    if not authorization.startswith("Bearer mm_admin_v1."):
        raise unauthorized
    parts = authorization.removeprefix("Bearer mm_admin_v1.").split(".")
    if len(parts) != 3:
        raise unauthorized
    expires_text, nonce, signature = parts
    if not expires_text.isdigit() or len(nonce) != 32 or len(signature) != 64:
        raise unauthorized
    expires = int(expires_text)
    if expires < time.time() or expires > time.time() + 8 * 60 * 60:
        raise unauthorized
    conn = get_db()
    try:
        row = conn.execute("SELECT password_hash FROM users WHERE student_id = 'admin' AND role = 'admin'").fetchone()
    finally:
        conn.close()
    if not row:
        raise unauthorized
    payload = f"{expires_text}.{nonce}"
    expected = hmac.new(row["password_hash"].encode(), payload.encode(), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(signature, expected):
        raise unauthorized


def record_admin_event(action: str, resource: str, detail: str = "") -> None:
    """Persist a minimal admin action record without secrets or request payloads."""
    conn = get_db()
    try:
        conn.execute(
            "INSERT INTO admin_audit (actor, action, resource, detail, created_at) VALUES (?, ?, ?, ?, ?)",
            ("admin", action, resource, detail[:160], time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())),
        )
        conn.commit()
    finally:
        conn.close()

# =============================================================================
# ENDPOINT NHÓM ADMIN: QUẢN TRỊ & THAO TÁC CƠ SỞ DỮ LIỆU
# =============================================================================

@app.get("/api/v1/admin/stats")
async def get_admin_db_stats(_: None = Depends(require_admin)):
    """Tổng quan dung lượng, trạng thái WAL và số lượng bản ghi của CSDL SQLite trên Cloud."""
    db_size_kb = 0
    wal_size_kb = 0
    if os.path.exists(DB_PATH):
        db_size_kb = round(os.path.getsize(DB_PATH) / 1024, 1)
    wal_path = f"{DB_PATH}-wal"
    if os.path.exists(wal_path):
        wal_size_kb = round(os.path.getsize(wal_path) / 1024, 1)

    table_counts = {}
    conn = get_db()
    cursor = conn.cursor()
    for tbl in ADMIN_ALLOWED_TABLES:
        try:
            cursor.execute(f"SELECT COUNT(*) FROM {tbl}")
            table_counts[tbl] = cursor.fetchone()[0]
        except Exception:
            table_counts[tbl] = 0
    conn.close()

    # Kiểm tra thời gian backup gần nhất
    backup_dir = BACKUP_DIR
    latest_backup = "Chưa có bản backup"
    backup_count = 0
    if os.path.exists(backup_dir):
        files = [os.path.join(backup_dir, f) for f in os.listdir(backup_dir) if f.endswith(".db")]
        backup_count = len(files)
        if files:
            newest = max(files, key=os.path.getmtime)
            latest_backup = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(os.path.getmtime(newest)))

    return {
        "status": "success",
        "engine": "SQLite WAL Mode",
        "db_path": DB_PATH,
        "db_size_kb": db_size_kb,
        "wal_size_kb": wal_size_kb,
        "total_records": sum(table_counts.values()),
        "table_counts": table_counts,
        "backup_count": backup_count,
        "latest_backup": latest_backup,
        "server_time": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    }


@app.get("/api/v1/admin/audit")
async def get_admin_audit(limit: int = 30, _: None = Depends(require_admin)):
    """Show recent administrative actions without credentials or request bodies."""
    conn = get_db()
    try:
        rows = conn.execute(
            "SELECT id, actor, action, resource, detail, created_at FROM admin_audit ORDER BY id DESC LIMIT ?",
            (max(1, min(limit, 100)),),
        ).fetchall()
    finally:
        conn.close()
    return {"status": "success", "events": [dict(row) for row in rows]}


@app.post("/api/v1/admin/backup")
async def create_admin_backup(_: None = Depends(require_admin)):
    """Write a consistent SQLite snapshot on the server; never expose the DB file over HTTP."""
    os.makedirs(BACKUP_DIR, mode=0o700, exist_ok=True)
    filename = f"majormatch-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{secrets.token_hex(4)}.db"
    target_path = os.path.join(BACKUP_DIR, filename)
    temp_path = f"{target_path}.tmp"
    source = None
    destination = None
    try:
        source = sqlite3.connect(DB_PATH, timeout=15.0)
        destination = sqlite3.connect(temp_path, timeout=15.0)
        source.backup(destination)
        destination.close()
        destination = None
        os.chmod(temp_path, 0o600)
        os.replace(temp_path, target_path)
    finally:
        if destination is not None:
            destination.close()
        if source is not None:
            source.close()
        if os.path.exists(temp_path):
            os.remove(temp_path)
    record_admin_event("backup", "sqlite", filename)
    return {"status": "success", "filename": filename, "size_kb": round(os.path.getsize(target_path) / 1024, 1)}


@app.get("/api/v1/admin/table/{table_name}")
async def get_admin_table_records(
    table_name: str,
    search: Optional[str] = None,
    limit: int = 50,
    offset: int = 0,
    _: None = Depends(require_admin)
):
    """Truy xuất danh sách bản ghi theo bảng kèm tìm kiếm và phân trang an toàn."""
    if table_name not in ADMIN_ALLOWED_TABLES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Bảng '{table_name}' không hợp lệ hoặc bị hạn chế truy cập. Các bảng hợp lệ: {ADMIN_ALLOWED_TABLES}"
        )

    limit = max(1, min(limit, 200))
    offset = max(0, offset)

    conn = get_db()
    cursor = conn.cursor()

    # Lấy thông tin cấu trúc cột
    cursor.execute(f"PRAGMA table_info({table_name});")
    columns_info = [{"name": r["name"], "type": r["type"], "pk": bool(r["pk"])} for r in cursor.fetchall() if r["name"] != "password_hash"]

    query = f"SELECT * FROM {table_name}"
    count_query = f"SELECT COUNT(*) FROM {table_name}"
    params = []

    # Xử lý tìm kiếm an toàn nếu có từ khóa
    if search and search.strip():
        search_term = f"%{search.strip()}%"
        if table_name == "users":
            filter_clause = " WHERE student_id LIKE ? OR email LIKE ? OR full_name LIKE ?"
            params.extend([search_term, search_term, search_term])
        elif table_name == "user_profiles":
            filter_clause = " WHERE student_id LIKE ? OR full_name LIKE ? OR detected_skills LIKE ?"
            params.extend([search_term, search_term, search_term])
        elif table_name == "roadmaps":
            filter_clause = " WHERE student_id LIKE ? OR target_major_name LIKE ?"
            params.extend([search_term, search_term])
        elif table_name == "assessments":
            filter_clause = " WHERE student_id LIKE ? OR target_career LIKE ?"
            params.extend([search_term, search_term])
        elif table_name == "chat_history":
            filter_clause = " WHERE student_id LIKE ? OR content LIKE ?"
            params.extend([search_term, search_term])
        else:
            filter_clause = ""
        query += filter_clause
        count_query += filter_clause

    cursor.execute(count_query, params)
    total = cursor.fetchone()[0]

    # Phân trang và sắp xếp mặc định theo trường thời gian/ID
    order_clause = " ORDER BY id DESC" if table_name == "chat_history" else " ORDER BY updated_at DESC" if "updated_at" in [c["name"] for c in columns_info] else ""
    query += f"{order_clause} LIMIT ? OFFSET ?"
    params.extend([limit, offset])

    cursor.execute(query, params)
    rows = cursor.fetchall()
    conn.close()

    records = [dict(r) for r in rows]
    if table_name == "users":
        for rec in records:
            rec.pop("password_hash", None)

    return {
        "status": "success",
        "table": table_name,
        "total": total,
        "limit": limit,
        "offset": offset,
        "columns": columns_info,
        "records": records
    }


@app.delete("/api/v1/admin/table/{table_name}/{record_id}")
async def delete_admin_table_record(table_name: str, record_id: str, major_id: Optional[str] = None, _: None = Depends(require_admin)):
    """Xóa an toàn một bản ghi khỏi bảng chỉ định theo khóa chính."""
    if table_name not in ADMIN_DELETABLE_TABLES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Bảng '{table_name}' không hợp lệ."
        )

    with closing(get_db()) as conn, conn:
        pk_field = "id" if table_name == "chat_history" else "student_id"
        if table_name == "roadmaps":
            if not major_id:
                raise HTTPException(422, "Chọn chuyên ngành của lộ trình cần xóa.")
            deleted = conn.execute("DELETE FROM roadmaps WHERE student_id = ? AND target_major_id = ?",
                                   (record_id, major_id)).rowcount
        else:
            deleted = conn.execute(f"DELETE FROM {table_name} WHERE {pk_field} = ?", (record_id,)).rowcount

    if deleted == 0:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Không tìm thấy bản ghi có {pk_field}='{record_id}' trong bảng '{table_name}'."
        )
    record_admin_event("delete", table_name, record_id)

    return {
        "status": "success",
        "message": f"Đã xóa thành công bản ghi '{record_id}' khỏi bảng '{table_name}'.",
        "deleted_count": deleted
    }


# =============================================================================
# CÁC HÀM XÁC THỰC VÀ QUẢN TRỊ NGƯỜI DÙNG (AUTHENTICATION HELPERS)
# =============================================================================

def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    hashed = hashlib.sha256((salt + password).encode("utf-8")).hexdigest()
    return f"{salt}${hashed}"


def verify_password(password: str, stored_hash: str) -> bool:
    if not stored_hash or "$" not in stored_hash:
        return False
    salt, hashed = stored_hash.split("$", 1)
    test_hash = hashlib.sha256((salt + password).encode("utf-8")).hexdigest()
    return secrets.compare_digest(hashed, test_hash)


init_db()
with closing(get_db()) as job_db:
    CloudJobs.initialize(job_db)


# =============================================================================
# ENDPOINTS NHÓM AUTH: ĐĂNG KÝ & ĐĂNG NHẬP THẬT (REAL AUTHENTICATION)
# =============================================================================

@app.post("/api/v1/auth/register", tags=["Auth"])
async def cloud_register_user(request: Request):
    """Đăng ký tài khoản sinh viên mới vào CSDL SQLite trên Cloud."""
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Dữ liệu JSON không hợp lệ.")

    student_id = str(body.get("student_id", "")).strip()
    email = str(body.get("email", "")).strip().lower()
    password = str(body.get("password", "")).strip()
    full_name = str(body.get("full_name", "")).strip()
    university = str(body.get("university", "Trường Đại học CNTT & TT Việt - Hàn (VKU)")).strip()
    major = str(body.get("major", "Khoa học Dữ liệu & Trí tuệ Nhân tạo")).strip()
    cohort = str(body.get("cohort", "K23")).strip()

    clean_student_id = student_id.strip()
    clean_email = email.strip().lower()

    if clean_student_id.lower() in ["admin", "root", "administrator"] or clean_email.startswith("admin@"):
        raise HTTPException(status_code=400, detail="Không được phép đăng ký tài khoản với định danh Quản trị viên (Admin). Vui lòng sử dụng tài khoản admin được cấp sẵn.")

    if not clean_student_id or not clean_email or not password or not full_name:
        raise HTTPException(status_code=400, detail="Vui lòng điền đầy đủ Mã sinh viên, Email, Mật khẩu và Họ tên.")
    if not 6 <= len(password) <= 256:
        raise HTTPException(status_code=400, detail="Mật khẩu phải có độ dài tối thiểu 6 ký tự.")

    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("SELECT student_id, email FROM users WHERE student_id = ? OR email = ?", (clean_student_id, clean_email))
    existing = cursor.fetchone()
    if existing:
        conn.close()
        if existing["student_id"] == clean_student_id:
            raise HTTPException(status_code=409, detail=f"Mã số sinh viên '{clean_student_id}' đã tồn tại trong hệ thống.")
        else:
            raise HTTPException(status_code=409, detail=f"Email '{clean_email}' đã được đăng ký.")

    # Legacy unclaimed data cannot be assigned by self-registering its identifier.
    existing_id = any(conn.execute(f"SELECT 1 FROM {table} WHERE student_id = ? COLLATE NOCASE LIMIT 1",
                                   (clean_student_id,)).fetchone()
                      for table in ("users", "user_profiles", "assessments", "roadmaps", "riasec_surveys", "chat_history"))
    if existing_id:
        conn.close()
        raise HTTPException(409, "Mã sinh viên này đã có dữ liệu. Vui lòng liên hệ quản trị để xác minh tài khoản.")

    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    pwd_hash = hash_password(password)

    try:
        cursor.execute("""
        INSERT INTO users (student_id, email, password_hash, full_name, university, major, cohort, role, created_at, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
        """, (clean_student_id.upper(), clean_email, pwd_hash, full_name, university, major, cohort, "student", now, now))
        conn.commit()
    except sqlite3.IntegrityError as exc:
        raise HTTPException(409, "Mã sinh viên hoặc email đã được đăng ký.") from exc
    finally:
        conn.close()
    clean_student_id = clean_student_id.upper()

    token = issue_student_session(clean_student_id)
    return {
        "status": "success",
        "token": token,
        "user": {
            "student_id": clean_student_id,
            "email": clean_email,
            "full_name": full_name,
            "university": university,
            "major": major,
            "cohort": cohort,
            "role": "student",
            "created_at": now
        }
    }


@app.post("/api/v1/auth/login", tags=["Auth"])
async def cloud_login_user(request: Request):
    """Xác thực đăng nhập sinh viên bằng MSSV hoặc Email."""
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Dữ liệu JSON không hợp lệ.")

    identifier = str(body.get("identifier", "")).strip().lower()
    password = str(body.get("password", "")).strip()

    if not identifier or not password:
        raise HTTPException(status_code=400, detail="Vui lòng nhập Mã sinh viên/Email và mật khẩu.")

    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("""
    SELECT student_id, email, password_hash, full_name, university, major, cohort, role, created_at
    FROM users
    WHERE LOWER(student_id) = ? OR LOWER(email) = ?;
    """, (identifier, identifier))
    row = cursor.fetchone()
    conn.close()

    if not row or not verify_password(password, row["password_hash"]):
        raise HTTPException(status_code=401, detail="Thông tin đăng nhập không chính xác (Mã sinh viên/Email hoặc mật khẩu không đúng).")

    user_role = row["role"] if "role" in row.keys() and row["role"] else ("admin" if row["student_id"] == "admin" else "student")

    token = issue_admin_token(row["password_hash"]) if user_role == "admin" and row["student_id"] == "admin" else issue_student_session(row["student_id"])
    if user_role == "admin" and row["student_id"] == "admin":
        record_admin_event("login", "admin")
    return {
        "status": "success",
        "token": token,
        "user": {
            "student_id": row["student_id"],
            "email": row["email"],
            "full_name": row["full_name"],
            "university": row["university"] or "Trường Đại học CNTT & TT Việt - Hàn (VKU)",
            "major": row["major"] or "Khoa học Dữ liệu & Trí tuệ Nhân tạo",
            "cohort": row["cohort"] or "K23",
            "role": user_role,
            "created_at": row["created_at"]
        }
    }


@app.get("/api/v1/auth/me/{student_id}", tags=["Auth"])
async def cloud_get_user_me(request: Request, student_id: str):
    """Truy xuất thông tin người dùng theo MSSV."""
    if student_id == "admin":
        require_admin(request)
    else:
        verify_student_id(require_student(request), student_id)
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("""
    SELECT student_id, email, full_name, university, major, cohort, role, created_at
    FROM users
    WHERE student_id = ?;
    """, (student_id.strip(),))
    row = cursor.fetchone()
    conn.close()

    if not row:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy người dùng có mã sinh viên '{student_id}'.")

    d = dict(row)
    if "role" not in d or not d["role"]:
        d["role"] = "admin" if d["student_id"] == "admin" else "student"
    return d


@app.post("/api/v1/auth/logout", tags=["Auth"])
async def cloud_logout(request: Request):
    with closing(get_db()) as conn, conn:
        conn.execute("DELETE FROM student_sessions WHERE token_hash = ?", (student_token_hash(request),))
    return {"status": "success"}


# =============================================================================
# ENDPOINT NHÓM 3: TIẾP NHẬN BẢNG ĐIỂM & ĐIỀU PHỐI HYBRID CLOUD
# =============================================================================

@app.post("/api/v1/profile/upload-transcript")
async def upload_transcript_proxy(
    request: Request,
    file: UploadFile = File(...),
    document_type: str = Form("transcript"),
    student_id: Optional[str] = Form(None),
    owner: str = Depends(require_student),
):
    """Forward real evidence to HPC; failed extraction never becomes mock success."""
    verify_student_id(owner, student_id)
    filename = file.filename or ""
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=415, detail="Hệ thống chỉ chấp nhận tệp PDF.")
    file_bytes = await file.read(10 * 1024 * 1024 + 1)
    if len(file_bytes) > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Dung lượng PDF tối đa là 10 MB.")
    if b"%PDF" not in file_bytes[:1024]:
        raise HTTPException(status_code=400, detail="Tệp không có tiêu đề PDF hợp lệ.")
    jobs = getattr(request.app.state, "jobs", None)
    if jobs:
        return await run_in_threadpool(jobs.submit, owner, "Pdf",
                                       {"filename": filename, "document_type": document_type},
                                       request.state.request_id, file_bytes)
    payload = await compute_transcript(filename, file_bytes, document_type)
    if isinstance(payload, JSONResponse):
        return payload
    with closing(get_db()) as conn, conn:
        save_transcript(conn, owner, payload)
    return payload


async def compute_transcript(filename, file_bytes, document_type):
    data = {"document_type": document_type}
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(110.0, connect=5.0)) as client:
            response = await client.post(
                f"{HPC_BASE_URL}/api/v1/profile/upload-transcript",
                files={"file": (filename, file_bytes, "application/pdf")}, data=data, headers=hpc_headers(),
            )
    except httpx.TimeoutException as exc:
        raise HTTPException(status_code=504, detail="Đọc PDF/OCR quá thời gian. Hãy thử lại hoặc giảm số trang; hồ sơ chưa được thay thế.") from exc
    except httpx.RequestError as exc:
        raise HTTPException(status_code=503, detail="Node đọc CV đang ngoại tuyến. Vui lòng thử lại; không sử dụng hồ sơ mẫu.") from exc
    try:
        payload = response.json()
    except ValueError as exc:
        raise HTTPException(status_code=502, detail="Node đọc CV trả kết quả không hợp lệ.") from exc
    if response.status_code != 200:
        return JSONResponse(status_code=response.status_code, content=payload)
    profile = payload.get("profile_data")
    if not isinstance(profile, dict) or profile.get("is_valid_profile") is not True:
        raise HTTPException(status_code=422, detail="Không có kết quả trích xuất CV hợp lệ; hãy kiểm tra tệp và tải lại.")
    return payload


def save_transcript(conn, owner, payload):
    profile = payload["profile_data"]
    conn.execute("""
        INSERT INTO user_profiles (student_id, full_name, cumulative_gpa, total_credits, courses_data, detected_skills, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(student_id) DO UPDATE SET
            cumulative_gpa=excluded.cumulative_gpa, total_credits=excluded.total_credits,
            courses_data=excluded.courses_data, detected_skills=excluded.detected_skills,
            updated_at=excluded.updated_at
    """, (owner, "", profile.get("cumulative_gpa"), profile.get("total_credits", 0),
          json.dumps(profile.get("courses", []), ensure_ascii=False),
          json.dumps(profile.get("detected_skills", []), ensure_ascii=False),
          time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))


@app.post("/api/v1/profile/{student_id}", tags=["Profile"])
async def cloud_save_profile(request: Request, student_id: str = Depends(require_owner)):
    """Lưu trữ hoặc cập nhật hồ sơ bảng điểm/CV vào CSDL SQLite trên AWS EC2."""
    data = await json_object(request)
    verify_student_id(student_id, data.get("student_id"))

    full_name = str(data.get("full_name", f"Sinh viên {student_id}")).strip()
    gpa_value = data.get("cumulative_gpa", data.get("gpa"))
    gpa = float(gpa_value) if gpa_value is not None else None
    credits = int(data.get("total_credits", 0))
    courses = data.get("courses", [])
    skills = data.get("detected_skills", [])
    riasec_scores = data.get("riasec_scores", {})
    career_tags = data.get("career_tags", [])

    conn = get_db()
    now_str = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with conn:
        conn.execute("""
        INSERT INTO user_profiles (student_id, full_name, cumulative_gpa, total_credits, courses_data, detected_skills, riasec_scores, career_tags, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(student_id) DO UPDATE SET
            full_name = excluded.full_name,
            cumulative_gpa = excluded.cumulative_gpa,
            total_credits = excluded.total_credits,
            courses_data = excluded.courses_data,
            detected_skills = excluded.detected_skills,
            riasec_scores = CASE WHEN excluded.riasec_scores != '{}' THEN excluded.riasec_scores ELSE user_profiles.riasec_scores END,
            career_tags = CASE WHEN excluded.career_tags != '[]' THEN excluded.career_tags ELSE user_profiles.career_tags END,
            updated_at = excluded.updated_at;
        """, (
            student_id.strip(),
            full_name,
            gpa,
            credits,
            json.dumps(courses),
            json.dumps(skills),
            json.dumps(riasec_scores),
            json.dumps(career_tags),
            now_str
        ))
    conn.close()
    return {"status": "success", "student_id": student_id, "message": "Đã lưu hồ sơ sinh viên vào CSDL Cloud."}


@app.get("/api/v1/profile/{student_id}", tags=["Profile"])
async def cloud_get_profile(student_id: str = Depends(require_owner)):
    with closing(get_db()) as conn:
        row = conn.execute("SELECT * FROM user_profiles WHERE student_id = ?", (student_id,)).fetchone()
    if not row:
        raise HTTPException(404, "Chưa có hồ sơ học tập.")
    return {"profile": profile_record(row)}


# =============================================================================
# ENDPOINT NHÓM 1: TRUY VẤN & CẬP NHẬT TRỰC TIẾP TỪ CSDL CLOUD (OFFLINE-RESILIENT)
# =============================================================================

@app.get("/api/v1/health")
async def health_check():
    """Kiểm tra sức khỏe hệ thống: SQLite Cloud và Private HPC Node."""
    db_size_kb = 0
    if os.path.exists(DB_PATH):
        db_size_kb = round(os.path.getsize(DB_PATH) / 1024, 1)

    hpc_status = {"device": "Private HPC Compute Node (Legion PC)", "status": "offline"}
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            resp = await client.get(f"{HPC_BASE_URL}/api/v1/health",
                                    headers={"X-Request-ID": request_id_context.get() or request_id()})
            if resp.status_code == 200:
                hpc_data = resp.json()
                hpc_status = hpc_data.get("private_compute_node", {"status": "online"})
                token = os.getenv("MAJORMATCH_HPC_TOKEN", "")
                hpc_status["gateway_link"] = "configured" if len(token) >= 32 else "unconfigured"
    except Exception:
        hpc_status = {
            "device": "Private HPC Compute Node (Legion PC)",
            "status": "offline",
            "message": "Node HPC đang ngoại tuyến. Dữ liệu hồ sơ và lộ trình học tập vẫn được phục vụ 100% từ AWS Cloud."
        }

    return {
        "status": "healthy",
        "cloud_gateway": {
            "node": "AWS EC2 Cloud Node",
            "db_engine": "SQLite WAL Persistent Storage",
            "sqlite_cache_size_kb": db_size_kb,
            "persistence_tier": "Cloud Database"
        },
        "private_compute_node": hpc_status
    }


async def monitor_hpc():
    while True:
        health = (await health_check())["private_compute_node"]
        values = {"HpcOnline": int(health.get("status") != "offline"),
                  "OllamaOnline": int(health.get("ollama_status") == "online")}
        if health.get("vram_total_mb"):
            values.update(GpuUsedMb=health["vram_used_mb"], GpuTotalMb=health["vram_total_mb"])
        metric("Gateway", "ComputeHealth", None, **values)
        await asyncio.sleep(60)


@app.post("/api/v1/assessment/calculate-match")
async def calculate_match_proxy(request: Request, student_id: str = Depends(require_student)):
    """Use the actual ML engine, never invented skills or baseline radar values."""
    req_json = await json_object(request)
    verify_student_id(student_id, req_json.pop("student_id", None))
    jobs = getattr(request.app.state, "jobs", None)
    if jobs:
        return await run_in_threadpool(jobs.submit, student_id, "Assessment", req_json, request.state.request_id)
    data = await compute_assessment(req_json, student_id)
    if not isinstance(data, JSONResponse):
        save_assessment(data, student_id)
    return data


async def compute_assessment(req_json, student_id):
    with closing(get_db()) as conn:
        profile = conn.execute("SELECT * FROM user_profiles WHERE student_id = ?", (student_id,)).fetchone()
    stored = profile_record(profile) if profile else {}
    req_json["courses"] = [
        {"course_code": course["course_code"], "grade_point": course.get("grade_point", course.get("point_grade"))}
        for course in stored.get("courses", []) if isinstance(course, dict) and course.get("course_code")
        and isinstance(course.get("grade_point", course.get("point_grade")), (int, float))
    ]
    req_json["detected_skills"] = stored.get("detected_skills", [])
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(HPC_ANALYSIS_TIMEOUT, connect=5.0)) as client:
            response = await client.post(f"{HPC_BASE_URL}/api/v1/assessment/calculate-match", json=req_json,
                                         headers=hpc_headers())
    except httpx.TimeoutException as exc:
        raise HTTPException(status_code=504, detail="Node tính toán quá thời gian. Vui lòng thử lại.") from exc
    except httpx.RequestError as exc:
        raise HTTPException(status_code=503, detail="Node tính toán đang ngoại tuyến; không tạo kết quả mẫu thay thế.") from exc
    try:
        data = response.json()
    except ValueError as exc:
        raise HTTPException(status_code=502, detail="Node tính toán trả dữ liệu không hợp lệ.") from exc
    if response.status_code != 200:
        return JSONResponse(status_code=response.status_code, content=data)
    return data


@app.get("/api/v1/assessment/{student_id}")
@app.get("/api/v1/student/{student_id}/assessment")
async def get_assessment_endpoint(student_id: str = Depends(require_owner)):
    """Lấy kết quả đánh giá kỹ năng từ CSDL SQLite trên AWS EC2."""
    if student_id == "calculate-match":
        raise HTTPException(status_code=400, detail="Vui lòng gọi POST /api/v1/assessment/calculate-match")

    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("SELECT assessment_data FROM assessments WHERE student_id = ?", (student_id,))
    row = cursor.fetchone()
    conn.close()

    if not row:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Chưa có kết quả đánh giá kỹ năng cho sinh viên {student_id} trên Cloud."
        )

    try:
        return json.loads(row["assessment_data"])
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Lỗi đọc dữ liệu assessment: {str(e)}")


@app.post("/api/v1/assessment/{student_id}")
@app.post("/api/v1/student/{student_id}/assessment")
async def save_assessment_endpoint(request_body: Dict[str, Any], student_id: str = Depends(require_owner)):
    verify_student_id(student_id, request_body.get("student_id"))
    raise HTTPException(405, "Hãy dùng API phân tích để lưu kết quả đánh giá mới.")


def save_assessment(request_body: Dict[str, Any], student_id: str):
    """Persist the result produced by the private compute node."""
    if student_id == "calculate-match":
        raise HTTPException(status_code=400, detail="Vui lòng gọi POST /api/v1/assessment/calculate-match")

    with closing(get_db()) as conn, conn:
        write_assessment(conn, request_body, student_id)
    return {"status": "success", "student_id": student_id, "saved_on": "AWS_EC2_SQLite"}


def write_assessment(conn, request_body, student_id):
    target_career = str(request_body.get("target_career", "devops_cloud"))
    now_str = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    data_str = json.dumps(request_body, ensure_ascii=False)

    conn.execute("""
    INSERT INTO assessments (student_id, target_career, assessment_data, created_at, updated_at)
    VALUES (?, ?, ?, ?, ?)
    ON CONFLICT(student_id) DO UPDATE SET
        target_career = excluded.target_career,
        assessment_data = excluded.assessment_data,
        updated_at = excluded.updated_at;
    """, (student_id, target_career, data_str, now_str, now_str))


@app.get("/api/v1/roadmap/{student_id}")
async def get_roadmap_endpoint(major_id: Optional[str] = None, student_id: str = Depends(require_owner)):
    with closing(get_db()) as conn:
        roadmap = roadmap_for_major(conn, student_id, major_id)
    if roadmap is None:
        raise HTTPException(404, "Chưa có lộ trình đã lưu cho chuyên ngành này.")
    return roadmap


@app.get("/api/v1/roadmaps/{student_id}")
async def list_roadmaps(student_id: str = Depends(require_owner)):
    with closing(get_db()) as conn:
        return {"roadmaps": student_roadmaps(conn, student_id)}


class RoadmapProgress(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target_major_id: str = Field(min_length=1)
    completed_items: dict[str, bool]


@app.post("/api/v1/roadmap/{student_id}/progress")
async def update_roadmap_progress_endpoint(progress: RoadmapProgress, student_id: str = Depends(require_owner)):
    """Persist progress for the selected roadmap without changing the assessment."""
    now_str = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with closing(get_db()) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute("SELECT phases_data, initial_readiness_score FROM roadmaps WHERE student_id = ? AND target_major_id = ?",
                           (student_id, progress.target_major_id)).fetchone()
        if row is None:
            raise HTTPException(404, "Chưa có lộ trình đã lưu cho chuyên ngành này.")
        items = set()
        for phase in json.loads(row["phases_data"]):
            items.update(course["course_code"] for course in phase.get("recommended_courses") or [] if course.get("course_code"))
            items.update(phase.get("certifications") or [])
            projects = phase.get("practical_projects") or ([phase["practical_project"]] if phase.get("practical_project") else [])
            items.update(project["project_title"] for project in projects if project.get("project_title"))
        if set(progress.completed_items) - items:
            raise HTTPException(422, "Có đầu việc không thuộc lộ trình đang cập nhật.")
        base = row["initial_readiness_score"]
        fraction = sum(progress.completed_items.values()) / len(items) if items else 0
        score = round(base + fraction * (100 - base), 1) if base is not None else None
        updated = conn.execute("""
        UPDATE roadmaps
        SET completed_items = ?,
            job_readiness_percentage = ?,
            updated_at = ?
        WHERE student_id = ? AND target_major_id = ?;
        """, (json.dumps(progress.completed_items), score, now_str, student_id, progress.target_major_id))
        if not updated.rowcount:
            raise HTTPException(404, "Chưa có lộ trình đã lưu cho chuyên ngành này.")
    return {
        "status": "success",
        "student_id": student_id,
        "target_major_id": progress.target_major_id,
        "readiness_score": score,
        "saved_tier": "AWS_EC2_SQLite"
    }


# =============================================================================
# ENDPOINT NHÓM 2: CHUYỂN TIẾP TÍNH TOÁN GPU TỚI HPC NODE
# =============================================================================

@app.get("/api/v1/chat/models")
async def chat_models_proxy(_: str = Depends(require_student)) -> JSONResponse:
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            upstream = await client.get(f"{HPC_BASE_URL}/api/v1/chat/models", headers=hpc_headers())
            upstream.raise_for_status()
            return JSONResponse(upstream.json())
    except (httpx.HTTPError, ValueError):
        raise HTTPException(503, "Không lấy được danh sách model từ node HPC.")


@app.post("/api/v1/chat/stream")
async def chat_stream_proxy(request: Request, student_id: str = Depends(require_student)):
    """Chuyển tiếp SSE từ Qwen trên HPC; báo lỗi rõ ràng khi upstream không sẵn sàng."""
    data = await json_object(request)
    verify_student_id(student_id, data.pop("student_id", None))
    major_id = data.pop("target_major_id", None)
    if major_id is not None and not isinstance(major_id, str):
        raise HTTPException(422, "Mã chuyên ngành không hợp lệ.")
    with closing(get_db()) as conn, conn:
        conn.execute("BEGIN")
        profile = conn.execute("SELECT * FROM user_profiles WHERE student_id = ?", (student_id,)).fetchone()
        survey = conn.execute("SELECT scores_json FROM riasec_surveys WHERE student_id = ?", (student_id,)).fetchone()
        roadmap = roadmap_for_major(conn, student_id, major_id)
        account = conn.execute("SELECT cohort FROM users WHERE student_id = ?", (student_id,)).fetchone()
        assessment = conn.execute("SELECT assessment_data FROM assessments WHERE student_id = ?", (student_id,)).fetchone()
    matches = (json.loads(assessment["assessment_data"]).get("top_matches") or []) if assessment else []
    selected_major = next((item for item in matches if item.get("major_id") == major_id), {})
    # Only the Gateway supplies model context. Browser inputs select scope.
    data.pop("context", None)
    data.pop("student_profile_context", None)
    data.pop("mastered_skills", None)
    data["major_focus"] = selected_major.get("major_name") or (roadmap or {}).get("target_major")
    data["missing_skills"] = selected_major.get("profile_unmatched_skills") or (selected_major.get("skill_gap") or {}).get("missing_skills", [])
    profile_data = profile_record(profile) if profile else {}
    data["gateway_profile_context"] = {
        "profile": {field: profile_data[field] for field in (
            "courses", "detected_skills", "total_credits", "career_tags", "riasec_scores"
        ) if field in profile_data},
        "riasec_survey": {"scores": json.loads(survey["scores_json"])} if survey else {},
        "roadmap": roadmap or {},
    }
    if roadmap:
        data["gateway_profile_context"]["roadmap"].pop("student_id", None)
    cohort = student_cohort(student_id, account["cohort"] if account else None)
    data["curriculum_cohort_year"] = cohort
    headers = hpc_headers()

    async def stream_generator():
        try:
            # Keep the gateway read timeout above the HPC model timeout so an
            # upstream SSE error can be forwarded instead of masked by timeout.
            timeout_cfg = httpx.Timeout(210.0, connect=3.0)
            async with httpx.AsyncClient(timeout=timeout_cfg) as client:
                async with client.stream(
                    "POST",
                    f"{HPC_BASE_URL}/api/v1/chat/stream",
                    json=data,
                    headers=headers,
                ) as resp:
                    if resp.status_code == 200:
                        async for chunk in resp.aiter_bytes():
                            yield chunk
                        return
                    await resp.aread()
                    try:
                        detail = json.loads(resp.content.decode("utf-8")).get("detail")
                    except (ValueError, AttributeError, UnicodeDecodeError):
                        detail = None
                    message = str(detail or f"AI backend trả HTTP {resp.status_code}.")
                    error = json.dumps({"error": message}, ensure_ascii=False)
                    yield f"event: message\ndata: {error}\n\n".encode("utf-8")
        except httpx.TimeoutException:
            error = json.dumps({"error": "AI backend quá thời gian phản hồi; không tạo câu trả lời thay thế."}, ensure_ascii=False)
            yield f"event: message\ndata: {error}\n\n".encode("utf-8")
        except httpx.RequestError:
            error = json.dumps({"error": "Không kết nối được AI backend/Qwen; kiểm tra node HPC rồi thử lại. Không tạo câu trả lời mẫu."}, ensure_ascii=False)
            yield f"event: message\ndata: {error}\n\n".encode("utf-8")

    return StreamingResponse(
        stream_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )


@app.get("/api/v1/chat/history/{student_id}")
async def get_chat_history_cloud(session_id: Optional[str] = None, student_id: str = Depends(require_owner)):
    """Lấy lịch sử hội thoại đã lưu từ CSDL SQLite trên AWS EC2 theo session_id."""
    conn = get_db()
    cursor = conn.cursor()
    try:
        if session_id:
            cursor.execute("""
            SELECT role, content, session_id, created_at
            FROM chat_history
            WHERE student_id = ? AND session_id = ?
            ORDER BY id ASC
            LIMIT 50;
            """, (student_id, session_id))
        else:
            cursor.execute("""
            SELECT role, content, session_id, created_at
            FROM chat_history
            WHERE student_id = ?
            ORDER BY id ASC
            LIMIT 50;
            """, (student_id,))
        rows = cursor.fetchall()
        msgs = [
            {"role": r["role"], "content": r["content"], "session_id": r["session_id"] if "session_id" in r.keys() else "default", "created_at": r["created_at"]}
            for r in rows
        ]
    except Exception:
        cursor.execute("SELECT role, content, created_at FROM chat_history WHERE student_id = ? ORDER BY id ASC LIMIT 50;", (student_id,))
        rows = cursor.fetchall()
        msgs = [{"role": r["role"], "content": r["content"], "session_id": "default", "created_at": r["created_at"]} for r in rows]
    conn.close()

    return {
        "student_id": student_id,
        "session_id": session_id or "all",
        "messages": msgs
    }


@app.post("/api/v1/chat/history/{student_id}")
async def save_chat_message_cloud(request: Request, student_id: str = Depends(require_owner)):
    """Lưu tin nhắn hội thoại vào CSDL SQLite trên AWS EC2 kèm session_id."""
    try:
        data = await request.json()
    except Exception:
        data = {}
    verify_student_id(student_id, data.get("student_id"))
    role = str(data.get("role", "user"))
    content = str(data.get("content", ""))
    session_id = str(data.get("session_id", "default"))
    now_str = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    if content:
        conn = get_db()
        with conn:
            try:
                conn.execute("""
                INSERT INTO chat_history (student_id, role, content, session_id, created_at)
                VALUES (?, ?, ?, ?, ?);
                """, (student_id, role, content, session_id, now_str))
            except Exception:
                conn.execute("""
                INSERT INTO chat_history (student_id, role, content, created_at)
                VALUES (?, ?, ?, ?);
                """, (student_id, role, content, now_str))
        conn.close()

    return {"status": "success", "student_id": student_id, "session_id": session_id}


@app.get("/api/v1/chat/sessions/{student_id}")
async def get_chat_sessions_cloud(student_id: str = Depends(require_owner)):
    """Lấy danh sách các phiên tư vấn AI của sinh viên trên AWS EC2."""
    conn = get_db()
    cursor = conn.cursor()
    sessions = []
    try:
        cursor.execute("""
        SELECT session_id, COUNT(*) as msg_count, MAX(created_at) as last_activity
        FROM chat_history
        WHERE student_id = ?
        GROUP BY session_id
        ORDER BY last_activity DESC;
        """, (student_id,))
        for row in cursor.fetchall():
            sid = row["session_id"] or "default"
            c2 = conn.cursor()
            c2.execute("SELECT content FROM chat_history WHERE student_id = ? AND session_id = ? ORDER BY id DESC LIMIT 1;", (student_id, sid))
            last_msg_row = c2.fetchone()
            last_msg = last_msg_row["content"] if last_msg_row else ""
            if len(last_msg) > 80:
                last_msg = last_msg[:80] + "..."
            sessions.append({
                "session_id": sid,
                "message_count": row["msg_count"],
                "last_message": last_msg,
                "updated_at": row["last_activity"]
            })
    except Exception:
        cursor.execute("SELECT COUNT(*), MAX(created_at) FROM chat_history WHERE student_id = ?;", (student_id,))
        r = cursor.fetchone()
        if r and r[0] > 0:
            sessions.append({
                "session_id": "default",
                "message_count": r[0],
                "last_message": "Phiên trò chuyện mặc định",
                "updated_at": r[1]
            })
    conn.close()
    return {"student_id": student_id, "sessions": sessions}


@app.post("/api/v1/roadmap/generate")
async def generate_roadmap_proxy(request: Request, student_id: str = Depends(require_student)):
    """Chuyển tiếp yêu cầu tới HPC và chỉ lưu lộ trình do backend trả về."""
    req_json = await json_object(request)
    verify_student_id(student_id, req_json.pop("student_id", None))
    major_id = req_json.get("target_major_id")
    if not isinstance(major_id, str) or not major_id.strip():
        raise HTTPException(422, "Thiếu chuyên ngành mục tiêu.")
    jobs = getattr(request.app.state, "jobs", None)
    if jobs:
        return await run_in_threadpool(jobs.submit, student_id, "Roadmap", req_json, request.state.request_id)
    data = await compute_roadmap(req_json, student_id)
    with closing(get_db()) as conn, conn:
        return save_roadmap(conn, student_id, data)


async def compute_roadmap(req_json, student_id):
    major_id = req_json["target_major_id"]
    with closing(get_db()) as conn:
        account = conn.execute("SELECT cohort FROM users WHERE student_id = ?", (student_id,)).fetchone()
        profile = conn.execute("SELECT * FROM user_profiles WHERE student_id = ?", (student_id,)).fetchone()
        assessment = conn.execute("SELECT assessment_data FROM assessments WHERE student_id = ?", (student_id,)).fetchone()
    cohort = student_cohort(student_id, account["cohort"] if account else None)
    requested_cohort = req_json.get("curriculum_cohort_year")
    if not cohort or (requested_cohort is not None and requested_cohort != cohort):
        raise HTTPException(422, "Khóa tuyển sinh không khớp với hồ sơ.")
    req_json["curriculum_cohort_year"] = cohort
    evidence = profile_record(profile) if profile else {}
    req_json["completed_course_codes"] = [course["course_code"] for course in evidence.get("courses", [])
        if isinstance(course, dict) and course.get("course_code")
        and isinstance(course.get("grade_point", course.get("point_grade")), (int, float))
        and course.get("grade_point", course.get("point_grade")) > 0]
    req_json["cumulative_gpa"] = evidence.get("cumulative_gpa")
    stored_assessment = json.loads(assessment["assessment_data"]) if assessment else {}
    match = next((item for item in stored_assessment.get("top_matches", []) if item.get("major_id") == major_id), {})
    req_json["missing_skills"] = match.get("profile_unmatched_skills") or (match.get("skill_gap") or {}).get("missing_skills", [])
    req_json["initial_readiness_score"] = match.get("match_percentage")
    req_json["target_major"] = match.get("major_name")
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(HPC_ROADMAP_TIMEOUT, connect=5.0)) as client:
            resp = await client.post(
                f"{HPC_BASE_URL}/api/v1/roadmap/generate",
                json=req_json,
                headers=hpc_headers(),
            )
            if resp.status_code != 200:
                try:
                    detail = resp.json().get("detail")
                except (ValueError, AttributeError):
                    detail = None
                raise HTTPException(
                    status_code=resp.status_code,
                    detail=str(detail or "AI backend không tạo được lộ trình; không trả dữ liệu thay thế.")
                )

            data = resp.json()
            target_major_id = data.get("target_major_id")
            target_major_name = data.get("target_major")
            readiness_value = data.get("job_readiness_percentage")
            phases = data.get("phases", data.get("semesters"))
            sources = data.get("curriculum_sources")
            if (target_major_id != major_id or data.get("curriculum_cohort_year") != cohort
                    or not isinstance(target_major_name, str) or not target_major_name.strip()
                    or not isinstance(phases, list) or len(phases) != 3
                    or not isinstance(sources, list) or not sources
                    or not all(isinstance(source, str) and source.startswith("https://") for source in sources)):
                raise HTTPException(502, "Lộ trình thiếu dữ liệu chương trình, khóa hoặc nguồn hợp lệ.")
            if readiness_value is not None and (not isinstance(readiness_value, (int, float)) or not 0 <= readiness_value <= 100):
                raise HTTPException(502, "Điểm lộ trình không hợp lệ.")
            return data
    except HTTPException:
        raise
    except httpx.TimeoutException as exc:
        raise HTTPException(status_code=504, detail="AI backend quá thời gian phản hồi; không tạo lộ trình mẫu.") from exc
    except httpx.RequestError as exc:
        raise HTTPException(status_code=503, detail="Không kết nối được AI backend/Qwen; không tạo lộ trình mẫu.") from exc
    except (ValueError, TypeError, AttributeError) as exc:
        raise HTTPException(status_code=502, detail="AI backend trả dữ liệu lộ trình không hợp lệ.") from exc



def save_roadmap(conn, student_id, data):
    target_major_id = data["target_major_id"]
    target_major_name = data["target_major"]
    readiness_value = data.get("job_readiness_percentage")
    phases = data.get("phases", data.get("semesters"))
    sources = data["curriculum_sources"]
    cohort = data["curriculum_cohort_year"]
    now_str = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    conn.execute("""
    INSERT INTO roadmaps (student_id, target_major_id, target_major_name, job_readiness_percentage, initial_readiness_score,
        curriculum_cohort_year, curriculum_sources, phases_data, completed_items, created_at, updated_at)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, '{}', ?, ?)
    ON CONFLICT(student_id, target_major_id) DO UPDATE SET
        target_major_name = excluded.target_major_name,
        job_readiness_percentage = excluded.job_readiness_percentage,
        initial_readiness_score = excluded.initial_readiness_score,
        curriculum_cohort_year = excluded.curriculum_cohort_year,
        curriculum_sources = excluded.curriculum_sources,
        phases_data = excluded.phases_data,
        completed_items = excluded.completed_items,
        updated_at = excluded.updated_at;
    """, (student_id, target_major_id, target_major_name, readiness_value, readiness_value, cohort,
          json.dumps(sources), json.dumps(phases, ensure_ascii=False), now_str, now_str))
    row = conn.execute("SELECT * FROM roadmaps WHERE student_id = ? AND target_major_id = ?",
                       (student_id, target_major_id)).fetchone()
    return roadmap_record(row)


async def run_cloud_job(kind, owner, payload, attachment, identity):
    context = request_id_context.set(identity)
    try:
        if kind == "Pdf":
            call = compute_transcript(payload["filename"], attachment, payload["document_type"])
        elif kind == "Assessment":
            call = compute_assessment(payload, owner)
        else:
            call = compute_roadmap(payload, owner)
        result = await asyncio.wait_for(call, timeout=330)
        if isinstance(result, JSONResponse):
            body = json.loads(result.body)
            raise HTTPException(result.status_code, body.get("detail", "Node tính toán từ chối tác vụ."))
        return result
    except asyncio.TimeoutError as exc:
        raise HTTPException(504, "Node tính toán quá thời gian.") from exc
    finally:
        request_id_context.reset(context)


def store_cloud_job(conn, kind, owner, result):
    if kind == "Pdf":
        save_transcript(conn, owner, result)
    elif kind == "Assessment":
        write_assessment(conn, result, owner)
    else:
        return save_roadmap(conn, owner, result)


@app.get("/api/v1/jobs/{job_id}")
async def get_cloud_job(job_id: str, request: Request, owner: str = Depends(require_student)):
    jobs = getattr(request.app.state, "jobs", None)
    if not jobs:
        raise HTTPException(404, "Không tìm thấy tác vụ.")
    return await run_in_threadpool(jobs.status, job_id, owner)




# =============================================================================
# BỘ BÓC TÁCH BẢNG ĐIỂM & CV PDF CỤC BỘ TRÊN AWS EC2 (FAST NATIVE PARSER)
# =============================================================================

TECH_SKILL_KEYWORDS = [
    "Python", "Java", "C++", "C#", "JavaScript", "TypeScript", "Go", "Rust",
    "Data Structures", "Algorithms", "Database", "SQL", "PostgreSQL", "MySQL",
    "MongoDB", "Machine Learning", "Deep Learning", "Artificial Intelligence",
    "Computer Vision", "NLP", "Data Mining", "Data Science", "Big Data",
    "Docker", "Kubernetes", "Linux", "Git", "DevOps", "CI/CD", "AWS", "Azure",
    "Computer Network", "Operating System", "Software Engineering", "OOP",
    "Web Development", "React", "Next.js", "FastAPI", "Node.js", "Django",
    "Cybersecurity", "Network Security", "Cryptography", "Distributed Systems"
]

COURSE_NAME_TO_SKILLS = {
    "cấu trúc dữ liệu": ["Data Structures", "Algorithms", "Problem Solving"],
    "thuật toán": ["Algorithms", "Problem Solving"],
    "giải thuật": ["Algorithms", "Problem Solving"],
    "cơ sở dữ liệu": ["Database", "SQL", "Data Modeling"],
    "hệ quản trị cơ sở dữ liệu": ["Database", "SQL", "Query Optimization"],
    "lập trình hướng đối tượng": ["OOP", "Design Patterns", "Java", "C++"],
    "mạng máy tính": ["Computer Network", "TCP/IP", "Network Protocols"],
    "hệ điều hành": ["Operating System", "Linux", "Process Management"],
    "trí tuệ nhân tạo": ["Artificial Intelligence", "Machine Learning", "Search Algorithms"],
    "học máy": ["Machine Learning", "Scikit-learn", "Statistical Modeling"],
    "học sâu": ["Deep Learning", "PyTorch", "Neural Networks"],
    "phát triển ứng dụng web": ["Web Development", "JavaScript", "Frontend", "Backend"],
    "kỹ thuật phần mềm": ["Software Engineering", "Git", "Software Architecture"],
    "an toàn thông tin": ["Cybersecurity", "Cryptography", "Network Security"],
    "điện toán đám mây": ["Cloud Computing", "AWS", "Docker", "DevOps"]
}

GRADE_LETTER_TO_POINT = {
    "A+": 4.0, "A": 4.0, "B+": 3.5, "B": 3.0,
    "C+": 2.5, "C": 2.0, "D+": 1.5, "D": 1.0, "F": 0.0
}


# =============================================================================
# ENDPOINTS RIASEC SURVEY & CÁ NHÂN HÓA TRÊN CLOUD GATEWAY (AWS EC2)
# =============================================================================

@app.post("/api/v1/survey/riasec")
async def save_survey_cloud(request: Request, student_id: str = Depends(require_student)):
    """Lưu kết quả và từng câu trả lời trắc nghiệm RIASEC vào CSDL SQLite trên AWS EC2."""
    try:
        data = await request.json()
    except Exception:
        data = {}
    verify_student_id(student_id, data.get("student_id"))
    answers = data.get("answers", {})
    scores = data.get("scores", {})
    dominant_code = str(data.get("dominant_code", "I"))
    now_str = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    conn = get_db()
    with conn:
        conn.execute("""
        INSERT INTO riasec_surveys (student_id, answers_json, scores_json, dominant_code, updated_at)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(student_id) DO UPDATE SET
            answers_json = excluded.answers_json,
            scores_json = excluded.scores_json,
            dominant_code = excluded.dominant_code,
            updated_at = excluded.updated_at;
        """, (student_id, json.dumps(answers, ensure_ascii=False), json.dumps(scores), dominant_code, now_str))

        try:
            conn.execute("""
            UPDATE user_profiles
            SET riasec_scores = ?, updated_at = ?
            WHERE student_id = ?;
            """, (json.dumps(scores), now_str, student_id))
        except Exception:
            pass
    conn.close()

    return {
        "student_id": student_id,
        "answers": answers,
        "scores": scores,
        "dominant_code": dominant_code,
        "updated_at": now_str
    }


@app.get("/api/v1/survey/riasec/{student_id}")
async def get_survey_cloud(student_id: str = Depends(require_owner)):
    """Truy xuất câu trả lời và kết quả RIASEC từ CSDL SQLite trên AWS EC2."""
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("""
    SELECT student_id, answers_json, scores_json, dominant_code, updated_at
    FROM riasec_surveys
    WHERE student_id = ?;
    """, (student_id,))
    row = cursor.fetchone()
    conn.close()

    if not row:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Chưa có bài khảo sát RIASEC nào được lưu cho sinh viên {student_id} trên Cloud."
        )

    try:
        answers = json.loads(row["answers_json"])
    except Exception:
        answers = {}

    try:
        scores = json.loads(row["scores_json"])
    except Exception:
        scores = {}

    return {
        "student_id": row["student_id"],
        "answers": answers,
        "scores": scores,
        "dominant_code": row["dominant_code"],
        "updated_at": row["updated_at"]
    }


@app.get("/api/v1/user/{student_id}/full-state")
async def get_user_full_state_cloud(student_id: str = Depends(require_owner)):
    """Tổng hợp toàn bộ trạng thái cá nhân hóa (Profile, RIASEC, Assessment, Roadmap, Chat) từ AWS EC2."""
    conn = get_db()
    cursor = conn.cursor()

    # 1. Profile
    cursor.execute("SELECT * FROM user_profiles WHERE student_id = ?", (student_id,))
    p_row = cursor.fetchone()
    profile = None
    if p_row:
        try:
            courses = json.loads(p_row["courses_data"]) if p_row["courses_data"] else []
        except Exception:
            courses = []
        try:
            skills = json.loads(p_row["detected_skills"]) if p_row["detected_skills"] else []
        except Exception:
            skills = []
        try:
            r_scores = json.loads(p_row["riasec_scores"]) if p_row["riasec_scores"] else {}
        except Exception:
            r_scores = {}
        try:
            tags = json.loads(p_row["career_tags"]) if p_row["career_tags"] else []
        except Exception:
            tags = []
        profile = {
            "student_id": p_row["student_id"],
            "full_name": p_row["full_name"],
            "cumulative_gpa": p_row["cumulative_gpa"],
            "gpa": p_row["cumulative_gpa"],
            "total_credits": p_row["total_credits"],
            "completed_credits": p_row["total_credits"],
            "courses": courses,
            "detected_skills": skills,
            "riasec_scores": r_scores,
            "career_tags": tags,
            "updated_at": p_row["updated_at"]
        }

    # 2. RIASEC Survey
    cursor.execute("SELECT * FROM riasec_surveys WHERE student_id = ?", (student_id,))
    s_row = cursor.fetchone()
    survey = None
    if s_row:
        try:
            survey = {
                "student_id": s_row["student_id"],
                "answers": json.loads(s_row["answers_json"]),
                "survey_data": json.loads(s_row["answers_json"]),
                "scores": json.loads(s_row["scores_json"]),
                "riasec_scores": json.loads(s_row["scores_json"]),
                "dominant_code": s_row["dominant_code"],
                "updated_at": s_row["updated_at"]
            }
        except Exception:
            pass

    # 3. Assessment
    cursor.execute("SELECT * FROM assessments WHERE student_id = ?", (student_id,))
    a_row = cursor.fetchone()
    assessment = None
    if a_row:
        try:
            assessment = {
                "student_id": a_row["student_id"],
                "target_career": a_row["target_career"],
                "assessment": json.loads(a_row["assessment_data"]),
                "updated_at": a_row["updated_at"]
            }
        except Exception:
            pass

    # 4. Roadmap
    roadmaps = student_roadmaps(conn, student_id)

    # 5. Chat count
    cursor.execute("SELECT COUNT(*) FROM chat_history WHERE student_id = ?", (student_id,))
    chat_count = cursor.fetchone()[0]
    conn.close()

    now_str = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    return {
        "student_id": student_id,
        "profile": profile,
        "riasec_survey": survey,
        "assessment": assessment,
        "roadmap": roadmaps[0] if roadmaps else None,
        "roadmaps": roadmaps,
        "chat_message_count": chat_count,
        "updated_at": now_str
    }


class UpdateProfileRequest(BaseModel):
    full_name: Optional[str] = None
    cumulative_gpa: Optional[float] = None
    gpa: Optional[float] = None
    total_credits: Optional[int] = None
    completed_credits: Optional[int] = None


@app.post("/api/v1/user/{student_id}/profile")
async def update_user_profile_cloud(req: UpdateProfileRequest, student_id: str = Depends(require_owner)):
    """Cập nhật điểm GPA, số tín chỉ và thông tin hồ sơ sinh viên vào SQLite."""
    conn = get_db()
    cursor = conn.cursor()
    now_str = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    # Kiểm tra xem sinh viên đã có bản ghi chưa
    cursor.execute("SELECT * FROM user_profiles WHERE student_id = ?", (student_id,))
    row = cursor.fetchone()

    target_gpa = req.cumulative_gpa if req.cumulative_gpa is not None else req.gpa
    target_credits = req.total_credits if req.total_credits is not None else req.completed_credits

    if not row:
        # Tạo mới nếu chưa tồn tại
        cursor.execute("""
        INSERT INTO user_profiles (student_id, full_name, cumulative_gpa, total_credits, courses_data, detected_skills, riasec_scores, career_tags, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            student_id,
            req.full_name or "Sinh viên",
            target_gpa if target_gpa is not None else None,
            target_credits if target_credits is not None else 0,
            json.dumps([]),
            json.dumps([]),
            json.dumps({}),
            json.dumps([]),
            now_str
        ))
    else:
        # Cập nhật các trường được truyền lên
        updates = []
        params = []
        if req.full_name is not None and req.full_name.strip():
            updates.append("full_name = ?")
            params.append(req.full_name.strip())
        if target_gpa is not None:
            updates.append("cumulative_gpa = ?")
            params.append(round(float(target_gpa), 2))
        if target_credits is not None:
            updates.append("total_credits = ?")
            params.append(int(target_credits))

        updates.append("updated_at = ?")
        params.append(now_str)
        params.append(student_id)

        query = f"UPDATE user_profiles SET {', '.join(updates)} WHERE student_id = ?"
        cursor.execute(query, params)

    conn.commit()
    conn.close()

    return {
        "status": "success",
        "student_id": student_id,
        "message": "Cập nhật hồ sơ sinh viên thành công.",
        "updated_at": now_str
    }


def get_all_students_cloud():
    """Lấy danh sách tất cả sinh viên tổng hợp trên AWS EC2."""
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("""
    SELECT DISTINCT student_id FROM (
        SELECT student_id FROM users WHERE role != 'admin' OR role IS NULL
        UNION
        SELECT student_id FROM user_profiles
        UNION
        SELECT student_id FROM assessments
        UNION
        SELECT student_id FROM roadmaps
        UNION
        SELECT student_id FROM riasec_surveys
    )
    ORDER BY student_id ASC;
    """)
    student_ids = [r[0] for r in cursor.fetchall()]
    conn.close()

    result = []
    for sid in student_ids:
        # Nhúng trực tiếp state
        conn = get_db()
        c = conn.cursor()
        c.execute("SELECT * FROM user_profiles WHERE student_id = ?", (sid,))
        p = c.fetchone()
        c.execute("SELECT * FROM assessments WHERE student_id = ?", (sid,))
        a = c.fetchone()
        c.execute("SELECT * FROM roadmaps WHERE student_id = ? ORDER BY updated_at DESC, target_major_id LIMIT 1", (sid,))
        r = c.fetchone()
        c.execute("SELECT * FROM riasec_surveys WHERE student_id = ?", (sid,))
        s = c.fetchone()
        c.execute("SELECT full_name, updated_at FROM users WHERE student_id = ?", (sid,))
        u = c.fetchone()
        c.execute("SELECT COUNT(*) FROM chat_history WHERE student_id = ?", (sid,))
        ch = c.fetchone()[0]
        conn.close()

        top_match = "Chưa đánh giá"
        match_score = None
        if a and a["assessment_data"]:
            try:
                ad = json.loads(a["assessment_data"])
                matches = ad.get("top_matches", [])
                if matches:
                    top_match = matches[0].get("major_name", "Chưa xác định")
                    match_score = matches[0].get("match_percentage", 0.0)
            except Exception:
                pass

        dominant = "N/A"
        if s and s["dominant_code"]:
            dominant = s["dominant_code"]

        result.append({
            "student_id": sid,
            "full_name": p["full_name"] if p and p["full_name"] else u["full_name"] if u and u["full_name"] else f"Sinh viên {sid}",
            "has_account": bool(u),
            "has_profile": bool(p),
            "has_assessment": bool(a),
            "cumulative_gpa": p["cumulative_gpa"] if p else None,
            "total_credits": p["total_credits"] if p else None,
            "top_recommended_major": top_match,
            "match_score": match_score,
            "readiness_score": r["job_readiness_percentage"] if r else None,
            "dominant_riasec": dominant,
            "has_survey": bool(s),
            "has_roadmap": bool(r),
            "chat_count": ch,
            "updated_at": (p["updated_at"] if p else r["updated_at"] if r else a["updated_at"] if a else u["updated_at"] if u else "")
        })

    return result


@app.get("/api/v1/admin/students")
async def get_admin_students_cloud(_: None = Depends(require_admin)):
    """Lấy danh sách tổng hợp toàn bộ sinh viên kèm kết quả đánh giá trên AWS EC2."""
    students = get_all_students_cloud()
    return {"status": "success", "total": len(students), "students": students}


@app.get("/api/v1/admin/export")
async def export_admin_data_cloud(format: str = "json", table: Optional[str] = None, _: None = Depends(require_admin)):
    """Xuất dữ liệu toàn hệ thống trên AWS EC2 dưới dạng JSON hoặc CSV."""
    import io
    import csv

    if table and table not in ADMIN_ALLOWED_TABLES:
        raise HTTPException(status_code=400, detail=f"Bảng '{table}' không hợp lệ. Cho phép: {ADMIN_ALLOWED_TABLES}")
    if format.lower() not in {"csv", "json"}:
        raise HTTPException(status_code=400, detail="Định dạng xuất chỉ hỗ trợ csv hoặc json.")
    record_admin_event("export", table or "students", format.lower())

    if format.lower() == "csv":
        output = io.StringIO()
        if table:
            conn = get_db()
            cursor = conn.cursor()
            cursor.execute(f"SELECT * FROM {table}")
            rows = cursor.fetchall()
            conn.close()
            if rows:
                fieldnames = [key for key in rows[0].keys() if key != "password_hash"]
                writer = csv.DictWriter(output, fieldnames=fieldnames)
                writer.writeheader()
                for r in rows:
                    writer.writerow({key: r[key] for key in fieldnames})
            filename = f"majormatch_ec2_{table}_export.csv"
        else:
            students = get_all_students_cloud()
            if students:
                fieldnames = students[0].keys()
                writer = csv.DictWriter(output, fieldnames=fieldnames)
                writer.writeheader()
                for s in students:
                    writer.writerow(s)
            filename = "majormatch_ec2_all_students_export.csv"

        output.seek(0)
        return StreamingResponse(
            iter([output.getvalue()]),
            media_type="text/csv",
            headers={
                "Content-Disposition": f"attachment; filename={filename}",
                "Content-Type": "text/csv; charset=utf-8"
            }
        )
    else:
        if table:
            conn = get_db()
            cursor = conn.cursor()
            cursor.execute(f"SELECT * FROM {table}")
            rows = [{key: value for key, value in dict(r).items() if key != "password_hash"} for r in cursor.fetchall()]
            conn.close()
            return {"status": "success", "table": table, "total": len(rows), "records": rows}
        else:
            students = get_all_students_cloud()
            return {"status": "success", "total_students": len(students), "students": students}


