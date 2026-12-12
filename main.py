"""
Ứng dụng Máy chủ FastAPI - Private AI Compute Engine của MajorMatch.
Hiện thực hóa toàn bộ các Endpoints theo chuẩn OpenAPI 3.1 và API_SPEC.md.
"""

import os
import asyncio
import hmac
from dotenv import load_dotenv

load_dotenv()
import time
import subprocess
import httpx
from cloud_metrics import metric, request_id
from typing import List, Dict, Any, Optional

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.concurrency import run_in_threadpool
from pydantic import BaseModel

from schemas import (
    TranscriptParsingResponse,
    CalculateMatchRequest,
    CalculateMatchResponse,
    RoadmapGenerationRequest,
    RoadmapGenerationResponse,
    UpdateProgressRequest,
    ChatStreamRequest,
    ChatModelStatus,
    HealthCheckResponse,
    ProblemDetails,
    GatewayNodeStatus,
    PrivateComputeNodeStatus,
    RiasecSurveySaveRequest,
    RiasecSurveyResponse,
    ChatSessionItem,
    UserFullStateResponse,
    UserRegisterRequest,
    UserLoginRequest,
    AuthResponse,
    UserPublicInfo
)
import secrets
from chat_models import model_catalog
from parser import DocumentExtractionError, parse_transcript_document
from rag_service import OllamaAIService, chroma_service, OLLAMA_BASE_URL
from recommendation_service import generate_ai_assessment
from database import (
    get_roadmap,
    update_roadmap_progress,
    save_assessment,
    get_assessment,
    save_chat_message,
    get_chat_history,
    get_chat_sessions,
    save_riasec_survey,
    get_riasec_survey,
    get_user_full_state,
    get_all_students_admin,
    create_user,
    authenticate_user,
    get_user_by_id,
    save_user_profile,
    get_user_profile,
    get_db_connection,
    DB_PATH
)

# Khởi tạo ứng dụng FastAPI
app = FastAPI(
    title="MajorMatch Private AI Compute Engine",
    description="Backend tính toán cục bộ tăng tốc GPU phân tích kỹ năng và sinh lộ trình học tập.",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Cấu hình Middleware CORS
CORS_ORIGINS = os.getenv("CORS_ORIGINS", "*").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if "*" in CORS_ORIGINS else CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# The compute node does not publish its legacy learner-data routes. The
# Gateway authenticates students and uses a distinct credential for compute.
COMPUTE_ROUTES = {
    ("POST", "/api/v1/profile/upload-transcript"),
    ("POST", "/api/v1/assessment/calculate-match"),
    ("POST", "/api/v1/roadmap/generate"),
    ("POST", "/api/v1/chat/stream"),
    ("GET", "/api/v1/chat/models"),
}


@app.middleware("http")
async def observe_compute(request: Request, call_next):
    identity = request_id(request.headers.get("x-request-id"))
    started = time.monotonic()
    response = await call_next(request)
    response.headers["X-Request-ID"] = identity
    operation = getattr(request.scope.get("route"), "name", "Unmatched")
    metric("HPC", operation, identity, RequestDurationMs=(time.monotonic() - started) * 1000,
           Requests=1, ServerErrors=int(response.status_code >= 500))
    return response


@app.middleware("http")
async def require_gateway(request: Request, call_next):
    path = request.url.path
    if path.startswith("/api/") and path != "/api/v1/health":
        if not any(allowed_path == path for _, allowed_path in COMPUTE_ROUTES):
            return JSONResponse({"detail": "API chỉ được phục vụ qua Gateway."}, status_code=404)
        if (request.method, path) not in COMPUTE_ROUTES:
            return JSONResponse({"detail": "Phương thức không được hỗ trợ."}, status_code=405)
        token = os.getenv("MAJORMATCH_HPC_TOKEN", "")
        provided = request.headers.get("authorization", "")
        if len(token) < 32 or not hmac.compare_digest(provided.encode(), f"Bearer {token}".encode()):
            return JSONResponse({"detail": "Yêu cầu phải đến từ Gateway."}, status_code=401)
    return await call_next(request)


# =============================================================================
# EXCEPTION HANDLER CHUẨN HÓA RFC 7807 (PROBLEM DETAILS)
# =============================================================================
@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    problem = ProblemDetails(
        type=f"https://majormatch.vn/errors/{exc.status_code}",
        title=exc.detail.get("message", "Lỗi xử lý tài liệu") if isinstance(exc.detail, dict) else str(exc.detail),
        status=exc.status_code,
        detail=exc.detail.get("message", "Lỗi xử lý tài liệu") if isinstance(exc.detail, dict) else str(exc.detail),
        instance=str(request.url.path),
        timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    )
    return JSONResponse(
        status_code=exc.status_code,
        content=problem.model_dump(),
        media_type="application/problem+json"
    )


# =============================================================================
# ENDPOINT AUTH: ĐĂNG KÝ, ĐĂNG NHẬP VÀ XÁC THỰC NGƯỜI DÙNG THẬT (REAL AUTH)
# =============================================================================

@app.post(
    "/api/v1/auth/register",
    response_model=AuthResponse,
    summary="Đăng ký tài khoản sinh viên mới vào CSDL SQLite",
    tags=["Auth"]
)
async def register_user(request_body: UserRegisterRequest):
    try:
        user_info = create_user(
            student_id=request_body.student_id,
            email=request_body.email,
            password=request_body.password,
            full_name=request_body.full_name,
            university=request_body.university,
            major=request_body.major,
            cohort=request_body.cohort
        )
        token = f"mm_token_{int(time.time())}_{secrets.token_hex(16)}"
        return AuthResponse(
            status="success",
            token=token,
            user=UserPublicInfo(**user_info)
        )
    except ValueError as ve:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(ve)
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Lỗi đăng ký tài khoản: {str(e)}"
        )


@app.post(
    "/api/v1/auth/login",
    response_model=AuthResponse,
    summary="Xác thực đăng nhập sinh viên bằng MSSV hoặc Email",
    tags=["Auth"]
)
async def login_user(request_body: UserLoginRequest):
    user_info = authenticate_user(
        identifier=request_body.identifier,
        password=request_body.password
    )
    if not user_info:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Thông tin đăng nhập không chính xác (Mã sinh viên/Email hoặc mật khẩu không đúng)."
        )
    token = f"mm_token_{int(time.time())}_{secrets.token_hex(16)}"
    return AuthResponse(
        status="success",
        token=token,
        user=UserPublicInfo(**user_info)
    )


@app.get(
    "/api/v1/auth/me/{student_id}",
    response_model=UserPublicInfo,
    summary="Truy xuất thông tin tài khoản người dùng theo MSSV",
    tags=["Auth"]
)
async def get_user_me(student_id: str):
    user_info = get_user_by_id(student_id)
    if not user_info:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Không tìm thấy người dùng có mã sinh viên '{student_id}'."
        )
    return UserPublicInfo(**user_info)


# =============================================================================
# ENDPOINT 1: TIẾP NHẬN & BÓC TÁCH BẢNG ĐIỂM PDF
# =============================================================================
@app.post(
    "/api/v1/profile/upload-transcript",
    response_model=TranscriptParsingResponse,
    summary="Bóc tách tệp PDF bảng điểm/CV và khử định danh PII",
    tags=["Profile"]
)
async def upload_transcript(
    file: UploadFile = File(..., description="Tệp tin PDF bảng điểm hoặc CV"),
    document_type: str = Form("transcript", description="Loại tài liệu: transcript hoặc cv"),
    student_id: Optional[str] = Form(None, description="Mã số sinh viên nếu đã đăng nhập")
):
    # 1. Kiểm tra kích thước và định dạng tệp tin
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Hệ thống chỉ chấp nhận tệp định dạng PDF (.pdf)."
        )

    file_bytes = await file.read(10 * 1024 * 1024 + 1)
    if len(file_bytes) > 10 * 1024 * 1024:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="Dung lượng tệp vượt quá giới hạn cho phép (tối đa 10MB)."
        )

    # 2. Kiểm tra Magic Bytes (%PDF tìm kiếm trong 1024 bytes đầu theo chuẩn ISO 32000-1)
    if b"%PDF" not in file_bytes[:1024]:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Tệp tin không phải định dạng PDF hợp lệ (không tìm thấy tiêu đề %PDF)."
        )

    # 3. Đẩy tác vụ bóc tách CPU-bound sang Worker Thread Pool
    try:
        response = await run_in_threadpool(parse_transcript_document, file_bytes)

        return response
    except DocumentExtractionError as exc:
        raise HTTPException(status_code=exc.status_code, detail={"code": exc.code, "message": str(exc)}) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Không thể xử lý PDF. Vui lòng thử lại; không có dữ liệu mẫu được tạo.") from exc
    finally:
        del file_bytes


@app.post("/api/v1/profile/{student_id}", tags=["Profile"])
async def save_profile_endpoint(student_id: str, request: Request):
    """Lưu trữ hoặc cập nhật thông tin bảng điểm/CV vào CSDL SQLite."""
    try:
        data = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Dữ liệu JSON không hợp lệ.")

    full_name = str(data.get("full_name", f"Sinh viên {student_id}")).strip()
    gpa_value = data.get("cumulative_gpa", data.get("gpa"))
    gpa = float(gpa_value) if gpa_value is not None else None
    credits = int(data.get("total_credits", 0))
    courses = data.get("courses", [])
    skills = data.get("detected_skills", [])
    riasec_scores = data.get("riasec_scores", {})
    career_tags = data.get("career_tags", [])

    save_user_profile(
        student_id=student_id,
        full_name=full_name,
        cumulative_gpa=gpa,
        total_credits=credits,
        courses=courses,
        detected_skills=skills,
        riasec_scores=riasec_scores,
        career_tags=career_tags
    )
    return {"status": "success", "student_id": student_id, "message": "Đã lưu hồ sơ sinh viên vào CSDL."}


@app.get("/api/v1/profile/{student_id}", tags=["Profile"])
async def get_profile_endpoint(student_id: str):
    """Truy xuất hồ sơ bảng điểm và kỹ năng của sinh viên theo MSSV."""
    profile = get_user_profile(student_id)
    if not profile:
        raise HTTPException(status_code=404, detail=f"Chưa có hồ sơ cho sinh viên {student_id}")
    return profile


# =============================================================================
# ENDPOINT 2: GỢI Ý CHUYÊN NGÀNH BẰNG QWEN
# =============================================================================
@app.post(
    "/api/v1/assessment/calculate-match",
    response_model=CalculateMatchResponse,
    summary="Dùng Qwen xếp hạng đúng các lĩnh vực người học đã chọn và lưu kết quả",
    tags=["Assessment"]
)
async def calculate_match(request_body: CalculateMatchRequest):
    try:
        return await asyncio.wait_for(generate_ai_assessment(request_body), timeout=250)
    except asyncio.TimeoutError as exc:
        raise HTTPException(504, "Node HPC xử lý đánh giá quá thời gian.") from exc
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Không thể tạo kết quả AI. Không dùng dữ liệu mẫu để thay thế."
        )


@app.get(
    "/api/v1/assessment/{student_id}",
    summary="Truy xuất kết quả đánh giá khoảng cách kỹ năng đã lưu từ CSDL SQLite",
    tags=["Assessment"]
)
async def get_assessment_endpoint(student_id: str):
    record = get_assessment(student_id)
    if not record:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Chưa có kết quả đánh giá kỹ năng nào được lưu cho sinh viên {student_id}."
        )
    return record["assessment"]


@app.post(
    "/api/v1/assessment/{student_id}",
    summary="Lưu hoặc cập nhật kết quả đánh giá kỹ năng vào CSDL SQLite",
    tags=["Assessment"]
)
async def save_assessment_endpoint(student_id: str, request_body: Dict[str, Any]):
    try:
        target_career = str(request_body.get("target_career", "devops_cloud"))
        save_assessment(
            student_id=student_id,
            target_career=target_career,
            assessment_dict=request_body
        )
        return {"status": "success", "student_id": student_id}
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Lỗi lưu trữ đánh giá kỹ năng: {str(e)}"
        )


# =============================================================================
# ENDPOINT 3: RAG, SINH LỘ TRÌNH THEO GIAI ĐOẠN & LƯU CSDL BỀN VỮNG
# =============================================================================
@app.post(
    "/api/v1/roadmap/generate",
    response_model=RoadmapGenerationResponse,
    summary="RAG truy xuất ChromaDB và Ollama Qwen 2.5 sinh lộ trình 3 giai đoạn",
    tags=["Roadmap"]
)
async def generate_roadmap(request_body: RoadmapGenerationRequest):
    try:
        return await asyncio.wait_for(OllamaAIService.generate_roadmap_json(request_body), timeout=105)
    except asyncio.TimeoutError as exc:
        raise HTTPException(504, "Node HPC xử lý lộ trình quá thời gian.") from exc
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Không thể sinh lộ trình từ dữ liệu CTĐT đã xác minh."
        )


@app.get(
    "/api/v1/roadmap/{student_id}",
    summary="Truy vấn lộ trình học tập cá nhân hóa đã lưu trong CSDL của sinh viên",
    tags=["Roadmap"]
)
async def get_saved_roadmap_endpoint(student_id: str):
    record = get_roadmap(student_id)
    if not record:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Chưa có lộ trình học tập nào được lưu cho sinh viên {student_id}."
        )
    if not record.get("curriculum_cohort_year") or not record.get("curriculum_sources"):
        raise HTTPException(
            status_code=status.HTTP_410_GONE,
            detail="Lộ trình đã lưu chưa có nguồn CTĐT theo khóa; hãy tạo lại để lấy dữ liệu đã xác minh.",
        )
    return record


@app.post(
    "/api/v1/roadmap/{student_id}/progress",
    summary="Cập nhật tiến độ hoàn thành các checkbox môn học/đồ án và điểm sẵn sàng vào CSDL",
    tags=["Roadmap"]
)
async def update_roadmap_progress_endpoint(student_id: str, request_body: UpdateProgressRequest):
    updated = update_roadmap_progress(
        student_id=student_id,
        completed_items=request_body.completed_items,
        readiness_score=request_body.readiness_score
    )
    return {
        "status": "success",
        "student_id": student_id,
        "updated": updated,
        "readiness_score": request_body.readiness_score
    }


# =============================================================================
# ENDPOINT 4: STREAMING TRỢ LÝ ẢO AI (SERVER-SENT EVENTS)
# =============================================================================
@app.get("/api/v1/chat/models", response_model=list[ChatModelStatus], tags=["Assistant"])
async def get_chat_models() -> list[ChatModelStatus]:
    return await model_catalog()


@app.post(
    "/api/v1/chat/stream",
    summary="Trợ lý ảo cố vấn học tập streaming token thời gian thực",
    tags=["Assistant"]
)
async def chat_stream(request_body: ChatStreamRequest):
    generator = OllamaAIService.stream_chat_tokens(request_body)
    return StreamingResponse(
        generator,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )


@app.get(
    "/api/v1/chat/history/{student_id}",
    summary="Truy xuất lịch sử đoạn chat của sinh viên với trợ lý AI",
    tags=["Assistant"]
)
async def get_chat_history_endpoint(student_id: str, session_id: Optional[str] = None):
    history = get_chat_history(student_id, session_id=session_id)
    return {"student_id": student_id, "session_id": session_id or "all", "messages": history}


@app.post(
    "/api/v1/chat/history/{student_id}",
    summary="Lưu trữ tin nhắn vào lịch sử hội thoại CSDL",
    tags=["Assistant"]
)
async def save_chat_message_endpoint(student_id: str, request: Request):
    try:
        data = await request.json()
    except Exception:
        data = {}
    role = str(data.get("role", "user"))
    content = str(data.get("content", ""))
    session_id = str(data.get("session_id", "default"))
    if content:
        save_chat_message(student_id, role, content, session_id=session_id)
    return {"status": "success", "student_id": student_id, "session_id": session_id}



# =============================================================================
# ENDPOINT 5: TRA CỨU KHUNG CHƯƠNG TRÌNH ĐÀO TẠO MẪU
# =============================================================================
@app.get(
    "/api/v1/curriculum/{major_id}",
    summary="Truy vấn khung CTĐT đã xác minh theo khóa từ ChromaDB",
    tags=["Curriculum"]
)
async def get_curriculum(major_id: str, curriculum_cohort_year: int):
    courses = chroma_service.query_recommended_courses([], major_id, curriculum_cohort_year, top_k=10)
    return {
        "major_id": major_id,
        "curriculum_cohort_year": curriculum_cohort_year,
        "total_courses": len(courses),
        "courses": courses
    }


# =============================================================================
# ENDPOINT 6: KIỂM TRA SỨC KHỎE HỆ THỐNG & TÌNH TRẠNG GPU (HEALTHCHECK)
# =============================================================================
@app.get(
    "/api/v1/health",
    response_model=HealthCheckResponse,
    summary="Kiểm tra trạng thái Gateway và mức chiếm dụng VRAM GPU Compute Node",
    tags=["System"]
)
async def health_check():
    # Kiểm tra VRAM GPU qua lệnh nvidia-smi nếu khả dụng
    vram_used = vram_total = 0
    try:
        smi_out = (await run_in_threadpool(
            subprocess.check_output,
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,nounits,noheader"],
            encoding="utf-8", timeout=1,
        )).strip()
        parts = smi_out.split(",")
        if len(parts) == 2:
            vram_used = int(parts[0].strip())
            vram_total = int(parts[1].strip())
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    ollama_status, active_model = "offline", ""
    try:
        async with httpx.AsyncClient(timeout=0.6) as client:
            response = await client.get(f"{OLLAMA_BASE_URL}/api/ps")
            response.raise_for_status()
            models = response.json().get("models", [])
            ollama_status = "online"
            active_model = models[0].get("name", "") if models else ""
    except (httpx.HTTPError, ValueError, TypeError, AttributeError):
        pass

    return HealthCheckResponse(
        status="healthy",
        gateway_node=GatewayNodeStatus(
            device="Linux Edge Gateway Node",
            os="Ubuntu 22.04 LTS",
            sqlite_cache_size_kb=1420
        ),
        private_compute_node=PrivateComputeNodeStatus(
            device="Private HPC Compute Node",
            gpu_status="NVIDIA CUDA GPU" if vram_total else "unavailable",
            vram_used_mb=vram_used,
            vram_total_mb=vram_total,
            ollama_status=ollama_status,
            active_model=active_model
        )
    )


# =============================================================================
# ADMIN DATABASE ENDPOINTS (QUẢN TRỊ CSDL)
# =============================================================================

ADMIN_ALLOWED_TABLES = ["users", "user_profiles", "roadmaps", "assessments", "chat_history", "riasec_surveys"]

@app.get("/api/v1/admin/stats", tags=["Admin"])
async def get_admin_db_stats():
    """Tổng quan dung lượng, trạng thái WAL và số lượng bản ghi của CSDL SQLite."""
    db_size_kb = 0
    wal_size_kb = 0
    if os.path.exists(DB_PATH):
        db_size_kb = round(os.path.getsize(DB_PATH) / 1024, 1)
    wal_path = f"{DB_PATH}-wal"
    if os.path.exists(wal_path):
        wal_size_kb = round(os.path.getsize(wal_path) / 1024, 1)

    table_counts = {}
    conn = get_db_connection()
    cursor = conn.cursor()
    for tbl in ADMIN_ALLOWED_TABLES:
        try:
            cursor.execute(f"SELECT COUNT(*) FROM {tbl}")
            table_counts[tbl] = cursor.fetchone()[0]
        except Exception:
            table_counts[tbl] = 0
    conn.close()

    backup_dir = os.path.expanduser("~/data/backups")
    latest_backup = "Chưa có bản backup"
    if os.path.exists(backup_dir):
        files = [os.path.join(backup_dir, f) for f in os.listdir(backup_dir) if f.endswith(".db")]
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
        "latest_backup": latest_backup,
        "server_time": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    }


@app.get("/api/v1/admin/table/{table_name}", tags=["Admin"])
async def get_admin_table_records(
    table_name: str,
    search: Optional[str] = None,
    limit: int = 50,
    offset: int = 0
):
    """Truy xuất danh sách bản ghi theo bảng kèm tìm kiếm và phân trang an toàn."""
    if table_name not in ADMIN_ALLOWED_TABLES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Bảng '{table_name}' không hợp lệ hoặc bị hạn chế truy cập. Các bảng hợp lệ: {ADMIN_ALLOWED_TABLES}"
        )

    limit = max(1, min(limit, 200))
    offset = max(0, offset)

    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute(f"PRAGMA table_info({table_name});")
    columns_info = [{"name": r["name"], "type": r["type"], "pk": bool(r["pk"])} for r in cursor.fetchall() if r["name"] != "password_hash"]

    query = f"SELECT * FROM {table_name}"
    count_query = f"SELECT COUNT(*) FROM {table_name}"
    params = []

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


@app.delete("/api/v1/admin/table/{table_name}/{record_id}", tags=["Admin"])
async def delete_admin_table_record(table_name: str, record_id: str):
    """Xóa an toàn một bản ghi khỏi bảng chỉ định theo khóa chính."""
    if table_name not in ADMIN_ALLOWED_TABLES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Bảng '{table_name}' không hợp lệ."
        )

    conn = get_db_connection()
    cursor = conn.cursor()

    pk_field = "id" if table_name == "chat_history" else "student_id"
    cursor.execute(f"DELETE FROM {table_name} WHERE {pk_field} = ?", (record_id,))
    deleted = cursor.rowcount
    conn.commit()
    conn.close()

    if deleted == 0:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Không tìm thấy bản ghi có {pk_field}='{record_id}' trong bảng '{table_name}'."
        )

    return {
        "status": "success",
        "message": f"Đã xóa thành công bản ghi '{record_id}' khỏi bảng '{table_name}'.",
        "deleted_count": deleted
    }


# =============================================================================
# ENDPOINTS RIASEC SURVEY & CÁ NHÂN HÓA (PERSONALIZATION)
# =============================================================================

@app.post("/api/v1/survey/riasec", response_model=RiasecSurveyResponse, tags=["Survey"])
async def save_survey_endpoint(survey_data: RiasecSurveySaveRequest):
    """Lưu trữ kết quả bài trắc nghiệm tính cách nghề nghiệp RIASEC của sinh viên."""
    try:
        save_riasec_survey(
            student_id=survey_data.student_id,
            answers=survey_data.answers,
            scores=survey_data.scores,
            dominant_code=survey_data.dominant_code
        )
        saved = get_riasec_survey(survey_data.student_id)
        if not saved:
            raise HTTPException(status_code=500, detail="Không thể lưu bài khảo sát.")
        return saved
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Lỗi lưu trữ bài khảo sát: {str(e)}")


@app.get("/api/v1/survey/riasec/{student_id}", response_model=RiasecSurveyResponse, tags=["Survey"])
async def get_survey_endpoint(student_id: str):
    """Truy xuất kết quả và câu trả lời bài trắc nghiệm RIASEC của sinh viên."""
    saved = get_riasec_survey(student_id)
    if not saved:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Chưa có bài khảo sát RIASEC nào được lưu cho sinh viên {student_id}."
        )
    return saved


@app.get("/api/v1/chat/sessions/{student_id}", tags=["Advisor"])
async def get_chat_sessions_endpoint(student_id: str):
    """Lấy danh sách các phiên tư vấn AI của sinh viên."""
    sessions = get_chat_sessions(student_id)
    return {"student_id": student_id, "sessions": sessions}


@app.get("/api/v1/user/{student_id}/full-state", response_model=UserFullStateResponse, tags=["Personalization"])
async def get_user_full_state_endpoint(student_id: str):
    """Lấy toàn bộ hồ sơ cá nhân hóa (Bảng điểm, Khảo sát, Đánh giá, Lộ trình, Chat) theo sinh viên."""
    state = get_user_full_state(student_id)
    return state


class UpdateUserProfileLocalRequest(BaseModel):
    full_name: Optional[str] = None
    cumulative_gpa: Optional[float] = None
    gpa: Optional[float] = None
    total_credits: Optional[int] = None
    completed_credits: Optional[int] = None


@app.post("/api/v1/user/{student_id}/profile", tags=["Personalization"])
async def update_user_profile_endpoint(student_id: str, req: UpdateUserProfileLocalRequest):
    """Cập nhật thông tin GPA, Tín chỉ tích lũy của sinh viên vào CSDL SQLite."""
    conn = get_db_connection()
    cursor = conn.cursor()
    now_str = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    cursor.execute("SELECT * FROM user_profiles WHERE student_id = ?", (student_id,))
    row = cursor.fetchone()

    target_gpa = req.cumulative_gpa if req.cumulative_gpa is not None else req.gpa
    target_credits = req.total_credits if req.total_credits is not None else req.completed_credits

    if not row:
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



@app.get("/api/v1/admin/students", tags=["Admin"])
async def get_admin_students_endpoint():
    """Lấy danh sách tổng hợp toàn bộ sinh viên kèm kết quả đánh giá cho Site Admin."""
    students = get_all_students_admin()
    return {"status": "success", "total": len(students), "students": students}


@app.get("/api/v1/admin/export", tags=["Admin"])
async def export_admin_data(format: str = "json", table: Optional[str] = None):
    """Xuất dữ liệu toàn hệ thống dưới dạng JSON hoặc CSV cho phòng đào tạo / quản trị viên."""
    import io
    import csv

    if table and table not in ADMIN_ALLOWED_TABLES:
        raise HTTPException(status_code=400, detail=f"Bảng '{table}' không hợp lệ. Cho phép: {ADMIN_ALLOWED_TABLES}")

    if format.lower() == "csv":
        output = io.StringIO()
        if table:
            conn = get_db_connection()
            cursor = conn.cursor()
            cursor.execute(f"SELECT * FROM {table}")
            rows = cursor.fetchall()
            conn.close()
            if rows:
                fieldnames = rows[0].keys()
                writer = csv.DictWriter(output, fieldnames=fieldnames)
                writer.writeheader()
                for r in rows:
                    writer.writerow(dict(r))
            filename = f"majormatch_{table}_export.csv"
        else:
            students = get_all_students_admin()
            if students:
                fieldnames = students[0].keys()
                writer = csv.DictWriter(output, fieldnames=fieldnames)
                writer.writeheader()
                for s in students:
                    writer.writerow(s)
            filename = "majormatch_all_students_export.csv"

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
            conn = get_db_connection()
            cursor = conn.cursor()
            cursor.execute(f"SELECT * FROM {table}")
            rows = [dict(r) for r in cursor.fetchall()]
            conn.close()
            return {"status": "success", "table": table, "total": len(rows), "records": rows}
        else:
            students = get_all_students_admin()
            return {"status": "success", "total_students": len(students), "students": students}

