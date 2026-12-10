"""Cohort-scoped VKU curriculum retrieval and Qwen advising; no sample fallback."""
import asyncio
import json
import os
import re
from typing import Any, AsyncGenerator, Dict, List, Optional

import chromadb
import httpx
from fastapi import HTTPException

from ai_runtime import GPU_SEMAPHORE, OLLAMA_BASE_URL, OLLAMA_MODEL
from schemas import (
    ChatStreamRequest,
    PhaseMilestone,
    PracticalProject,
    RecommendedCourse,
    RoadmapGenerationRequest,
    RoadmapGenerationResponse,
)

CHROMADB_HOST = os.getenv("CHROMADB_HOST", "localhost")
CHROMADB_PORT = int(os.getenv("CHROMADB_PORT", "8001"))
CURRICULUM_COLLECTION_NAME = "vku_official_curricula_v1"


def _resolve_curriculum_cohort(requested_year: Optional[int], student_id: Optional[str]) -> int:
    match = re.match(r"^(\d{2})[A-Z]{2,4}\d+$", (student_id or "").strip(), flags=re.IGNORECASE)
    inferred_year = 2000 + int(match.group(1)) if match else None
    if requested_year is not None:
        if 2000 <= requested_year <= 2099:
            if inferred_year is not None and inferred_year != requested_year:
                raise HTTPException(status_code=422, detail="Năm khóa không khớp với mã sinh viên.")
            return requested_year
        raise HTTPException(status_code=422, detail="Năm khóa học không hợp lệ.")

    if inferred_year is not None:
        return inferred_year
    raise HTTPException(
        status_code=422,
        detail="Thiếu năm khóa. Hãy truyền curriculum_cohort_year hoặc dùng MSSV VKU dạng YYITnnn/YYAInnn.",
    )


def _source_url(row: Dict[str, Any]) -> str:
    return str(row.get("source_url") or "").strip()


def _source_label(row: Dict[str, Any]) -> str:
    title = str(row.get("source_title") or "Tài liệu CTĐT VKU").strip()
    page = row.get("page")
    page_text = f", trang {page}" if page not in (None, "") else ""
    return f"{title}{page_text}"


def _as_string_list(value: Any) -> List[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str):
        return [part.strip() for part in re.split(r"[,;\n]", value) if part.strip()]
    return []


class ChromaDBService:
    """Access only the versioned collection of imported, cited VKU source records."""

    def __init__(self):
        self.client = None
        self.collection = None
        self._initialize_db()

    def _initialize_db(self):
        try:
            self.client = chromadb.HttpClient(host=CHROMADB_HOST, port=CHROMADB_PORT)
            self.client.heartbeat()
        except Exception:
            persist_dir = os.path.join(os.path.dirname(__file__), "chroma_local_storage")
            self.client = chromadb.PersistentClient(path=persist_dir)

        # The previous curriculum_courses collection contained sample records.
        # This separate collection is intentionally empty until verified sources are imported.
        self.collection = self.client.get_or_create_collection(
            name=CURRICULUM_COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    @staticmethod
    def _rows(results: Dict[str, Any]) -> List[Dict[str, Any]]:
        metadatas = (results or {}).get("metadatas") or [[]]
        documents = (results or {}).get("documents") or [[]]
        rows = []
        for metadata, document in zip(metadatas[0], documents[0]):
            row = dict(metadata or {})
            row["source_text"] = document or ""
            if _source_url(row) and row.get("source_text"):
                rows.append(row)
        return rows

    def query_recommended_courses(
        self,
        missing_skills: List[str],
        target_major_id: str,
        curriculum_cohort_year: int,
        top_k: int = 10,
    ) -> List[Dict[str, Any]]:
        if not target_major_id:
            raise HTTPException(status_code=422, detail="Thiếu mã chương trình VKU mục tiêu.")
        query_text = " ".join(missing_skills) if missing_skills else f"Chương trình {target_major_id}"
        try:
            results = self.collection.query(
                query_texts=[query_text],
                n_results=top_k,
                where={"$and": [
                    {"cohort_year": curriculum_cohort_year},
                    {"program_id": target_major_id},
                ]},
            )
        except Exception as exc:
            raise HTTPException(status_code=503, detail="Không truy vấn được kho CTĐT VKU đã xác minh.") from exc

        rows = self._rows(results)
        if not rows:
            raise HTTPException(
                status_code=503,
                detail=f"Chưa nạp dữ liệu CTĐT có nguồn dẫn cho chương trình {target_major_id}, khóa {curriculum_cohort_year}.",
            )
        return rows

    def query_curriculum(self, query_text: str, curriculum_cohort_year: int, top_k: int = 8) -> List[Dict[str, Any]]:
        try:
            results = self.collection.query(
                query_texts=[query_text],
                n_results=top_k,
                where={"cohort_year": curriculum_cohort_year},
            )
        except Exception as exc:
            raise HTTPException(status_code=503, detail="Không truy vấn được kho CTĐT VKU đã xác minh.") from exc

        rows = self._rows(results)
        if not rows:
            raise HTTPException(
                status_code=503,
                detail=f"Chưa nạp dữ liệu CTĐT có nguồn dẫn cho khóa {curriculum_cohort_year}; chatbot không suy đoán chương trình.",
            )
        return rows


chroma_service = ChromaDBService()


class OllamaAIService:
    """Qwen generation grounded in retrieved official VKU documents."""

    @staticmethod
    def _build_roadmap_prompt(
        request: RoadmapGenerationRequest,
        cohort_year: int,
        retrieved_courses: List[Dict[str, Any]],
    ) -> str:
        records = []
        for row in retrieved_courses:
            records.append({
                "course_code": row.get("course_code"),
                "course_name": row.get("course_name"),
                "credits": row.get("credits"),
                "skills": _as_string_list(row.get("skills")),
                "prerequisites": _as_string_list(row.get("prerequisites")),
                "program_id": row.get("program_id"),
                "program_name": row.get("program_name"),
                "source": _source_label(row),
                "source_url": _source_url(row),
                "source_text": row.get("source_text"),
            })
        readiness = request.initial_readiness_score
        allowed_skills = sorted(set(request.missing_skills) | {
            skill for row in retrieved_courses for skill in _as_string_list(row.get("skills"))
        })
        return f"""Bạn là cố vấn học tập MajorMatch. Trả lời bằng tiếng Việt.
Dữ kiện CTĐT phải lấy nguyên văn từ hồ sơ nguồn bên dưới, đúng khóa {cohort_year} và chương trình {request.target_major_id}.
Không dùng thông tin từ khóa khác. Không tự thêm môn, mã môn, số tín chỉ, điều kiện tiên quyết hay tuyên bố đây là yêu cầu bắt buộc của VKU.
Chỉ chọn course_code có trong dữ liệu cung cấp. Tên môn và tín chỉ phải khớp nguồn. Nếu dữ liệu không đủ thì trả danh sách rỗng thay vì đoán.
Tạo đúng 3 giai đoạn năng lực, không chia theo học kỳ. Đề tài đồ án và chứng chỉ (nếu có) chỉ là gợi ý do AI tạo, không phải dữ kiện/chứng nhận của VKU.
Chỉ sử dụng target_skills/milestone_skills từ danh sách cho phép sau: {json.dumps(allowed_skills, ensure_ascii=False)}.
Không tự tạo điểm sẵn sàng. Giữ readiness_score là {readiness if readiness is not None else "null"}.
Trả DUY NHẤT JSON có dạng:
{{"target_major":"...","semesters":[{{"phase_number":1,"phase_title":"Giai đoạn 1: ...","target_focus":"...","milestone_skills":[],"recommended_courses":[{{"course_code":"...","course_name":"...","credits":2,"rationale":"...","target_skills":[]}}],"certifications":[],"practical_project":{{"project_title":"...","description":"Gợi ý do AI tạo","target_skills":[]}}}},{{"phase_number":2,"phase_title":"Giai đoạn 2: ...","target_focus":"...","milestone_skills":[],"recommended_courses":[],"certifications":[],"practical_project":{{"project_title":"...","description":"Gợi ý do AI tạo","target_skills":[]}}}},{{"phase_number":3,"phase_title":"Giai đoạn 3: ...","target_focus":"...","milestone_skills":[],"recommended_courses":[],"certifications":[],"practical_project":{{"project_title":"...","description":"Gợi ý do AI tạo","target_skills":[]}}}}]}}
Thông tin người học:
- Chương trình mục tiêu: {request.target_major_id}
- Kỹ năng cần bồi đắp: {json.dumps(request.missing_skills, ensure_ascii=False)}
- Môn đã hoàn thành theo hồ sơ gửi lên: {json.dumps(request.completed_course_codes, ensure_ascii=False)}
Nguồn CTĐT đã truy xuất:
{json.dumps(records, ensure_ascii=False)}
"""

    @staticmethod
    def _normalize_roadmap(
        data: Dict[str, Any],
        request: RoadmapGenerationRequest,
        cohort_year: int,
        retrieved_courses: List[Dict[str, Any]],
    ) -> RoadmapGenerationResponse:
        phase_rows = data.get("semesters") or data.get("phases")
        if not isinstance(phase_rows, list) or len(phase_rows) != 3:
            raise HTTPException(status_code=502, detail="Qwen không trả đúng ba giai đoạn; không tạo lộ trình thay thế.")

        courses_by_code = {str(row.get("course_code", "")).strip().upper(): row for row in retrieved_courses}
        allowed_skills = set(request.missing_skills)
        for row in retrieved_courses:
            allowed_skills.update(_as_string_list(row.get("skills")))
        completed_codes = {code.strip().upper() for code in request.completed_course_codes}
        used_course_codes = set()
        phases: List[PhaseMilestone] = []

        for index, raw_phase in enumerate(phase_rows, start=1):
            if not isinstance(raw_phase, dict):
                raise HTTPException(status_code=502, detail="Qwen trả dữ liệu giai đoạn không hợp lệ.")
            phase_title = raw_phase.get("phase_title") or raw_phase.get("semester_title")
            if not isinstance(phase_title, str) or not phase_title.strip():
                raise HTTPException(status_code=502, detail="Qwen thiếu tên giai đoạn hợp lệ.")
            raw_courses = raw_phase.get("recommended_courses") or []
            if not isinstance(raw_courses, list):
                raise HTTPException(status_code=502, detail="Qwen trả danh sách môn học không hợp lệ.")
            recommended = []
            for item in raw_courses:
                if not isinstance(item, dict):
                    raise HTTPException(status_code=502, detail="Qwen trả một học phần không đúng cấu trúc.")
                code = str(item.get("course_code") or "").strip().upper()
                row = courses_by_code.get(code)
                if not row:
                    raise HTTPException(status_code=502, detail=f"Qwen đề xuất mã môn ngoài tài liệu VKU: {code or '(trống)'}.")
                if code in used_course_codes:
                    raise HTTPException(status_code=502, detail=f"Qwen lặp môn {code} giữa các giai đoạn.")
                used_course_codes.add(code)
                source_name = str(row.get("course_name") or "").strip()
                credits = row.get("credits")
                if not source_name or not isinstance(credits, int):
                    raise HTTPException(status_code=503, detail=f"Bản ghi môn {code} thiếu tên hoặc số tín chỉ đã xác minh.")
                returned_name = str(item.get("course_name") or "").strip()
                if returned_name.casefold() != source_name.casefold() or item.get("credits") != credits:
                    raise HTTPException(status_code=502, detail=f"Qwen làm sai tên/tín chỉ của môn {code} so với nguồn.")
                source_skills = _as_string_list(row.get("skills"))
                proposed_skills = _as_string_list(item.get("target_skills"))
                if any(skill not in source_skills for skill in proposed_skills):
                    raise HTTPException(status_code=502, detail=f"Qwen gán kỹ năng không có trong dữ liệu môn {code}.")
                prerequisites = _as_string_list(row.get("prerequisites"))
                prerequisites_satisfied = not prerequisites or all(
                    prerequisite.strip().upper() in completed_codes
                    for prerequisite in prerequisites
                    if prerequisite.strip().casefold() not in {"none", "không", "không có"}
                )
                rationale = item.get("rationale")
                if not isinstance(rationale, str) or not rationale.strip():
                    raise HTTPException(status_code=502, detail=f"Qwen thiếu lý do đề xuất môn {code}.")
                recommended.append(RecommendedCourse(
                    course_code=code,
                    course_name=source_name,
                    credits=credits,
                    rationale=rationale.strip(),
                    target_skills=proposed_skills,
                    prerequisites_satisfied=prerequisites_satisfied,
                    source_url=_source_url(row),
                ))

            milestone_skills = _as_string_list(raw_phase.get("milestone_skills"))
            project_data = raw_phase.get("practical_project") or {}
            if not isinstance(project_data, dict):
                raise HTTPException(status_code=502, detail="Qwen trả dữ liệu đồ án không hợp lệ.")
            project_skills = _as_string_list(project_data.get("target_skills"))
            if any(skill not in allowed_skills for skill in milestone_skills + project_skills):
                raise HTTPException(status_code=502, detail="Qwen gán kỹ năng không nằm trong hồ sơ hoặc dữ liệu CTĐT.")
            project = None
            title = project_data.get("project_title")
            description = project_data.get("description")
            if title or description:
                if not isinstance(title, str) or not isinstance(description, str):
                    raise HTTPException(status_code=502, detail="Qwen trả tên/mô tả đồ án không hợp lệ.")
                project = PracticalProject(
                    project_title=title.strip(),
                    description=description.strip(),
                    target_skills=project_skills,
                )
            phases.append(PhaseMilestone(
                phase_number=index,
                phase_title=phase_title.strip(),
                semester_number=None,
                semester_title=None,
                target_focus=str(raw_phase.get("target_focus") or "").strip() or None,
                milestone_skills=milestone_skills,
                recommended_courses=recommended,
                certifications=_as_string_list(raw_phase.get("certifications")),
                practical_project=project,
            ))

        source_urls = sorted({_source_url(row) for row in retrieved_courses if _source_url(row)})
        program_name = request.target_major or next(
            (str(row.get("program_name")).strip() for row in retrieved_courses if row.get("program_name")),
            request.target_major_id or "",
        )
        if not program_name:
            raise HTTPException(status_code=503, detail="Nguồn CTĐT thiếu tên chương trình.")

        return RoadmapGenerationResponse(
            student_id=request.student_id,
            curriculum_cohort_year=cohort_year,
            curriculum_sources=source_urls,
            target_major=program_name,
            target_major_id=request.target_major_id,
            job_readiness_percentage=request.initial_readiness_score,
            readiness_score=request.initial_readiness_score,
            semesters=phases,
            phases=phases,
        )

    @classmethod
    async def generate_roadmap_json(cls, request: RoadmapGenerationRequest) -> RoadmapGenerationResponse:
        cohort_year = _resolve_curriculum_cohort(request.curriculum_cohort_year, request.student_id)
        if not request.target_major_id:
            raise HTTPException(status_code=422, detail="Thiếu chương trình VKU mục tiêu.")
        retrieved_courses = chroma_service.query_recommended_courses(
            request.missing_skills,
            request.target_major_id,
            cohort_year,
        )
        prompt = cls._build_roadmap_prompt(request, cohort_year, retrieved_courses)

        try:
            async with GPU_SEMAPHORE:
                async with httpx.AsyncClient(timeout=httpx.Timeout(90.0, connect=5.0)) as client:
                    response = await client.post(
                        f"{OLLAMA_BASE_URL}/api/generate",
                        json={
                            "model": OLLAMA_MODEL,
                            "prompt": prompt,
                            "format": "json",
                            "stream": False,
                            "options": {"temperature": 0.1, "top_p": 0.9, "num_predict": 1400},
                        },
                    )
                    response.raise_for_status()
        except httpx.TimeoutException as exc:
            raise HTTPException(status_code=504, detail="Qwen xử lý quá thời gian; không tạo lộ trình mẫu.") from exc
        except (httpx.RequestError, httpx.HTTPStatusError) as exc:
            raise HTTPException(status_code=503, detail="Không kết nối được Qwen/Ollama; không tạo lộ trình mẫu.") from exc

        try:
            raw = response.json().get("response", "")
            data = json.loads(raw)
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            raise HTTPException(status_code=502, detail="Qwen trả JSON không hợp lệ; không tạo lộ trình mẫu.") from exc
        if not isinstance(data, dict):
            raise HTTPException(status_code=502, detail="Qwen trả cấu trúc lộ trình không hợp lệ.")
        return cls._normalize_roadmap(data, request, cohort_year, retrieved_courses)

    @staticmethod
    def _chat_error(message: str) -> str:
        data = json.dumps({"error": message}, ensure_ascii=False)
        return f"event: message\ndata: {data}\n\n"

    @classmethod
    async def stream_chat_tokens(cls, request: ChatStreamRequest) -> AsyncGenerator[str, None]:
        try:
            cohort_year = _resolve_curriculum_cohort(request.curriculum_cohort_year, request.student_id)
            query_text = " ".join([
                request.message,
                request.major_focus or "",
                request.context.target_major if request.context else "",
                " ".join(request.context.missing_skills or []) if request.context else "",
            ])
            curriculum_rows = chroma_service.query_curriculum(query_text, cohort_year)
        except HTTPException as exc:
            yield cls._chat_error(str(exc.detail))
            return

        student_id = request.student_id
        session_id = request.session_id or request.conversation_id or "anonymous"
        user_state: Dict[str, Any] = {}
        if student_id:
            try:
                from database import get_user_full_state
                user_state = get_user_full_state(student_id) or {}
            except Exception:
                user_state = {}

        profile = user_state.get("profile") or {}
        roadmap = user_state.get("roadmap") or {}
        if (
            roadmap.get("curriculum_cohort_year") != cohort_year
            or not roadmap.get("curriculum_sources")
        ):
            roadmap = {}
        survey = user_state.get("riasec_survey") or {}
        readiness = roadmap.get("job_readiness_percentage")
        gpa = profile.get("cumulative_gpa")
        actual_name = profile.get("full_name") or "bạn"
        sources = [{
            "title": _source_label(row),
            "url": _source_url(row),
            "course_code": row.get("course_code"),
            "course_name": row.get("course_name"),
            "source_text": row.get("source_text"),
        } for row in curriculum_rows]
        retrieved_context = json.dumps(sources, ensure_ascii=False)
        system_instruction = f"""Bạn là trợ lý tư vấn học tập MajorMatch, trả lời bằng tiếng Việt, ngắn gọn và đúng trọng tâm.
Phạm vi dữ kiện chương trình là VKU khóa {cohort_year}. Chỉ khẳng định mã môn, tên môn, tín chỉ, học kỳ, tiên quyết và quy định khi chúng xuất hiện rõ trong NGUỒN CTĐT được truy xuất.
Nếu nguồn không có câu trả lời, nói rõ chưa tìm thấy trong tài liệu đang có và hỏi thêm thông tin khi cần; không đoán, không dùng kiến thức của khóa khác.
Khi nêu dữ kiện CTĐT, ghi nguồn theo dạng [Nguồn: tên tài liệu, trang nếu có] và chỉ dùng URL thuộc sources.
Các gợi ý học tập/đồ án do AI tạo phải được gọi là gợi ý, không phải yêu cầu chính thức của VKU.
Không tự nhận biết hay bịa GPA, điểm sẵn sàng hoặc tiến độ. Dữ liệu hồ sơ thực tế:
- Người học: {actual_name}
- GPA: {gpa if gpa is not None else "chưa có dữ liệu"}
- Chương trình đang xem: {roadmap.get("target_major") or request.major_focus or (request.context.target_major if request.context else None) or "chưa chọn"}
- Readiness: {readiness if readiness is not None else "chưa có dữ liệu"}
- RIASEC: {json.dumps(survey.get("riasec_scores") or {}, ensure_ascii=False)}
- Kỹ năng cần bồi đắp do người học cung cấp: {json.dumps(request.missing_skills or (request.context.missing_skills if request.context else []) or [], ensure_ascii=False)}
NGUỒN CTĐT ĐÃ TRUY XUẤT:
{retrieved_context}
"""
        payload = {
            "model": OLLAMA_MODEL,
            "messages": [
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": request.message},
            ],
            "stream": True,
            "options": {"temperature": 0.2, "num_predict": 700},
        }
        if student_id:
            try:
                from database import save_chat_message
                save_chat_message(student_id, "user", request.message, session_id=session_id)
            except Exception:
                pass

        reply_parts: List[str] = []
        try:
            async with GPU_SEMAPHORE:
                async with httpx.AsyncClient(timeout=httpx.Timeout(90.0, connect=5.0)) as client:
                    async with client.stream("POST", f"{OLLAMA_BASE_URL}/api/chat", json=payload) as stream:
                        stream.raise_for_status()
                        async for line in stream.aiter_lines():
                            if not line:
                                continue
                            try:
                                chunk = json.loads(line)
                            except json.JSONDecodeError:
                                continue
                            content = chunk.get("message", {}).get("content", "")
                            done = chunk.get("done", False)
                            if content:
                                reply_parts.append(content)
                            event_data = json.dumps({"token": content, "done": done}, ensure_ascii=False)
                            yield f"event: message\ndata: {event_data}\n\n"
                            if done:
                                break
        except httpx.TimeoutException:
            yield cls._chat_error("Qwen xử lý quá thời gian. Hãy thử lại; hệ thống không tạo câu trả lời mẫu.")
            return
        except (httpx.RequestError, httpx.HTTPStatusError):
            yield cls._chat_error("Không kết nối được Qwen/Ollama. Hãy kiểm tra node HPC rồi thử lại.")
            return

        if student_id:
            try:
                from database import save_chat_message
                reply = "".join(reply_parts).strip()
                if reply:
                    save_chat_message(student_id, "assistant", reply, session_id=session_id)
            except Exception:
                pass
