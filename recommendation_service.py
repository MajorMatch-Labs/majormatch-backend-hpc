"""AI-generated career recommendations grounded in the learner's submitted inputs."""

import json
import math
from typing import Any, Dict, List, Optional, Set

import httpx
from fastapi import HTTPException

from ai_runtime import GPU_SEMAPHORE, OLLAMA_BASE_URL, OLLAMA_MODEL
from ml_engine import (
    CAREER_TAG_TO_MAJOR_MAP,
    COURSE_SKILL_MAPPING,
    MAJOR_BENCHMARKS,
    MLEngine,
    RADAR_AXIS_SKILLS,
    SKILL_TO_INDEX,
    contains_skill_name,
)
from schemas import CalculateMatchRequest, CalculateMatchResponse, MajorMatchRankItem, SkillBreakdown


CAREER_TAG_LABELS = {
    "ai_engineer": "AI & Khoa học dữ liệu",
    "fullstack_dev": "Phát triển Web Fullstack",
    "devops_cloud": "Điện toán đám mây & DevOps",
    "cyber_sec": "An toàn thông tin",
    "mobile_dev": "Phát triển ứng dụng di động",
    "embedded_iot": "IoT & Hệ thống nhúng",
}

CAREER_STANDARD_SOURCE = (
    "The current short survey uses RIASEC categories but is a project questionnaire, "
    "not a validated standardized instrument."
)
BENCHMARK_SOURCE = (
    "Legacy internal MAJOR_BENCHMARKS configuration; not yet replaced with versioned international occupational data."
)


def _recommendation_scope_note(career_tag_id: str, major_id: str) -> Optional[str]:
    return (
        f"Hướng nghề dùng khảo sát RIASEC hiện tại. {CAREER_STANDARD_SOURCE} "
        "Chuẩn nghề quốc tế có phiên bản chưa được nạp; điểm tham chiếu hiện tại không phải chuẩn quốc tế."
    )


def _collect_profile_skill_evidence(request: CalculateMatchRequest) -> Set[str]:
    evidenced = {skill.strip().casefold() for skill in request.detected_skills if skill.strip()}
    for course in request.courses:
        evidenced.update(
            skill.casefold()
            for skill in COURSE_SKILL_MAPPING.get(course.course_code.upper(), {})
        )
    return evidenced


def _is_skill_evidenced(skill: str, evidenced: Set[str]) -> bool:
    normalized = skill.casefold()
    return any(normalized == item or contains_skill_name(item, skill) for item in evidenced)


def _major_profile_data(
    major_id: str,
    user_vector: Any,
    has_academic_evidence: bool,
    evidenced_skills: Set[str],
) -> Dict[str, Any]:
    benchmark = MAJOR_BENCHMARKS[major_id]
    key_skills = benchmark.get("key_skills", {})
    unmatched_skills = None
    if has_academic_evidence:
        unmatched_skills = sorted(
            skill for skill in key_skills
            if not _is_skill_evidenced(skill, evidenced_skills)
        )

    radar_data = []
    for axis_name, benchmark_score in benchmark["axes_weights"].items():
        axis_skills = [skill for skill in RADAR_AXIS_SKILLS.get(axis_name, []) if skill in SKILL_TO_INDEX]
        if not has_academic_evidence:
            user_score = None
            score_source = "NO_PROFILE_EVIDENCE"
        elif axis_skills:
            scores = [float(user_vector[SKILL_TO_INDEX[skill]]) for skill in axis_skills]
            user_score = round(sum(scores) / len(scores), 1)
            score_source = "PROFILE_EVIDENCE" if any(
                _is_skill_evidenced(skill, evidenced_skills) for skill in axis_skills
            ) else "NOT_FOUND_IN_PROFILE"
        else:
            user_score = None
            score_source = "NO_RELEVANT_PROFILE_EVIDENCE"
        radar_data.append({
            "axis_name": axis_name,
            "user_score": user_score,
            "benchmark_score": benchmark_score,
            "user_score_source": score_source,
        })

    return {
        "benchmark_source": BENCHMARK_SOURCE,
        "required_skills": sorted(key_skills),
        "profile_unmatched_skills": unmatched_skills,
        "radar_data": radar_data,
    }


def _get_candidates(selected_tags: List[str]) -> Dict[str, List[str]]:
    if not selected_tags:
        raise HTTPException(status_code=422, detail="Hãy chọn ít nhất một lĩnh vực trước khi phân tích.")
    if len(selected_tags) > 5:
        raise HTTPException(status_code=422, detail="Chỉ có thể phân tích tối đa 5 lĩnh vực đã chọn.")
    if len(set(selected_tags)) != len(selected_tags):
        raise HTTPException(status_code=422, detail="Danh sách lĩnh vực có lựa chọn trùng lặp.")

    candidates: Dict[str, List[str]] = {}
    for tag in selected_tags:
        allowed_majors = [
            major_id for major_id in CAREER_TAG_TO_MAJOR_MAP.get(tag, [])
            if major_id in MAJOR_BENCHMARKS
        ]
        if tag not in CAREER_TAG_LABELS or not allowed_majors:
            raise HTTPException(
                status_code=422,
                detail=f"Chưa có cấu hình chuyên ngành cho lĩnh vực đã chọn: {tag}.",
            )
        candidates[tag] = allowed_majors
    return candidates


def _parse_recommendation(
    content: str,
    career_tag_id: str,
    candidate_ids: List[str],
    evidenced_skills: Set[str],
) -> Dict[str, Any]:
    try:
        payload = json.loads(content)
    except (TypeError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=502, detail="Qwen trả kết quả không đúng JSON; không tạo gợi ý thay thế.") from exc

    item = payload.get("recommendation") if isinstance(payload, dict) else None
    if not isinstance(item, dict):
        item = payload
    if not isinstance(item, dict):
        raise HTTPException(status_code=502, detail="Qwen trả một gợi ý không đúng cấu trúc dữ liệu.")

    returned_tag = item.get("career_tag_id")
    major_id = item.get("major_id")
    score = item.get("fit_score")
    explanation = item.get("explanation")
    if returned_tag != career_tag_id:
        raise HTTPException(status_code=502, detail="Qwen trả sai lĩnh vực đang được phân tích.")
    if not isinstance(major_id, str) or major_id not in candidate_ids:
        raise HTTPException(status_code=502, detail="Qwen chọn chuyên ngành ngoài danh sách hợp lệ của lĩnh vực.")
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score) or not 0 <= score <= 100:
        raise HTTPException(status_code=502, detail="Qwen trả điểm phù hợp không hợp lệ.")
    if not isinstance(explanation, str) or not explanation.strip() or len(explanation) > 1000:
        raise HTTPException(status_code=502, detail="Qwen thiếu phần giải thích hợp lệ cho lĩnh vực này.")

    explanation = explanation.strip()
    expected_tag_label = CAREER_TAG_LABELS[career_tag_id]
    expected_major_name = MAJOR_BENCHMARKS[major_id]["name"]
    normalized_explanation = explanation.casefold()
    if (
        not normalized_explanation.startswith("với lĩnh vực ")
        or expected_tag_label.casefold() not in normalized_explanation
        or expected_major_name.casefold() not in normalized_explanation
    ):
        raise HTTPException(
            status_code=502,
            detail="Qwen trả giải thích sai ngôn ngữ hoặc không khớp lĩnh vực/chuyên ngành đã chọn.",
        )
    if any(
        other_id != major_id and other_major["name"].casefold() in normalized_explanation
        for other_id, other_major in MAJOR_BENCHMARKS.items()
    ):
        raise HTTPException(status_code=502, detail="Qwen nhắc đến chuyên ngành khác trong phần giải thích.")
    if any(
        contains_skill_name(explanation, skill) and not _is_skill_evidenced(skill, evidenced_skills)
        for skill in SKILL_TO_INDEX
    ):
        raise HTTPException(status_code=502, detail="Qwen nêu kỹ năng không có trong minh chứng đã gửi.")

    return {
        "career_tag_id": career_tag_id,
        "major_id": major_id,
        "fit_score": round(float(score), 1),
        "explanation": explanation,
    }


async def _generate_recommendation_for_tag(
    career_tag_id: str,
    candidate_ids: List[str],
    profile_data: Dict[str, Any],
    evidenced_skills: Set[str],
) -> Dict[str, Any]:
    tag_request = {
        **profile_data,
        "selected_field": {
            "career_tag_id": career_tag_id,
            "career_tag_label": CAREER_TAG_LABELS[career_tag_id],
            "candidate_reference_profiles": [
                {
                    "major_id": major_id,
                    "major_name": MAJOR_BENCHMARKS[major_id]["name"],
                }
                for major_id in candidate_ids
            ],
        },
        "output_rule": "Sinh đúng một recommendation cho selected_field này; không gộp các tag khác dù có cùng major_id.",
    }

    for attempt in range(2):
        request_data = tag_request
        if attempt:
            request_data = {
                **tag_request,
                "correction_instruction": (
                    "Lần trước không đạt kiểm tra cấu trúc hoặc ngữ cảnh. Hãy trả lại đúng một recommendation "
                    "cho selected_field hiện tại và tuân thủ toàn bộ explanation_rules."
                ),
            }
        content = await _request_qwen(request_data)
        try:
            return _parse_recommendation(content, career_tag_id, candidate_ids, evidenced_skills)
        except HTTPException as exc:
            if attempt == 1:
                raise HTTPException(
                    status_code=502,
                    detail=f"Qwen không tạo được gợi ý hợp lệ cho lĩnh vực {CAREER_TAG_LABELS[career_tag_id]} sau hai lần thử.",
                ) from exc

    raise HTTPException(status_code=502, detail=f"Qwen không tạo được gợi ý cho lĩnh vực {CAREER_TAG_LABELS[career_tag_id]}.")


async def _request_qwen(prompt_data: Dict[str, Any]) -> str:
    system_prompt = (
        "Bạn là bộ máy gợi ý hướng chuyên ngành của MajorMatch. Hãy trả lời bằng tiếng Việt. "
        "Chỉ đánh giá các lĩnh vực người học đã chọn. Dùng điểm RIASEC, môn học/điểm và kỹ năng "
        "được gửi trong dữ liệu; không suy đoán thành tích, năng lực, môn học hay kỹ năng chưa có. "
        "Mỗi explanation phải bắt đầu bằng đúng dạng 'Với lĩnh vực <career_tag_label>, chuyên ngành <major_name>...' "
        "và ghi nguyên văn hai tên đó của chính mục. "
        "Chỉ nêu kỹ năng có mặt trong mapped_skills của course_evidence thực tế hoặc skills_explicitly_extracted_from_profile. "
        "Môn học đã gửi chỉ là minh chứng đã học/được ghi trong hồ sơ, không tự chứng minh người học đã thành thạo kỹ năng. "
        "Không dùng CTĐT VKU làm taxonomy hoặc benchmark cho gợi ý hướng nghề. "
        "Nếu nhiều lĩnh vực đã chọn cùng tham chiếu một major_id, vẫn trả riêng một recommendation cho mỗi career_tag_id; "
        "Không nhắc chuyên ngành khác. Nếu lĩnh vực được chọn đang ánh xạ tới một chương trình rộng hơn "
        "hoặc không phải chuyên ngành chuyên biệt tương ứng, phải nói rõ giới hạn ánh xạ, không khẳng định "
        "đó là chuyên ngành chuyên sâu của lĩnh vực đã chọn. "
        "Nếu không có minh chứng học tập/CV, hãy nói rõ điểm chỉ phản ánh khảo sát RIASEC và sở thích, "
        "không khẳng định người học đã thành thạo hay thiếu kỹ năng nào. "
        "Với selected_field, chọn đúng một major_id trong candidate_reference_profiles. "
        "Trả đúng một mục duy nhất trong khóa recommendation. fit_score là ước lượng phù hợp tương đối "
        "0–100, không phải xác suất đã hiệu chuẩn. explanation ngắn gọn, nêu căn cứ thực tế từ đầu vào. "
        "Chỉ trả JSON theo dạng: {\"recommendation\":{\"career_tag_id\":\"...\","
        "\"major_id\":\"...\",\"fit_score\":70,\"explanation\":\"...\"}}"
    )
    body = {
        "model": OLLAMA_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(prompt_data, ensure_ascii=False)},
        ],
        "format": "json",
        "stream": False,
        "options": {"temperature": 0, "num_predict": 500},
    }
    try:
        async with GPU_SEMAPHORE:
            async with httpx.AsyncClient(timeout=httpx.Timeout(90.0, connect=5.0)) as client:
                response = await client.post(f"{OLLAMA_BASE_URL}/api/chat", json=body)
                response.raise_for_status()
    except httpx.TimeoutException as exc:
        raise HTTPException(status_code=504, detail="Qwen xử lý quá thời gian. Hãy thử lại; không dùng dữ liệu mẫu.") from exc
    except (httpx.RequestError, httpx.HTTPStatusError) as exc:
        raise HTTPException(status_code=503, detail="Không kết nối được Qwen/Ollama. Hãy bật model rồi thử lại; không dùng dữ liệu mẫu.") from exc

    try:
        content = response.json()["message"]["content"]
    except (ValueError, KeyError, TypeError) as exc:
        raise HTTPException(status_code=502, detail="Ollama trả phản hồi không hợp lệ; không dùng dữ liệu mẫu.") from exc
    if not isinstance(content, str) or not content.strip():
        raise HTTPException(status_code=502, detail="Qwen trả nội dung trống; không dùng dữ liệu mẫu.")
    return content


async def generate_ai_assessment(request: CalculateMatchRequest) -> CalculateMatchResponse:
    selected_tags = request.target_career_tags
    candidates = _get_candidates(selected_tags)
    has_academic_evidence = bool(request.courses or request.detected_skills)
    user_vector = MLEngine.vectorize_user_courses(request.courses, request.detected_skills)
    evidenced_skills = _collect_profile_skill_evidence(request)

    profile_data = {
        "riasec_scores": request.holland_scores.model_dump(),
        "course_evidence": [
            {
                **course.model_dump(),
                "mapped_skills": sorted(COURSE_SKILL_MAPPING.get(course.course_code.upper(), {}).keys()),
            }
            for course in request.courses
        ],
        "skills_explicitly_extracted_from_profile": request.detected_skills,
        "academic_evidence_available": has_academic_evidence,
        "explanation_rules": [
            "Viết explanation bằng tiếng Việt có dấu.",
            "Mở đầu từng explanation bằng 'Với lĩnh vực <career_tag_label>, chuyên ngành <major_name>...' và giữ nguyên hai tên.",
            "Chỉ nêu kỹ năng được ghi trong mapped_skills của môn đã gửi hoặc kỹ năng trích xuất từ hồ sơ.",
            "Môn học trong hồ sơ là minh chứng học tập, không tự chứng minh người học đã thành thạo kỹ năng.",
            "Nếu tên chương trình không phải chuyên ngành chuyên biệt tương ứng với lĩnh vực, hãy nêu giới hạn ánh xạ rõ ràng.",
            "Tách gợi ý hướng nghề khỏi chương trình VKU; chỉ lộ trình và chatbot mới dùng dữ liệu CTĐT VKU.",
            "Giữ một kết quả riêng cho mỗi career_tag_id; các tag có thể cùng major_id nếu cùng thuộc một chương trình trong CTĐT.",
        ],
    }
    generated = [
        await _generate_recommendation_for_tag(tag_id, candidates[tag_id], profile_data, evidenced_skills)
        for tag_id in selected_tags
    ]
    if len(generated) != len(selected_tags) or {item["career_tag_id"] for item in generated} != set(selected_tags):
        raise HTTPException(status_code=502, detail="Không ghép đủ một gợi ý cho mỗi lĩnh vực đã chọn; không tạo dữ liệu thay thế.")
    selection_order = {tag_id: index for index, tag_id in enumerate(selected_tags)}
    generated.sort(key=lambda item: (-item["fit_score"], selection_order[item["career_tag_id"]]))
    analysis_basis = ["RIASEC", "lĩnh vực đã chọn"]
    if request.courses:
        analysis_basis.append("môn học và điểm đã cung cấp")
    if request.detected_skills:
        analysis_basis.append("kỹ năng được trích xuất từ hồ sơ")
    if not has_academic_evidence:
        analysis_basis.append("chưa có minh chứng học tập/CV")

    matches = [
        MajorMatchRankItem(
            major_id=item["major_id"],
            major_name=MAJOR_BENCHMARKS[item["major_id"]]["name"],
            career_tag_id=item["career_tag_id"],
            career_tag_label=CAREER_TAG_LABELS[item["career_tag_id"]],
            match_percentage=item["fit_score"],
            rank=index,
            description=item["explanation"],
            recommendation_scope_note=_recommendation_scope_note(item["career_tag_id"], item["major_id"]),
            recommendation_source="AI-GENERATED",
            **_major_profile_data(item["major_id"], user_vector, has_academic_evidence, evidenced_skills),
        )
        for index, item in enumerate(generated, start=1)
    ]
    return CalculateMatchResponse(
        top_matches=matches,
        radar_chart_data=matches[0].radar_data or [],
        skill_breakdown=SkillBreakdown(),
        selected_career_tags=selected_tags,
        recommendation_source="AI-GENERATED",
        recommendation_model=OLLAMA_MODEL,
        analysis_basis="; ".join(analysis_basis),
        academic_evidence_available=has_academic_evidence,
        target_career=",".join(selected_tags),
        total_analyzed_majors=len(matches),
    )
