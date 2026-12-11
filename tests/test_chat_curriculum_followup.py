import asyncio
import unittest
from unittest.mock import patch

import chromadb
from schemas import ChatStreamRequest


class _StubCollection:
    pass


class _StubChromaClient:
    def heartbeat(self):
        return None

    def get_or_create_collection(self, **kwargs):
        return _StubCollection()


class _FakeOllamaStream:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        return None

    def raise_for_status(self):
        return None

    async def aiter_lines(self):
        yield '{"message":{"content":"Đã đọc ngữ cảnh hồ sơ."},"done":true}'


class _FakeOllamaClient:
    payload = None

    def __init__(self, *_args, **_kwargs):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        return None

    def stream(self, _method, _url, json):
        self.__class__.payload = json
        return _FakeOllamaStream()


# Import the service without opening a connection to the developer's ChromaDB.
_original_http_client = chromadb.HttpClient
chromadb.HttpClient = lambda **kwargs: _StubChromaClient()
try:
    from rag_service import OllamaAIService, _compact_profile_context, _is_personal_profile_question
finally:
    chromadb.HttpClient = _original_http_client


async def collect_events(generator):
    return [event async for event in generator]


class ChatCurriculumFollowupTests(unittest.TestCase):
    def test_chat_sends_compact_saved_profile_to_qwen_without_stored_gpa(self):
        user_state = {
            "profile": {
                "cumulative_gpa": 2.89,
                "total_credits": 24,
                "updated_at": "2026-12-01T00:00:00Z",
                "detected_skills": ["Python", "SQL"],
                "courses": [{"course_code": "CS101", "course_name": "Programming", "credits": 3,
                             "grade_letter": "B+", "grade_point": 3.5}],
            },
            "riasec_survey": {"scores": {"S": 80}},
        }
        roadmap = {
            "target_major": "CNTT",
            "target_major_id": "CNTT",
            "curriculum_cohort_year": 2023,
            "curriculum_sources": ["approved-plan.pdf"],
            "readiness_score": 72,
            "phases": [{"phase_number": 1, "phase_title": "Foundation",
                        "recommended_courses": [{"course_code": "CS102", "course_name": "Data Structures", "credits": 3}]}],
            "completed_items": {"CS102": True},
            "updated_at": "2026-12-02T00:00:00Z",
        }
        request = ChatStreamRequest(student_id="TESTING-ONLY", message="Điểm môn học trong hồ sơ của tôi?")

        with patch("database.get_user_full_state", return_value=user_state), \
             patch("database.get_roadmap", return_value=roadmap), \
             patch("database.save_chat_message"), \
             patch("rag_service.httpx.AsyncClient", _FakeOllamaClient):
            asyncio.run(collect_events(OllamaAIService.stream_chat_tokens(request)))

        system_prompt = _FakeOllamaClient.payload["messages"][0]["content"]
        self.assertIn("Python", system_prompt)
        self.assertIn("CS101", system_prompt)
        self.assertIn("3.5", system_prompt)
        self.assertIn("Foundation", system_prompt)
        self.assertNotIn("2.89", system_prompt)

    def test_personal_context_includes_recorded_grades_skills_and_roadmap_but_not_gpa(self):
        context = _compact_profile_context(
            {
                "cumulative_gpa": 2.89,
                "total_credits": 24,
                "updated_at": "2026-12-01T00:00:00Z",
                "detected_skills": ["Python", "SQL"],
                "courses": [{"course_code": "CS101", "course_name": "Programming", "credits": 3,
                             "grade_letter": "B+", "grade_point": 3.5}],
            },
            {"scores": {"S": 80}},
            {"target_major": "CNTT", "curriculum_cohort_year": 2023,
             "curriculum_sources": ["approved-plan.pdf"], "readiness_score": 72,
             "phases": [{"phase_number": 1, "phase_title": "Foundation",
                         "recommended_courses": [{"course_code": "CS102", "course_name": "Data Structures", "credits": 3}]}],
             "completed_items": {"CS102": True}, "updated_at": "2026-12-02T00:00:00Z"},
            "Môn nào trong bảng điểm của tôi?",
        )

        self.assertEqual(context["detected_skills_from_uploaded_profile"], ["Python", "SQL"])
        self.assertEqual(context["course_grades_from_uploaded_profile"][0]["grade_point_4_scale"], 3.5)
        self.assertEqual(context["saved_roadmap"]["phases"][0]["phase_title"], "Foundation")
        self.assertNotIn("2.89", str(context))
        self.assertIn("not included", context["cumulative_gpa"])

    def test_personal_course_question_skips_official_curriculum_lookup(self):
        self.assertTrue(_is_personal_profile_question("Điểm môn học của tôi thế nào?"))
        self.assertFalse(_is_personal_profile_question("Điều kiện tiên quyết trong lộ trình của tôi là gì?"))

    def test_first_curriculum_question_asks_for_program_once(self):
        request = ChatStreamRequest(
            curriculum_cohort_year=2023,
            message="Khóa 23 có bao nhiêu học phần?",
        )

        events = asyncio.run(collect_events(OllamaAIService.stream_chat_tokens(request)))
        answer = "".join(events).casefold()

        self.assertIn('"done": true', answer)
        self.assertEqual(answer.count("vku"), 2)

    def test_chat_request_drops_unverified_gpa_fields(self):
        request = ChatStreamRequest(
            message="Lập kế hoạch học tập",
            gpa=2.89,
            context={"target_major": "Kỹ thuật phần mềm", "current_gpa": 2.89},
        )

        dumped = request.model_dump()
        self.assertNotIn("gpa", dumped)
        self.assertNotIn("current_gpa", dumped["context"])

    def test_program_clarification_reuses_pending_question_and_does_not_call_qwen_without_sources(self):
        request = ChatStreamRequest(
            curriculum_cohort_year=2023,
            curriculum_program_slug="CNTT",
            clarification_question="Khóa 23 có bao nhiêu học phần?",
            message="Công Nghệ Thông Tin",
        )

        with patch("rag_service.chroma_service.query_curriculum", return_value=[]) as query:
            events = asyncio.run(collect_events(OllamaAIService.stream_chat_tokens(request)))

        query.assert_called_once()
        self.assertIn("Khóa 23 có bao nhiêu học phần?", query.call_args.args[0])
        self.assertEqual(query.call_args.args[1], 2023)
        self.assertEqual(query.call_args.kwargs["program_slug"], "CNTT")
        answer = "".join(events)
        self.assertIn("chương trình Công nghệ thông tin", answer)
        self.assertIn("chưa có đoạn tài liệu VKU đã được rà soát", answer)
        self.assertNotIn("2.89", answer)

    def test_selected_program_prevents_repeated_program_prompt_on_later_curriculum_question(self):
        request = ChatStreamRequest(
            curriculum_cohort_year=2023,
            curriculum_program_slug="CNTT",
            message="Còn điều kiện tiên quyết thì sao?",
        )

        with patch("rag_service.chroma_service.query_curriculum", return_value=[]) as query:
            events = asyncio.run(collect_events(OllamaAIService.stream_chat_tokens(request)))

        query.assert_called_once()
        self.assertEqual(query.call_args.kwargs["program_slug"], "CNTT")
        answer = "".join(events)
        self.assertIn("chưa có đoạn tài liệu VKU đã được rà soát", answer)
        self.assertNotIn("hãy cho mình biết chương trình VKU", answer.casefold())


if __name__ == "__main__":
    unittest.main()
