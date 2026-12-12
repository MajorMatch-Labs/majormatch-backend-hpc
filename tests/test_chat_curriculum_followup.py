import asyncio
import json
import unittest
from unittest.mock import AsyncMock, patch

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
        request = ChatStreamRequest(message="Gợi ý cho tôi dựa trên điểm môn học, kỹ năng và lộ trình?",
                                    gateway_profile_context={**user_state, "roadmap": roadmap})

        with patch("rag_service.choose_with_ollama", new=AsyncMock(return_value="A")), \
             patch("database.get_user_profile", side_effect=AssertionError("HPC must not read the learner DB")), \
             patch("database.save_chat_message", side_effect=AssertionError("HPC must not save messages")), \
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
            "Gợi ý dựa trên GPA, điểm môn học, kỹ năng và lộ trình của tôi?",
        )

        self.assertEqual(context["detected_skills_from_uploaded_profile"], ["Python", "SQL"])
        self.assertEqual(context["course_grades_from_uploaded_profile"][0]["grade_point_4_scale"], 3.5)
        self.assertEqual(context["saved_roadmap"]["phases"][0]["phase_title"], "Foundation")
        self.assertNotIn("2.89", str(context))
        self.assertIsNone(context["verified_cumulative_gpa"])

    def test_personal_course_question_skips_official_curriculum_lookup(self):
        self.assertTrue(_is_personal_profile_question("Điểm môn học của tôi thế nào?"))
        self.assertFalse(_is_personal_profile_question("Điều kiện tiên quyết trong lộ trình của tôi là gì?"))

    def test_explicit_course_scope_bypasses_tool_choice_and_uses_reviewed_citation(self):
        request = ChatStreamRequest(message="DE1001 ngành Quản trị kinh doanh khóa 2021 có mấy tín chỉ?")
        source = {"source_title": "VKU plan.doc", "source_locator": "body.table.4.row.4"}
        with patch("rag_service.choose_with_ollama", new=AsyncMock()) as choose, \
             patch("rag_service.chroma_service.query_curriculum", return_value=[source]) as query, \
             patch("rag_service.httpx.AsyncClient", _FakeOllamaClient):
            events = asyncio.run(collect_events(OllamaAIService.stream_chat_tokens(request)))

        choose.assert_not_awaited()
        self.assertEqual(query.call_args.args[1], 2021)
        self.assertEqual(query.call_args.kwargs["program_slug"], "QTKD")
        self.assertTrue(query.call_args.kwargs["exact_only"])
        self.assertIn("VKU plan.doc, body.table.4.row.4", "".join(events))

    def test_first_curriculum_question_asks_for_program_once(self):
        request = ChatStreamRequest(
            curriculum_cohort_year=2023,
            message="Khóa 23 có bao nhiêu học phần?",
        )

        with patch("rag_service.choose_with_ollama", new=AsyncMock(return_value="B")):
            events = asyncio.run(collect_events(OllamaAIService.stream_chat_tokens(request)))
        responses = [json.loads(event.split("data: ")[1]) for event in events if event.startswith("event: message")]
        self.assertEqual(len(responses), 1)
        self.assertTrue(responses[0]["done"])
        self.assertIn("hãy cho mình biết chương trình VKU", responses[0]["token"])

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

        with patch("rag_service.choose_with_ollama", new=AsyncMock(return_value="B")), \
             patch("rag_service.chroma_service.query_curriculum", return_value=[]) as query:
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

        with patch("rag_service.choose_with_ollama", new=AsyncMock(return_value="B")), \
             patch("rag_service.chroma_service.query_curriculum", return_value=[]) as query:
            events = asyncio.run(collect_events(OllamaAIService.stream_chat_tokens(request)))

        query.assert_called_once()
        self.assertEqual(query.call_args.kwargs["program_slug"], "CNTT")
        answer = "".join(events)
        self.assertIn("chưa có đoạn tài liệu VKU đã được rà soát", answer)
        self.assertNotIn("hãy cho mình biết chương trình VKU", answer.casefold())


if __name__ == "__main__":
    unittest.main()
