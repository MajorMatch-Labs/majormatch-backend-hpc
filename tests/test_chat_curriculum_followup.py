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


# Import the service without opening a connection to the developer's ChromaDB.
_original_http_client = chromadb.HttpClient
chromadb.HttpClient = lambda **kwargs: _StubChromaClient()
try:
    from rag_service import OllamaAIService
finally:
    chromadb.HttpClient = _original_http_client


async def collect_events(generator):
    return [event async for event in generator]


class ChatCurriculumFollowupTests(unittest.TestCase):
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
