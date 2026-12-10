import asyncio
import json
import unittest
from unittest.mock import AsyncMock, patch

from fastapi import HTTPException

from recommendation_service import _get_candidates, _parse_recommendation, generate_ai_assessment
from schemas import CalculateMatchRequest, HollandScores


class AIRecommendationTests(unittest.TestCase):
    def test_generates_one_ai_result_per_selected_tag(self):
        selected = ["ai_engineer", "fullstack_dev", "mobile_dev"]
        model_outputs = [
            {"recommendation": {"career_tag_id": "ai_engineer", "major_id": "CS_DATA_AI", "fit_score": 82, "explanation": "Với lĩnh vực AI & Khoa học dữ liệu, chuyên ngành Khoa học Dữ liệu & Trí tuệ Nhân tạo, căn cứ khảo sát RIASEC của bạn."}},
            {"recommendation": {"career_tag_id": "fullstack_dev", "major_id": "SE_FULLSTACK", "fit_score": 74, "explanation": "Với lĩnh vực Phát triển Web Fullstack, chuyên ngành Kỹ thuật Phần mềm & Lập trình Fullstack, căn cứ khảo sát RIASEC của bạn."}},
            {"recommendation": {"career_tag_id": "mobile_dev", "major_id": "SE_FULLSTACK", "fit_score": 69, "explanation": "Với lĩnh vực Phát triển ứng dụng di động, chuyên ngành Kỹ thuật Phần mềm & Lập trình Fullstack, đây là ánh xạ hiện có trong danh mục."}},
        ]
        request = CalculateMatchRequest(
            student_id="SYNTHETIC-TEST",
            holland_scores=HollandScores(investigative=4.5),
            target_career_tags=selected,
        )

        with patch("recommendation_service._request_qwen", new_callable=AsyncMock) as call_qwen:
            call_qwen.side_effect = [json.dumps(output, ensure_ascii=False) for output in model_outputs]
            response = asyncio.run(generate_ai_assessment(request))

        self.assertEqual(len(response.top_matches), len(selected))
        self.assertEqual(
            {item.career_tag_id for item in response.top_matches},
            set(selected),
        )
        self.assertEqual(response.recommendation_source, "AI-GENERATED")
        self.assertEqual(response.total_analyzed_majors, 3)
        self.assertEqual(len(response.radar_chart_data), 6)
        self.assertTrue(all(axis.user_score is None for axis in response.radar_chart_data))
        self.assertEqual(response.skill_breakdown.missing_skills, [])
        self.assertIn("chưa có minh chứng", response.analysis_basis)
        self.assertEqual(call_qwen.await_count, len(selected))
        self.assertEqual(
            [call.args[0]["selected_field"]["career_tag_id"] for call in call_qwen.await_args_list],
            selected,
        )

    def test_ai_unavailable_is_an_error_not_a_sample_result(self):
        request = CalculateMatchRequest(target_career_tags=["devops_cloud"])
        with patch("recommendation_service._request_qwen", new_callable=AsyncMock) as call_qwen:
            call_qwen.side_effect = HTTPException(status_code=503, detail="Qwen offline")
            with self.assertRaises(HTTPException) as raised:
                asyncio.run(generate_ai_assessment(request))
        self.assertEqual(raised.exception.status_code, 503)
        call_qwen.assert_awaited_once()

    def test_rejects_unconfigured_tags_without_calling_ai(self):
        with self.assertRaises(HTTPException) as raised:
            _get_candidates(["not_a_real_career_tag"])
        self.assertEqual(raised.exception.status_code, 422)

    def test_rejects_ai_output_for_the_wrong_selected_field(self):
        candidates = _get_candidates(["ai_engineer", "fullstack_dev", "devops_cloud"])
        content = json.dumps({"recommendation": {
            "career_tag_id": "fullstack_dev",
            "major_id": "SE_FULLSTACK",
            "fit_score": 70,
            "explanation": "Với lĩnh vực Phát triển Web Fullstack, chuyên ngành Kỹ thuật Phần mềm & Lập trình Fullstack.",
        }})
        with self.assertRaises(HTTPException) as raised:
            _parse_recommendation(content, "ai_engineer", candidates["ai_engineer"], set())
        self.assertEqual(raised.exception.status_code, 502)

    def test_rejects_ai_output_with_unsupported_program_id(self):
        candidates = _get_candidates(["devops_cloud"])
        content = json.dumps({"recommendation": {
            "career_tag_id": "devops_cloud",
            "major_id": "CS_DATA_AI",
            "fit_score": 70,
            "explanation": "Với lĩnh vực Điện toán đám mây & DevOps, chuyên ngành Khoa học Dữ liệu & Trí tuệ Nhân tạo.",
        }})
        with self.assertRaises(HTTPException) as raised:
            _parse_recommendation(content, "devops_cloud", candidates["devops_cloud"], set())
        self.assertEqual(raised.exception.status_code, 502)


if __name__ == "__main__":
    unittest.main(verbosity=2)
