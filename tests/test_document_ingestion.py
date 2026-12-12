"""Synthetic-only regression fixtures; no learner documents are stored."""
import io
import os
import shutil
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image, ImageDraw, ImageFont
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

from parser import DocumentExtractionError, PDFParserEngine, parse_transcript_document


def text_pdf(pages):
    out = io.BytesIO()
    document = canvas.Canvas(out)
    for page in pages:
        cursor = document.beginText(45, 790)
        cursor.setFont("Helvetica", 11)
        for line in page.splitlines():
            cursor.textLine(line)
        document.drawText(cursor)
        document.showPage()
    document.save()
    return out.getvalue()


def scan_pdf():
    image = Image.new("RGB", (1240, 1754), "white")
    font_path = Path("C:/Windows/Fonts/arial.ttf")
    if not font_path.exists():
        font_path = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    font = ImageFont.truetype(str(font_path), 38)
    draw = ImageDraw.Draw(image)
    lines = ["SYNTHETIC CV", "SKILLS", "Python, Docker, SQL, Kubernetes", "EXPERIENCE", "Built applications with PostgreSQL.", "EDUCATION", "Computer Science", "GPA: 3.50 / 4.00"]
    for index, line in enumerate(lines):
        draw.text((70, 100 + index * 100), line, font=font, fill="black")
    out = io.BytesIO()
    pdf = canvas.Canvas(out, pagesize=(620, 877))
    pdf.drawImage(ImageReader(image), 0, 0, width=620, height=877)
    pdf.showPage()
    pdf.save()
    image.close()
    return out.getvalue()


class DocumentIngestionTests(unittest.TestCase):
    def test_cv_uses_only_explicit_skills_and_keeps_unknown_academics(self):
        profile = parse_transcript_document(text_pdf(["SYNTHETIC RESUME\nSKILLS\nPython, C++, C#, JavaScript, Node.js\nPROJECTS\nBuilt a Docker service.\nEDUCATION\nComputer science student."])).profile_data
        self.assertTrue(profile.is_valid_profile)
        self.assertEqual(profile.document_type, "cv")
        self.assertEqual(set(profile.detected_skills), {"Python", "C++", "C#", "JavaScript", "Node.js", "Docker"})
        self.assertIsNone(profile.cumulative_gpa)
        self.assertEqual(profile.courses, [])
        self.assertIn("cumulative_gpa", profile.missing_fields)
        self.assertIn("total_credits", profile.missing_fields)

    def test_skills_on_last_page_are_not_truncated(self):
        first = "SYNTHETIC CV\nEDUCATION\n" + ("Academic background and professional experience. " * 90)
        profile = parse_transcript_document(text_pdf([first, "SKILLS\nKubernetes, PostgreSQL, Terraform\nPROJECTS\nDeployed services with AWS."])).profile_data
        self.assertIn("Kubernetes", profile.detected_skills)
        self.assertIn("PostgreSQL", profile.detected_skills)

    def test_language_boundaries_and_explicit_negations(self):
        skills = PDFParserEngine.detect_skills("JavaScript, Next.js, C++, C#; no experience with Java; want to learn Python", [])
        self.assertEqual(set(skills), {"JavaScript", "Next.js", "C++", "C#"})

    def test_failed_course_does_not_add_a_skill(self):
        courses = PDFParserEngine.parse_courses("CS101 Python Programming 3 F 0.0")
        self.assertEqual(PDFParserEngine.detect_skills("CS101 Python Programming 3 F 0.0", courses), [])

    def test_page_limit_is_an_actionable_error(self):
        with self.assertRaises(DocumentExtractionError) as error:
            parse_transcript_document(text_pdf(["SYNTHETIC CV with Python skills and project experience"] * 21))
        self.assertEqual(error.exception.code, "PDF_PAGE_LIMIT")

    def test_password_protected_pdf_is_rejected(self):
        import pypdf
        source = pypdf.PdfReader(io.BytesIO(text_pdf(["SYNTHETIC CV with Python skills and project experience"])))
        writer = pypdf.PdfWriter()
        writer.append_pages_from_reader(source)
        writer.encrypt("synthetic-password")
        protected = io.BytesIO()
        writer.write(protected)
        with self.assertRaises(DocumentExtractionError) as error:
            parse_transcript_document(protected.getvalue())
        self.assertEqual(error.exception.code, "PDF_ENCRYPTED")

    def test_extracted_cv_is_usable_by_the_project_skill_calculation(self):
        from schemas import CalculateMatchRequest, HollandScores
        from ml_engine import process_skill_assessment
        profile = parse_transcript_document(text_pdf(["SYNTHETIC CV\nSKILLS\nPython, SQL, Docker, Machine Learning\nPROJECTS\nBuilt a project with PostgreSQL.\nEDUCATION\nComputer Science"])).profile_data
        request = CalculateMatchRequest(student_id="SYNTHETIC-TEST-ONLY", detected_skills=profile.detected_skills,
            courses=[], holland_scores=HollandScores(realistic=4, investigative=5, artistic=2, social=3, enterprising=2, conventional=3),
            target_career_tags=["ai_engineer"])
        result = process_skill_assessment(request)
        self.assertTrue(result.top_matches)
        self.assertTrue(all(0 <= match.match_percentage <= 100 for match in result.top_matches))
        self.assertIn("Python", profile.detected_skills)
        self.assertIsNone(profile.cumulative_gpa)

    def test_course_titles_do_not_invent_tools(self):
        skills = PDFParserEngine.detect_skills("lap trinh\nlập trình hướng đối tượng và điện toán đám mây", [])
        self.assertIn("OOP", skills)
        self.assertNotIn("Java", skills)
        self.assertNotIn("C++", skills)
        self.assertNotIn("AWS", skills)

    def test_transcript_derives_weighted_gpa_from_actual_rows(self):
        profile = parse_transcript_document(text_pdf(["ACADEMIC TRANSCRIPT\nCS101 Intro Programming 3 A 4.0\nIT201 Database Design 2 B 3.0\nTotal credits: 5"])).profile_data
        self.assertEqual(len(profile.courses), 2)
        self.assertEqual(profile.cumulative_gpa, 3.6)
        self.assertEqual(profile.total_credits, 5)
        self.assertEqual(profile.document_type, "transcript")

    def test_gpa_scales_and_decimal_comma(self):
        self.assertIsNone(PDFParserEngine.extract_gpa("GPA: 8.7/10", []))
        self.assertIsNone(PDFParserEngine.extract_gpa("GPA (10): 3.5", []))
        self.assertIsNone(PDFParserEngine.extract_gpa("GPA: 3.5 out of 10", []))
        self.assertEqual(PDFParserEngine.extract_gpa("GPA: 3,45/4,00", []), 3.45)
        self.assertEqual(PDFParserEngine.extract_gpa("GPA: 3/4", []), 3.0)

    def test_corrupt_pdf_is_error_not_success(self):
        with self.assertRaises(DocumentExtractionError) as error:
            parse_transcript_document(b"%PDF corrupted fixture")
        self.assertEqual(error.exception.code, "INVALID_PDF")

    def test_unrelated_technical_document_is_not_a_cv(self):
        with self.assertRaises(DocumentExtractionError) as error:
            parse_transcript_document(text_pdf(["Machine Learning Lecture\nEducation and skills\nPython and PyTorch are used in this course syllabus."]))
        self.assertEqual(error.exception.code, "UNRELATED_DOCUMENT")

    def test_sparse_readable_cv_is_accepted_without_inventing_profile_fields(self):
        profile = parse_transcript_document(text_pdf(["SYNTHETIC CV\nEDUCATION\nUniversity student.\nEXPERIENCE\nNo technical activities are described here."])).profile_data
        self.assertTrue(profile.is_valid_profile)
        self.assertEqual(profile.document_type, "cv")
        self.assertEqual(profile.detected_skills, [])
        self.assertEqual(profile.courses, [])
        self.assertIsNone(profile.cumulative_gpa)
        self.assertEqual(profile.total_credits, 0)
        self.assertIn("detected_skills", profile.missing_fields)
        self.assertIn("cumulative_gpa", profile.missing_fields)

    def test_scan_without_ocr_is_an_actionable_error(self):
        with patch("parser._ocr_page", side_effect=DocumentExtractionError("OCR_UNAVAILABLE", "OCR is unavailable", 503)):
            with self.assertRaises(DocumentExtractionError) as error:
                parse_transcript_document(scan_pdf())
        self.assertEqual(error.exception.status_code, 503)

    @unittest.skipUnless(shutil.which("tesseract") or Path("C:/Program Files/Tesseract-OCR/tesseract.exe").is_file(), "Tesseract runtime required")
    def test_real_ocr_reads_image_only_cv_in_memory(self):
        profile = parse_transcript_document(scan_pdf()).profile_data
        self.assertEqual(profile.extraction_method, "ocr")
        self.assertTrue({"Python", "Docker", "SQL", "Kubernetes"}.issubset(profile.detected_skills))
        self.assertEqual(profile.cumulative_gpa, 3.5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
