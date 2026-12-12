"""Read evidence from PDF CVs/transcripts locally; never fabricate learner data."""

import gc
import io
import logging
import os
import re
import shutil
import threading
import time
import unicodedata
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pdfplumber
import pypdf

from schemas import CourseParsedItem, ProfileData, TranscriptParsingResponse

logger = logging.getLogger(__name__)
MAX_PAGES = 20
OCR_TIMEOUT = 20
OCR_LOCK = threading.Lock()


class DocumentExtractionError(ValueError):
    """An actionable, content-free error safe to return to the client."""

    def __init__(self, code: str, message: str, status_code: int = 422):
        super().__init__(message)
        self.code = code
        self.status_code = status_code


GRADE_LETTER_TO_POINT = {
    "A+": 4.0, "A": 4.0, "B+": 3.5, "B": 3.0,
    "C+": 2.5, "C": 2.0, "D+": 1.5, "D": 1.0, "F": 0.0,
}

# Canonical names consumed by ml_engine, with aliases actually present in a CV.
SKILL_ALIASES: Dict[str, Tuple[str, ...]] = {
    name: (name,) for name in (
        "Python", "Java", "C++", "C#", "JavaScript", "TypeScript", "Rust", "PHP",
        "Kotlin", "Swift", "SQL", "PostgreSQL", "MySQL", "SQLite", "MongoDB",
        "Redis", "Machine Learning", "Deep Learning", "Computer Vision", "NLP",
        "Data Mining", "Data Science", "Big Data", "Pandas", "NumPy", "Scikit-learn",
        "PyTorch", "TensorFlow", "Docker", "Kubernetes", "Linux", "Git", "DevOps",
        "CI/CD", "AWS", "Azure", "Cloud Computing", "OOP", "React", "Next.js",
        "Vue", "Angular", "FastAPI", "Node.js", "Express", "Django", "Flask",
        "Spring Boot", "Network Security", "Cryptography", "Distributed Systems",
        "Data Structures", "Algorithms", "Database Design", "Data Modeling",
        "Operating Systems", "Computer Networks", "TCP/IP", "Software Architecture",
        "Design Patterns", "Unit Testing", "Clean Code", "Microservices", "System Design",
        "Data Warehousing", "ETL Pipelines", "Data Analysis", "Neural Networks",
        "Feature Engineering", "Model Evaluation", "RAG", "Prompt Engineering",
        "Large Language Models", "AppSec", "Web Security", "Penetration Testing",
        "Problem Solving", "Communication", "Teamwork", "Project Management",
        "Agile/Scrum", "Research", "Linear Algebra", "Calculus", "Optimization",
        "Probability & Statistics", "Discrete Math", "Google Cloud", "Firebase",
        "HTML", "CSS", "Figma", "Power BI", "Tableau",
    )
}
SKILL_ALIASES.update({
    "C++": ("C++", "C ++", "CPP"), "C#": ("C#", "C #", "CSharp"),
    "Go": ("Golang", "Go language"),
    "JavaScript": ("JavaScript", "Javascript", "JS"),
    "TypeScript": ("TypeScript", "TS"),
    "Scikit-learn": ("Scikit-learn", "scikit learn", "sklearn"),
    "React": ("React", "ReactJS", "React.js"),
    "Next.js": ("Next.js", "NextJS", "Next JS"),
    "Node.js": ("Node.js", "NodeJS", "Node JS"),
    "CI/CD": ("CI/CD", "CI / CD", "continuous integration", "continuous delivery"),
    "AWS": ("AWS", "Amazon Web Services"),
    "OOP": ("OOP", "object oriented programming", "object-oriented programming", "lập trình hướng đối tượng"),
    "Machine Learning": ("Machine Learning", "học máy", "機械学習"),
    "Deep Learning": ("Deep Learning", "học sâu", "深層学習"),
    "Data Structures": ("Data Structures", "cấu trúc dữ liệu"),
    "Algorithms": ("Algorithms", "thuật toán", "giải thuật"),
    "Database Design": ("Database Design", "thiết kế cơ sở dữ liệu", "thiết kế CSDL"),
    "Operating Systems": ("Operating Systems", "Operating System", "hệ điều hành"),
    "Computer Networks": ("Computer Networks", "Computer Network", "mạng máy tính"),
    "Cloud Computing": ("Cloud Computing", "điện toán đám mây"),
    "Data Analysis": ("Data Analysis", "phân tích dữ liệu", "データ分析"),
    "NLP": ("NLP", "natural language processing", "xử lý ngôn ngữ tự nhiên"),
    "Computer Vision": ("Computer Vision", "thị giác máy tính"),
    "Large Language Models": ("Large Language Models", "large language model", "LLM", "LLMs"),
    "RAG": ("RAG", "retrieval augmented generation", "retrieval-augmented generation"),
    "Unit Testing": ("Unit Testing", "unit tests", "kiểm thử đơn vị"),
    "Teamwork": ("Teamwork", "làm việc nhóm"),
})
TECH_SKILL_KEYWORDS = list(SKILL_ALIASES)
# Retained as a public name for older callers; no inferred language/tool skills.
COURSE_NAME_TO_SKILLS: Dict[str, List[str]] = {}


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).replace("\x00", " ")
    return re.sub(r"[ \t]+", " ", text).strip()


def _readable(text: str) -> bool:
    return sum(ch.isalnum() for ch in text) >= 35 and text.count("\ufffd") < max(3, len(text) // 30)


def _ocr_page(file_bytes: bytes, index: int) -> str:
    """Render one page in RAM; send PNG via stdin, never write the CV to disk."""
    import subprocess
    try:
        import pypdfium2 as pdfium
    except ImportError as exc:
        raise DocumentExtractionError("OCR_UNAVAILABLE", "Máy xử lý chưa có bộ đọc PDF scan. Vui lòng thử lại sau.", 503) from exc
    command = os.getenv("TESSERACT_CMD") or shutil.which("tesseract")
    if not command:
        candidate = Path(os.getenv("ProgramFiles", "C:/Program Files")) / "Tesseract-OCR/tesseract.exe"
        if candidate.is_file():
            command = str(candidate)
    if not command:
        raise DocumentExtractionError("OCR_UNAVAILABLE", "PDF là bản scan nhưng OCR chưa sẵn sàng. Hãy tải PDF có thể chọn văn bản hoặc thử lại sau.", 503)
    with OCR_LOCK:
        try:
            with pdfium.PdfDocument(file_bytes) as document:
                page = document[index]
                width, height = page.get_size()
                scale = min(2.5, (10_000_000 / max(width * height, 1)) ** 0.5)
                bitmap = page.render(scale=scale)
                image = bitmap.to_pil()
                png = io.BytesIO()
                image.save(png, format="PNG")
                image.close()
                bitmap.close()
                page.close()
            options = [command, "stdin", "stdout", "-l", os.getenv("OCR_LANGUAGES", "vie+eng"), "--psm", "3"]
            tessdata = os.getenv("OCR_TESSDATA_DIR")
            if not tessdata and os.name == "nt":
                local_data = Path(os.getenv("LOCALAPPDATA", "")) / "MajorMatch/ocr/tessdata"
                if local_data.is_dir():
                    tessdata = str(local_data)
            if tessdata:
                options.extend(["--tessdata-dir", tessdata])
            result = subprocess.run(options, input=png.getvalue(), capture_output=True, timeout=OCR_TIMEOUT, check=False)
            if result.returncode:
                raise DocumentExtractionError("OCR_UNAVAILABLE", "Không chạy được OCR hoặc thiếu bộ ngôn ngữ. Vui lòng thử lại sau.", 503)
            return result.stdout.decode("utf-8", errors="replace")
        except subprocess.TimeoutExpired as exc:
            raise DocumentExtractionError("OCR_TIMEOUT", "OCR quá thời gian xử lý. Hãy giảm số trang hoặc tải bản scan rõ hơn.", 504) from exc


class PDFParserEngine:
    @staticmethod
    def extract_document(file_bytes: bytes) -> Tuple[str, str]:
        try:
            reader = pypdf.PdfReader(io.BytesIO(file_bytes))
            if reader.is_encrypted and not reader.decrypt(""):
                raise DocumentExtractionError("PDF_ENCRYPTED", "PDF có mật khẩu. Hãy mở khóa tệp trước khi tải lên.")
            count = len(reader.pages)
        except DocumentExtractionError:
            raise
        except Exception as exc:
            raise DocumentExtractionError("INVALID_PDF", "Không đọc được cấu trúc PDF. Tệp có thể hỏng; hãy xuất lại PDF.") from exc
        if not 0 < count <= MAX_PAGES:
            raise DocumentExtractionError("PDF_PAGE_LIMIT", f"Vui lòng tải PDF từ 1 đến {MAX_PAGES} trang.")
        deadline = time.monotonic() + 80
        texts: List[str] = []
        ocr_pages = 0
        try:
            plumber = pdfplumber.open(io.BytesIO(file_bytes))
        except Exception:
            plumber = None
        try:
            for index, page in enumerate(reader.pages):
                if time.monotonic() > deadline:
                    raise DocumentExtractionError("OCR_TIMEOUT", "Tài liệu quá thời gian đọc. Hãy chia nhỏ PDF và thử lại.", 504)
                candidates: List[str] = []
                try:
                    candidates.append(page.extract_text() or "")
                except Exception:
                    logger.info("PDF text layer unavailable on page %d", index + 1)
                if plumber is not None:
                    try:
                        candidates.append(plumber.pages[index].extract_text(x_tolerance=2, y_tolerance=3) or "")
                    except Exception:
                        logger.info("Secondary PDF text extraction unavailable on page %d", index + 1)
                text = max(candidates, key=lambda value: sum(ch.isalnum() for ch in value), default="")
                if not _readable(text):
                    text = _ocr_page(file_bytes, index)
                    ocr_pages += 1
                texts.append(normalize_text(text))
        finally:
            if plumber is not None:
                plumber.close()
        raw_text = "\n\n".join(texts).strip()
        if not _readable(raw_text):
            raise DocumentExtractionError("NO_READABLE_TEXT", "Không đọc được nội dung đủ rõ từ PDF. Hãy tải bản scan rõ hơn hoặc PDF có văn bản.")
        method = "ocr" if ocr_pages == count else ("mixed" if ocr_pages else "pdf_text")
        return raw_text, method

    @staticmethod
    def extract_raw_text(file_bytes: bytes) -> str:
        return PDFParserEngine.extract_document(file_bytes)[0]

    @staticmethod
    def sanitize_pii(raw_text: str) -> str:
        text = re.sub(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", "[EMAIL_REDACTED]", raw_text)
        text = re.sub(r"(?<!\w)(?:\+?84[ .-]?|0)(?:\d[ .-]?){8,10}(?!\w)", "[PHONE_REDACTED]", text)
        text = re.sub(r"\b\d{9,12}\b", "[ID_REDACTED]", text)
        text = re.sub(r"(?im)^(?:họ\s*(?:và\s*)?tên|full\s*name|student\s*name|mssv|mã\s*sinh\s*viên|student\s*id|ngày\s*sinh|date\s*of\s*birth|địa\s*chỉ|address)\s*[:：].*$", "[PERSONAL_FIELD_REDACTED]", text)
        return text

    @classmethod
    def parse_courses(cls, text: str) -> List[CourseParsedItem]:
        pattern = re.compile(
            r"^\s*(?:\d+[.)]?\s+)?([A-Z]{2,6}\s?\d{3,5})\s+(.{3,110}?)\s+([1-6])\s+"
            r"(?:(?:10|[0-9])(?:[.,]\d{1,2})?\s+)?(A\+?|B\+?|C\+?|D\+?|F)"
            r"(?:\s+([0-4](?:[.,]\d{1,2})?))?\s*$", re.I,
        )
        courses: List[CourseParsedItem] = []
        seen = set()
        for line in text.splitlines():
            match = pattern.match(line)
            if not match:
                continue
            code, name, credits, letter, point = match.groups()
            code = code.replace(" ", "").upper()
            grade = float(point.replace(",", ".")) if point else GRADE_LETTER_TO_POINT[letter.upper()]
            if code in seen or not 0 <= grade <= 4:
                continue
            seen.add(code)
            courses.append(CourseParsedItem(course_code=code, course_name=name.strip(), credits=int(credits), grade_letter=letter.upper(), grade_point=grade))
        return courses

    @staticmethod
    def extract_gpa(text: str, courses: List[CourseParsedItem]) -> Optional[float]:
        pattern = r"(?i)(?:\b(?:gpa|cgpa|cpa)\b|điểm\s*trung\s*bình(?:\s*tích\s*lũy)?|đtb)(?:\s*\([^\n)]{0,20}\))?\s*[:=]?\s*(\d+(?:[.,]\d{1,2})?)(?:\s*(?:/|out of|trên|thang)\s*(\d+(?:[.,]\d+)?))?"
        for match in re.finditer(pattern, text):
            value = float(match.group(1).replace(",", "."))
            scale = float(match.group(2).replace(",", ".")) if match.group(2) else None
            context = text[match.start():match.end()]
            labeled_scale = re.search(r"\(\s*(?:thang\s*)?(10|4)(?:[.,]0)?\s*\)", context)
            if labeled_scale:
                scale = float(labeled_scale.group(1))
            if 0 <= value <= 4 and scale in (None, 4.0):
                return round(value, 2)
        if courses:
            return round(sum(course.credits * course.grade_point for course in courses) / sum(course.credits for course in courses), 2)
        return None

    @staticmethod
    def detect_skills(text: str, courses: List[CourseParsedItem]) -> List[str]:
        # A failed course is not evidence that its named skill has been acquired.
        failed_codes = [course.course_code for course in courses if course.grade_point == 0]
        if failed_codes:
            text = "\n".join(line for line in text.splitlines() if not any(
                re.match(r"^\s*(?:\d+[.)]?\s+)?" + re.escape(code) + r"\b", line, re.I)
                for code in failed_codes))
        # Match punctuation languages (C++, C#, Node.js) without substring collisions.
        skills = set()
        for canonical, aliases in SKILL_ALIASES.items():
            for alias in aliases:
                matches = re.finditer(r"(?<![\w+#.])" + re.escape(alias) + r"(?![\w+#])", text, re.I)
                for match in matches:
                    prefix = re.split(r"[\n,;]", text[max(0, match.start() - 90):match.start()])[-1]
                    if re.search(r"(?i)(?:no experience|not familiar|do not know|want to learn|plan to learn|chưa (?:biết|có kinh nghiệm|sử dụng)|muốn học|sẽ học)", prefix):
                        continue
                    skills.add(canonical)
                    break
        return sorted(skills)

    @classmethod
    def classify_document(cls, clean_text: str, courses: List[CourseParsedItem], regex_skills: List[str]) -> Tuple[bool, str, List[str], Optional[str]]:
        """Compatibility entry point: classification uses document evidence, not generated facts."""
        has_cv_title = bool(re.search(r"(?i)\b(?:cv|resume|résumé|curriculum vitae)\b|履歴書|職務経歴書", clean_text[:1500]))
        if not has_cv_title and re.search(r"(?i)\b(?:invoice|syllabus|lecture|exam paper)\b|giáo trình|bài giảng|đề thi|hóa đơn", clean_text[:1500]):
            raise DocumentExtractionError("UNRELATED_DOCUMENT", "Tệp là tài liệu bài giảng, đề thi hoặc hóa đơn, không phải hồ sơ cá nhân.")
        if courses:
            return True, "transcript", regex_skills, "Đã đọc các học phần và điểm số có trong tài liệu."
        indicators = (
            r"\b(?:curriculum vitae|resume|résumé|cv)\b", r"\b(?:skills|kỹ năng|スキル)\b",
            r"\b(?:experience|kinh nghiệm)\b", r"\b(?:education|học vấn|đào tạo)\b",
            r"\b(?:projects?|dự án)\b", r"\b(?:certifications?|chứng chỉ)\b",
            r"履歴書|職務経歴書|職歴|学歴|資格",
        )
        matches = sum(bool(re.search(pattern, clean_text, re.I)) for pattern in indicators)
        # CV layouts and languages vary. One recognizable CV heading/section or
        # independently detected skill is enough; GPA/course rows are optional.
        if matches >= 1 or regex_skills:
            return True, "cv", regex_skills, "Chỉ trích xuất kỹ năng và thông tin học tập được ghi trong CV."
        # The upload surface is explicitly for a learner's CV/transcript. If a
        # readable PDF has an unfamiliar CV layout, preserve it as sparse CV
        # evidence instead of rejecting it for lacking GPA/section keywords.
        return True, "cv", regex_skills, "Đã đọc PDF; trường không xuất hiện trong tài liệu được giữ là chưa có dữ liệu."


def parse_transcript_document(file_bytes: bytes) -> TranscriptParsingResponse:
    started = time.perf_counter()
    raw_text, method = PDFParserEngine.extract_document(file_bytes)
    clean_text = PDFParserEngine.sanitize_pii(raw_text)
    courses = PDFParserEngine.parse_courses(clean_text)
    skills = PDFParserEngine.detect_skills(clean_text, courses)
    valid, document_type, skills, summary = PDFParserEngine.classify_document(clean_text, courses, skills)
    gpa = PDFParserEngine.extract_gpa(clean_text, courses)
    credit_match = re.search(r"(?i)(?:total\s*(?:earned\s*)?credits|credits\s*earned|tổng\s*(?:số\s*)?tín\s*chỉ|tín\s*chỉ\s*tích\s*lũy)\s*[:=]?\s*(\d{1,3})(?!\d)", clean_text)
    credits = int(credit_match.group(1)) if credit_match else sum(course.credits for course in courses)
    missing = []
    warnings = []
    if gpa is None:
        missing.append("cumulative_gpa")
        warnings.append("Không tìm thấy GPA thang 4 trong hồ sơ; hệ thống không tự gán điểm.")
    if not courses:
        missing.append("courses")
    if not courses and not credit_match:
        missing.append("total_credits")
    if not skills:
        missing.append("detected_skills")
        warnings.append("Chưa nhận diện được kỹ năng trong tài liệu; danh sách kỹ năng để trống và có thể bổ sung sau.")
    if not courses and gpa is None and not credit_match:
        warnings.append("Tài liệu không có dữ liệu học tập; GPA để trống, số tín chỉ và môn học được tính là 0.")
    if method != "pdf_text":
        warnings.append("Tài liệu đã được đọc bằng OCR. Vui lòng kiểm tra lại kỹ năng và điểm số đã trích xuất.")
    del raw_text, clean_text
    gc.collect()
    profile = ProfileData(cumulative_gpa=gpa, total_credits=credits, courses=courses, detected_skills=skills,
        is_valid_profile=valid, document_type=document_type, summary=summary,
        extraction_method=method, missing_fields=missing, warnings=warnings)
    return TranscriptParsingResponse(request_id=str(uuid.uuid4()), status="success",
        parsing_duration_ms=round((time.perf_counter() - started) * 1000, 2), profile_data=profile,
        document_type=document_type, is_valid_profile=valid)
