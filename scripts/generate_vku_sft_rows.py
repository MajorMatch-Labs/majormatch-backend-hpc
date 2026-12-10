"""Create deterministic, source-bound SFT examples from VKU DOCX table rows."""

import argparse
import hashlib
import json
import re
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Dict, List


BACKEND_DIR = Path(__file__).resolve().parents[1]
SOURCE_DIR = BACKEND_DIR / "data_sources" / "vku-curricula"
DEFAULT_OUTPUT = SOURCE_DIR / "training" / "local" / "generated_rows.jsonl"
COURSE_CODE_RE = re.compile(r"^[A-Z]{2,5}\s?\d{3,5}$", re.IGNORECASE)
MAX_ROW_CHARS = 700


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _path_from_backend(value: str) -> Path:
    return BACKEND_DIR / value


def _candidate_groups() -> Dict[str, List[dict]]:
    drive_sources = json.loads((SOURCE_DIR / "DRIVE_SOURCE_MANIFEST.json").read_text(encoding="utf-8"))
    drive_by_id = {item["file_id"]: item for item in drive_sources}
    extraction_manifest = json.loads((SOURCE_DIR / "DRIVE_EXTRACTION_MANIFEST.json").read_text(encoding="utf-8"))
    groups: Dict[str, List[dict]] = {}
    seen_questions = set()

    for extraction in extraction_manifest.get("records", []):
        if extraction.get("format") != "docx" or extraction.get("status") != "extracted" or extraction.get("errors"):
            continue
        if extraction.get("program_slug") == "COURSE_EQUIVALENCIES":
            continue
        source_id = extraction.get("source_file_id", "")
        source = drive_by_id.get(source_id)
        if not source:
            continue
        raw_path = _path_from_backend(source.get("local_file", ""))
        extracted_path = _path_from_backend(extraction.get("output_path", ""))
        if not raw_path.is_file() or not extracted_path.is_file():
            continue
        if _sha256(raw_path) != extraction.get("source_sha256") or _sha256(extracted_path) != extraction.get("output_sha256"):
            raise ValueError(f"Source or extraction hash mismatch for {source_id}; regenerate before training.")

        source_key = f"drive:{source_id}"
        with extracted_path.open("r", encoding="utf-8-sig") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                record = json.loads(line)
                if record.get("record_type") != "table_row":
                    continue
                evidence = str(record.get("text") or "").strip()
                locator = str(record.get("source_locator") or "").strip()
                cells = [str(value).strip() for value in record.get("cells", [])]
                if not locator or len(evidence) < 20 or len(evidence) > MAX_ROW_CHARS:
                    continue
                if not any(character.isalpha() for character in evidence):
                    continue
                # Use only table rows whose structure clearly identifies a course code and title.
                # This avoids teaching the model with unrelated administrative/learning-outcome rows.
                if len(cells) < 3 or not COURSE_CODE_RE.fullmatch(cells[1]) or len(cells[2]) < 2:
                    continue
                row_identity = f"{source_key}|{locator}|{line_number}"
                example_id = hashlib.sha256(row_identity.encode("utf-8")).hexdigest()
                source_title = extraction.get("source_title", "").strip()
                source_url = extraction.get("source_url", "").strip()
                program_slug = extraction.get("program_slug", "").strip()
                try:
                    cohort_year = int(extraction.get("cohort_year"))
                except (TypeError, ValueError):
                    continue
                course_code, course_title = cells[1], cells[2]
                questions = (
                    ("title_by_code", f"Theo tài liệu {source_title}, học phần mã {course_code} có tên gì?", f"Học phần {course_code} có tên là {course_title}."),
                    ("code_by_title", f"Theo tài liệu {source_title}, học phần {course_title} có mã nào?", f"Học phần {course_title} có mã {course_code}."),
                )
                # Group every track of the same program/cohort together to prevent near-duplicate
                # curriculum files from leaking across train/validation/test.
                split_group = f"{program_slug}:{cohort_year}"
                for question_kind, question, answer_text in questions:
                    dedupe_key = (program_slug, cohort_year, question, answer_text)
                    if dedupe_key in seen_questions:
                        continue
                    seen_questions.add(dedupe_key)
                    question_id = hashlib.sha256(f"{example_id}:{question_kind}".encode("utf-8")).hexdigest()
                    answer = f"{answer_text}\nDòng nguồn: {evidence}\n[Nguồn: {source_title}, {locator}]"
                    groups.setdefault(source_key, []).append({
                        "example_id": question_id,
                        "example_type": "source_row_extraction",
                        "review_status": "auto_verified",
                        "validation_method": "verbatim_docx_course_row_v1",
                        "validated_by": "deterministic-source-row-generator",
                        "validated_at": date.today().isoformat(),
                        "split_group": split_group,
                        "question": question,
                        "answer": answer,
                        "source_key": source_key,
                        "source_locator": locator,
                        "evidence_text": evidence,
                        "expected_course_code": course_code,
                        "expected_course_title": course_title,
                        "program_slug": program_slug,
                        "cohort_year": cohort_year,
                        "source_title": source_title,
                        "source_url": source_url,
                    })

    for rows in groups.values():
        rows.sort(key=lambda row: row["example_id"])
    return groups


def generate(max_examples: int, output: Path) -> dict:
    if max_examples < 1:
        raise ValueError("max_examples must be positive.")
    groups = _candidate_groups()
    source_keys = sorted(groups)
    generated = []
    offsets = Counter()
    while len(generated) < max_examples:
        added = False
        for source_key in source_keys:
            index = offsets[source_key]
            if index >= len(groups[source_key]):
                continue
            generated.append(groups[source_key][index])
            offsets[source_key] += 1
            added = True
            if len(generated) >= max_examples:
                break
        if not added:
            break

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="\n") as handle:
        for example in generated:
            handle.write(json.dumps(example, ensure_ascii=False) + "\n")

    counts = Counter(row["program_slug"] for row in generated)
    cohorts = Counter(str(row["cohort_year"]) for row in generated)
    source_counts = Counter(row["source_key"] for row in generated)
    return {
        "output": str(output),
        "examples": len(generated),
        "source_documents": len(source_counts),
        "program_counts": dict(sorted(counts.items())),
        "cohort_counts": dict(sorted(cohorts.items())),
        "rows_per_source_min": min(source_counts.values()) if source_counts else 0,
        "rows_per_source_max": max(source_counts.values()) if source_counts else 0,
        "validation_method": "course code/title Q&A derived only from exact structured DOCX rows; no LLM-generated labels; OCR excluded",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-examples", type=int, default=1200)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    summary = generate(args.max_examples, args.output)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
