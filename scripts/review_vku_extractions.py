"""Compare all available VKU extracts to their original files without granting approval."""

import csv
import json
from collections import Counter
from pathlib import Path
from unicodedata import normalize

from pypdf import PdfReader

from audit_vku_source_integrity import DEFAULT_MANIFEST, _resolve, audit
from extract_vku_drive_documents import docx_records


def clean(text: str) -> str:
    return " ".join(normalize("NFC", text).split())


def review() -> dict:
    integrity = audit(DEFAULT_MANIFEST)
    invalid = {
        source for field in ("raw_hash_mismatches", "raw_files_missing", "extraction_hash_mismatches",
                             "extraction_files_missing", "extraction_unavailable")
        for source in integrity[field]
    }
    with DEFAULT_MANIFEST.open(encoding="utf-8-sig", newline="") as handle:
        manifest = list(csv.DictReader(handle))
    results = []
    for row in manifest:
        key = row["source_key"]
        result = {field: row[field] for field in (
            "source_key", "source_title", "program_slug", "cohort_year", "source_url",
        )}
        results.append(result)
        if key in invalid:
            result["status"] = "missing_or_unverified_extract"
            continue
        raw = _resolve(row["source_path"])
        extracted = _resolve(row["extracted_path"])
        with extracted.open(encoding="utf-8-sig") as handle:
            records = [json.loads(line) for line in handle if line.strip()]
        if any(
            str(record.get("cohort_year")) != row["cohort_year"]
            or record.get("program_slug") != row["program_slug"]
            for record in records
        ):
            result["status"] = "scope_mismatch"
            continue
        if raw.suffix.lower() == ".docx":
            original = list(docx_records(raw))
            saved = [{k: record[k] for k in ("record_type", "source_locator", "text", "cells") if k in record}
                     for record in records]
            result.update(
                status="docx_extract_matches" if saved == original else "docx_extract_differs",
                source_records=len(original),
                extracted_records=len(saved),
            )
            continue
        reader = PdfReader(raw)
        result.update(source_pages=len(reader.pages), extracted_pages=len(records))
        if [record["page"] for record in records] != list(range(1, len(reader.pages) + 1)):
            result["status"] = "pdf_page_coverage_mismatch"
            continue
        needs_ocr_review = []
        text_differs = []
        for record in records:
            page = record["page"]
            if record["extraction_method"] != "pdf_text" or not record["text"].strip():
                needs_ocr_review.append(page)
                continue
            if clean(reader.pages[page - 1].extract_text() or "") != clean(record["text"]):
                text_differs.append(page)
        result.update(
            status="pdf_ocr_or_text_review" if needs_ocr_review or text_differs else "pdf_text_matches",
            ocr_or_blank_pages=needs_ocr_review,
            differing_text_pages=text_differs,
        )
    return {
        "integrity": integrity,
        "summary": dict(Counter(r["status"] for r in results)),
        "results": results,
    }


if __name__ == "__main__":
    report = review()
    output = Path(__file__).resolve().parents[1] / "artifacts" / "vku-review" / "corpus-audit.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False))
    print(output)
