"""Check text-layer coverage of downloaded VKU curriculum PDFs."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

from pypdf import PdfReader


ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "data_sources" / "vku-curricula"
MANIFEST_JSON = SOURCE_DIR / "SOURCE_MANIFEST.json"
MANIFEST_CSV = SOURCE_DIR / "SOURCE_MANIFEST.csv"
FIELDS = (
    "program_slug",
    "program_id",
    "program_name",
    "cohort_year",
    "catalog_page",
    "catalog_row",
    "document_label",
    "catalog_href",
    "source_url",
    "resolution_note",
    "local_file",
    "bytes",
    "sha256",
    "pdf_pages",
    "extractable_pages",
    "extractable_chars",
    "retrieved_at_utc",
    "status",
)


def main() -> int:
    entries = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))
    issues: list[str] = []
    for entry in entries:
        if not str(entry["status"]).startswith("downloaded"):
            entry.pop("first_page_text", None)
            continue
        path = ROOT / entry["local_file"]
        try:
            reader = PdfReader(str(path), strict=False)
            text_pages = 0
            text_chars = 0
            for page in reader.pages:
                text = page.extract_text() or ""
                if text.strip():
                    text_pages += 1
                    text_chars += len(text.strip())
            entry["pdf_pages"] = len(reader.pages)
            entry["extractable_pages"] = text_pages
            entry["extractable_chars"] = text_chars
            entry.pop("first_page_text", None)
            entry["status"] = "downloaded" if text_pages else "downloaded_ocr_required"
        except Exception as exc:
            entry["extractable_pages"] = ""
            entry["extractable_chars"] = ""
            entry.pop("first_page_text", None)
            entry["status"] = "downloaded_needs_pdf_review"
            issues.append(f"{entry['source_url']}: {type(exc).__name__}: {exc}")

    MANIFEST_JSON.write_text(json.dumps(entries, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with MANIFEST_CSV.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(entries)

    statuses = Counter(entry["status"] for entry in entries)
    print(f"documents={len(entries)} status={dict(statuses)}")
    print(f"pdf_pages={sum(int(entry.get('pdf_pages') or 0) for entry in entries)}")
    print(f"extractable_pages={sum(int(entry.get('extractable_pages') or 0) for entry in entries)}")
    print("ocr_required_or_review:")
    for entry in entries:
        if entry["status"] in {"downloaded_ocr_required", "downloaded_needs_pdf_review", "download_error"}:
            print(f"  {entry['program_slug']} {entry['cohort_year']} {entry['status']} {entry['source_url']}")
    for issue in issues:
        print(f"ERROR {issue}")
    return 1 if issues else 0


if __name__ == "__main__":
    raise SystemExit(main())
