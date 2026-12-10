"""Build/update the human review ledger for collected VKU source documents."""

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List


BACKEND_DIR = Path(__file__).resolve().parents[1]
SOURCE_DIR = BACKEND_DIR / "data_sources" / "vku-curricula"
DEFAULT_OUTPUT = SOURCE_DIR / "review" / "SOURCE_REVIEW.csv"
FIELDS = [
    "source_key",
    "source_kind",
    "program_slug",
    "cohort_year",
    "source_title",
    "source_url",
    "source_page",
    "source_folder_id",
    "source_folder_path",
    "source_format",
    "source_path",
    "source_sha256",
    "extracted_path",
    "extracted_sha256",
    "record_count",
    "extraction_status",
    "provenance_review_status",
    "content_review_status",
    "reviewed_by",
    "reviewed_at",
    "notes",
]


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _existing_reviews(path: Path) -> Dict[str, Dict[str, str]]:
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return {row.get("source_key", ""): row for row in csv.DictReader(handle) if row.get("source_key")}


def _make_row(source: dict, extraction: dict, source_kind: str, source_key: str, old: dict) -> dict:
    return {
        "source_key": source_key,
        "source_kind": source_kind,
        "program_slug": source.get("program_slug", ""),
        "cohort_year": str(source.get("cohort_year", "")),
        "source_title": source.get("source_title") or source.get("file_name") or Path(source.get("local_file", "")).name,
        "source_url": source.get("source_url") or source.get("download_url", ""),
        "source_page": source.get("source_page") or source.get("catalog_page", ""),
        "source_folder_id": source.get("folder_id", ""),
        "source_folder_path": source.get("folder_path", ""),
        "source_format": source.get("file_format") or Path(source.get("local_file", "")).suffix.lstrip(".").casefold(),
        "source_path": source.get("local_file", ""),
        "source_sha256": source.get("sha256") or source.get("source_sha256", ""),
        "extracted_path": extraction.get("output_path", ""),
        "extracted_sha256": extraction.get("output_sha256", ""),
        "record_count": str(extraction.get("record_count", "")),
        "extraction_status": extraction.get("status", "not_extracted"),
        "provenance_review_status": old.get("provenance_review_status", "pending"),
        "content_review_status": old.get("content_review_status", "pending"),
        "reviewed_by": old.get("reviewed_by", ""),
        "reviewed_at": old.get("reviewed_at", ""),
        "notes": old.get("notes", ""),
    }


def _rows(existing: Dict[str, Dict[str, str]]) -> List[dict]:
    pdf_sources = _read_json(SOURCE_DIR / "SOURCE_MANIFEST.json")
    pdf_extractions = _read_json(SOURCE_DIR / "EXTRACTION_MANIFEST.json")
    pdf_extractions_by_hash = {item.get("source_sha256", ""): item for item in pdf_extractions}

    drive_sources = _read_json(SOURCE_DIR / "DRIVE_SOURCE_MANIFEST.json")
    drive_manifest = _read_json(SOURCE_DIR / "DRIVE_EXTRACTION_MANIFEST.json")
    drive_extractions_by_id = {
        item.get("source_file_id", ""): item for item in drive_manifest.get("records", [])
    }

    rows = []
    for source in pdf_sources:
        source_hash = source.get("sha256", "")
        key = f"catalog:{source_hash}"
        rows.append(_make_row(
            source,
            pdf_extractions_by_hash.get(source_hash, {}),
            "catalog_pdf",
            key,
            existing.get(key, {}),
        ))
    for source in drive_sources:
        file_id = source.get("file_id", "")
        key = f"drive:{file_id}"
        rows.append(_make_row(
            source,
            drive_extractions_by_id.get(file_id, {}),
            "drive_document",
            key,
            existing.get(key, {}),
        ))
    return sorted(rows, key=lambda row: (row["program_slug"], row["cohort_year"], row["source_title"].casefold()))


def write_manifest(path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = _rows(_existing_reviews(path))
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    count = write_manifest(args.output)
    print(f"Wrote {count} VKU source review rows to {args.output}.")
    print("Review statuses default to pending; indexing requires both review statuses to be approved.")


if __name__ == "__main__":
    main()
