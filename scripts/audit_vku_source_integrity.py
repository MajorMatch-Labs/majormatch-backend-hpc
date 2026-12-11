"""Audit local VKU source and extraction hashes without changing review status."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse


BACKEND_DIR = Path(__file__).resolve().parents[1]
SOURCE_DIR = BACKEND_DIR / "data_sources" / "vku-curricula"
DEFAULT_MANIFEST = SOURCE_DIR / "review" / "SOURCE_REVIEW.csv"


def _resolve(value: str) -> Path:
    value = value.strip()
    path = Path(value)
    if path.is_absolute():
        return path
    normalized = value.replace("\\", "/")
    if normalized.startswith("data_sources/"):
        return BACKEND_DIR / Path(normalized)
    return SOURCE_DIR / Path(normalized)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit(manifest: Path) -> dict:
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))

    raw_mismatches = []
    raw_missing = []
    extraction_mismatches = []
    extraction_missing = []
    extraction_unavailable = []
    for row in rows:
        key = row.get("source_key", "")
        source_path = _resolve(row.get("source_path", ""))
        if not source_path.is_file():
            raw_missing.append(key)
        elif _sha256(source_path).casefold() != row.get("source_sha256", "").casefold():
            raw_mismatches.append(key)

        extraction_path_value = row.get("extracted_path", "").strip()
        extraction_hash = row.get("extracted_sha256", "").strip()
        if not extraction_path_value or not extraction_hash:
            extraction_unavailable.append(key)
            continue
        extraction_path = _resolve(extraction_path_value)
        if not extraction_path.is_file():
            extraction_missing.append(key)
        elif _sha256(extraction_path).casefold() != extraction_hash.casefold():
            extraction_mismatches.append(key)

    return {
        "source_count": len(rows),
        "source_domains": dict(sorted(Counter(
            urlparse(row.get("source_url", "")).hostname or ""
            for row in rows
        ).items())),
        "extraction_status_counts": dict(sorted(Counter(
            row.get("extraction_status", "") for row in rows
        ).items())),
        "provenance_review_status_counts": dict(sorted(Counter(
            row.get("provenance_review_status", "") for row in rows
        ).items())),
        "content_review_status_counts": dict(sorted(Counter(
            row.get("content_review_status", "") for row in rows
        ).items())),
        "raw_hash_mismatches": raw_mismatches,
        "raw_files_missing": raw_missing,
        "extraction_hash_mismatches": extraction_mismatches,
        "extraction_files_missing": extraction_missing,
        "extraction_unavailable": extraction_unavailable,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, help="Optional path for a JSON audit report.")
    args = parser.parse_args()
    result = audit(args.manifest)
    serialized = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized, encoding="utf-8")
    print(serialized, end="")
    failures = any(result[key] for key in (
        "raw_hash_mismatches",
        "raw_files_missing",
        "extraction_hash_mismatches",
        "extraction_files_missing",
    ))
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
