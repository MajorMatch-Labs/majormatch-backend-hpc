"""Import reviewed VKU curriculum CSV or source-linked Word tables into ChromaDB."""

import argparse
import csv
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List
from urllib.parse import urlparse

import chromadb

from index_vku_documents import _manifest_path, _read_review_rows, _sha256

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ollama_embeddings import OLLAMA_EMBEDDING_MODEL, embed_texts
from vku_course_tables import COURSE_CODE, course_table_columns


COLLECTION_NAME = "vku_official_curricula_v1"
DOCX_TABLE_VERSION = 2
REQUIRED_COLUMNS = {
    "cohort_year", "program_id", "program_name", "course_code", "course_name",
    "credits", "prerequisites", "skills", "source_url", "source_title", "page",
}
OFFICIAL_HOST = "daotao.vku.udn.vn"


def read_reviewed_docx(row: dict, program_id: str | None = None) -> List[Dict[str, Any]]:
    if (row["provenance_review_status"] != "approved" or row["content_review_status"] != "approved"
            or not row["reviewed_by"] or not row["reviewed_at"]):
        raise ValueError("Source needs provenance and content review.")
    raw = _manifest_path(row["source_path"])
    extracted = _manifest_path(row["extracted_path"])
    if raw.suffix.lower() not in {".docx", ".doc"} or _sha256(raw) != row["source_sha256"] or _sha256(extracted) != row["extracted_sha256"]:
        raise ValueError("Source format or checksum differs from the review manifest.")
    uri = urlparse(row["source_url"])
    if uri.scheme != "https" or uri.hostname not in {OFFICIAL_HOST, "drive.google.com"}:
        raise ValueError("Unsupported VKU source URL.")
    cohort = int(row["cohort_year"])
    program_id = program_id or row["source_key"]
    document_title = row["source_title"]
    tables: Dict[str, list[str]] = {}
    previous_table = ""
    previous_cells: list[str] = []
    result: Dict[str, Dict[str, Any]] = {}
    conflicts = set()
    for line in extracted.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        if str(item.get("cohort_year")) != row["cohort_year"] or item.get("program_slug") != row["program_slug"]:
            raise ValueError(f"Source scope mismatch in {document_title}.")
        cells = item.get("cells", [])
        locator = item["source_locator"]
        table = locator.partition(".row.")[0]
        labels = course_table_columns(cells, previous_cells) if previous_table == table else None
        previous_cells, previous_table = cells, table
        if labels:
            tables[table] = labels
            continue
        labels = tables.get(table)
        if not labels or len(cells) != len(labels):
            continue
        fields = {label.casefold(): value.strip() for label, value in zip(labels, cells) if label}
        code, name = fields["mã hp"].upper(), fields["học phần"]
        credits = fields.get("tổng") or fields.get("tổng số") or ""
        if not COURSE_CODE.fullmatch(code) or not name or not credits.isdecimal() or not 1 <= int(credits) <= 20:
            continue
        prerequisites = fields.get("tiên quyết", "")
        context = "\n".join(f"{label}: {value or '(ô trống)'}" for label, value in zip(labels, cells) if label)
        metadata = {
            "cohort_year": cohort, "program_id": program_id, "program_name": document_title,
            "program_slug": row["program_slug"], "course_code": code, "course_name": name,
            "credits": int(credits), "prerequisites": prerequisites, "skills": "",
            "source_url": (f"https://drive.google.com/file/d/{row['source_key'].removeprefix('drive:')}/view"
                           if uri.hostname == "drive.google.com" else row["source_url"]),
            "source_title": document_title, "source_locator": locator,
            "source_sha256": row["source_sha256"], "source_key": row["source_key"],
            "prerequisite_column_present": "tiên quyết" in fields,
            "table_version": DOCX_TABLE_VERSION,
        }
        if code in result:
            previous = result[code]["metadata"]
            if any(previous[field] != metadata[field] for field in ("course_name", "credits", "prerequisites")):
                conflicts.add(code)
            continue
        result[code] = {"id": f"{cohort}:{program_id}:{code}", "document": context, "metadata": metadata}
    if conflicts:
        print(f"Excluded conflicting course codes in {document_title}: {', '.join(sorted(conflicts))}", file=sys.stderr)
    return [record for code, record in result.items() if code not in conflicts]


def read_records(csv_path: Path) -> List[Dict[str, Any]]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = REQUIRED_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"CSV thiếu cột bắt buộc: {', '.join(sorted(missing))}")

        records = []
        seen = set()
        for line_number, row in enumerate(reader, start=2):
            normalized = {key: (value or "").strip() for key, value in row.items()}
            if not any(normalized.values()):
                continue
            try:
                cohort_year = int(normalized["cohort_year"])
                credits = int(normalized["credits"])
                page = int(normalized["page"])
            except ValueError as exc:
                raise ValueError(f"Dòng {line_number}: khóa, tín chỉ và số trang phải là số nguyên.") from exc
            if not 2000 <= cohort_year <= 2099 or not 1 <= credits <= 6 or page < 1:
                raise ValueError(f"Dòng {line_number}: khóa/tín chỉ/số trang nằm ngoài miền hợp lệ.")
            required_text = ("program_id", "program_name", "course_code", "course_name", "source_title")
            if any(not normalized[column] for column in required_text):
                raise ValueError(f"Dòng {line_number}: thiếu mã/tên chương trình, môn hoặc tiêu đề nguồn.")
            parsed_url = urlparse(normalized["source_url"])
            if parsed_url.scheme != "https" or parsed_url.hostname != OFFICIAL_HOST:
                raise ValueError(f"Dòng {line_number}: source_url phải thuộc HTTPS {OFFICIAL_HOST}.")

            identity = (cohort_year, normalized["program_id"], normalized["course_code"].upper())
            if identity in seen:
                raise ValueError(f"Dòng {line_number}: trùng khóa/chương trình/mã môn {identity}.")
            seen.add(identity)

            source_text = normalized.get("source_text") or (
                f"Khóa {cohort_year}; chương trình {normalized['program_name']} ({normalized['program_id']}); "
                f"mã môn {normalized['course_code']}; tên môn {normalized['course_name']}; "
                f"tín chỉ {credits}; tiên quyết {normalized['prerequisites'] or 'không ghi trong nguồn'}; "
                f"kỹ năng ghi rõ trong nguồn {normalized['skills'] or 'không ghi trong nguồn'}; "
                f"nguồn {normalized['source_title']}, trang {page}."
            )
            records.append({
                "id": f"{cohort_year}:{normalized['program_id']}:{normalized['course_code'].upper()}",
                "document": source_text,
                "metadata": {
                    "cohort_year": cohort_year,
                    "program_id": normalized["program_id"],
                    "program_name": normalized["program_name"],
                    "course_code": normalized["course_code"].upper(),
                    "course_name": normalized["course_name"],
                    "credits": credits,
                    "prerequisites": normalized["prerequisites"],
                    "skills": normalized["skills"],
                    "source_url": normalized["source_url"],
                    "source_title": normalized["source_title"],
                    "page": page,
                },
            })
    if not records:
        raise ValueError("CSV không có bản ghi chương trình nào để nhập.")
    return records


def upsert_records(records: List[Dict[str, Any]], skip_indexed: bool = False, batch_size: int = 32) -> None:
    host = os.getenv("CHROMADB_HOST", "localhost")
    port = int(os.getenv("CHROMADB_PORT", "8001"))
    try:
        client = chromadb.HttpClient(host=host, port=port)
        client.heartbeat()
    except Exception:
        persist_dir = Path(__file__).resolve().parents[1] / "chroma_local_storage"
        client = chromadb.PersistentClient(path=str(persist_dir))

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine", "embedding_model": OLLAMA_EMBEDDING_MODEL},
        embedding_function=None,
    )
    if skip_indexed:
        existing = collection.get(include=["metadatas"])
        by_id = dict(zip(existing["ids"], existing["metadatas"] or []))
        records = [item for item in records if any(by_id.get(item["id"], {}).get(field) != value
                                                     for field, value in item["metadata"].items())]
    for start in range(0, len(records), batch_size):
        batch = records[start:start + batch_size]
        collection.upsert(
            ids=[item["id"] for item in batch],
            documents=[item["document"] for item in batch],
            metadatas=[item["metadata"] for item in batch],
            embeddings=embed_texts([item["metadata"]["course_name"] + "\n" + item["document"] for item in batch]),
        )
        print(f"Indexed {start + len(batch)}/{len(records)} course rows", flush=True)
    print(f"Imported {len(records)} reviewed VKU course rows into {COLLECTION_NAME}.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_file", nargs="?", type=Path)
    parser.add_argument("--review-manifest", type=Path)
    parser.add_argument("--source-key")
    parser.add_argument("--program-id", help="Explicit application mapping for the selected source only")
    parser.add_argument("--skip-indexed", action="store_true", help="Resume a bulk import of the same reviewed sources")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.review_manifest and not args.csv_file:
        rows = _read_review_rows(args.review_manifest)
        if args.source_key:
            rows = {args.source_key: rows[args.source_key]}
        elif args.program_id:
            parser.error("--program-id requires --source-key")
        records = [record for row in rows.values()
                   if row["source_format"].lower() in {"doc", "docx"} and row["content_review_status"] == "approved"
                   for record in read_reviewed_docx(row, args.program_id)]
    elif args.csv_file and not args.review_manifest and not args.source_key and not args.program_id:
        records = read_records(args.csv_file)
    else:
        parser.error("Supply either a curriculum CSV or a review manifest")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if not records:
        parser.error("No reviewed course rows matched")
    upsert_records(records, args.skip_indexed, args.batch_size)


if __name__ == "__main__":
    main()
