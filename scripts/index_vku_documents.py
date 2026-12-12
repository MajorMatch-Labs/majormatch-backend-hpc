"""Index human-reviewed, source-linked VKU document passages into ChromaDB."""

import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import chromadb

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))
from ollama_embeddings import OLLAMA_EMBEDDING_MODEL, embed_texts
from vku_course_tables import COURSE_CODE, course_table_columns
from vku_source_scope import degree_tracks

SOURCE_DIR = BACKEND_DIR / "data_sources" / "vku-curricula"
DEFAULT_REVIEW_MANIFEST = SOURCE_DIR / "review" / "SOURCE_REVIEW.csv"
COLLECTION_NAME = "vku_curriculum_documents_v1"
DEFAULT_CHUNK_CHARS = 1800
DEFAULT_OVERLAP_CHARS = 240


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _manifest_path(value: str) -> Path:
    candidate = Path(value)
    if candidate.is_absolute():
        return candidate
    if value.replace("\\", "/").startswith("data_sources/"):
        return BACKEND_DIR / candidate
    return SOURCE_DIR / candidate


def _read_review_rows(path: Path) -> Dict[str, dict]:
    if not path.is_file():
        raise FileNotFoundError(f"Review manifest not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return {row["source_key"]: row for row in csv.DictReader(handle) if row.get("source_key")}


def _split_text(text: str, max_chars: int, overlap: int) -> List[str]:
    normalized = "\n".join(part.strip() for part in text.splitlines() if part.strip())
    if len(normalized) <= max_chars:
        return [normalized] if normalized else []

    chunks = []
    start = 0
    while start < len(normalized):
        end = min(start + max_chars, len(normalized))
        if end < len(normalized):
            boundary = normalized.rfind("\n", start + max_chars // 2, end)
            if boundary > start:
                end = boundary
        chunk = normalized[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(normalized):
            break
        start = max(end - overlap, start + 1)
    return chunks


def _records(review_row: dict, chunk_chars: int, overlap_chars: int) -> Iterable[Tuple[str, str, dict]]:
    source_path = _manifest_path(review_row["extracted_path"])
    source_title = review_row["source_title"].strip()
    source_url = review_row["source_url"].strip()
    source_hash = review_row["source_sha256"].strip()
    source_key = review_row["source_key"].strip()
    tracks = degree_tracks(source_title)
    if not tracks and review_row.get("reviewed_degree_track") in {"bachelor", "engineer"}:
        tracks = {review_row["reviewed_degree_track"]}
    if not source_path.is_file():
        raise FileNotFoundError(f"Approved source has no extracted text file: {source_path}")
    if _sha256(source_path) != review_row["extracted_sha256"].strip():
        raise ValueError(f"Extracted-file checksum changed for {source_key}; rebuild and review the manifest.")
    raw_path = _manifest_path(review_row["source_path"])
    if not raw_path.is_file() or _sha256(raw_path) != source_hash:
        raise ValueError(f"Raw-source checksum does not match the review manifest for {source_key}.")

    try:
        cohort_year = int(review_row["cohort_year"])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid cohort year for {source_key}.") from exc
    if not source_title or not source_url:
        raise ValueError(f"Approved source {source_key} is missing a title or source URL.")

    with source_path.open("r", encoding="utf-8-sig") as handle:
        tables = {}
        previous_table = ""
        previous_cells = []
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {source_path}:{line_number}") from exc
            if record.get("empty") is True:
                continue
            text = str(record.get("text") or "").strip()
            if not text:
                continue

            locator = str(record.get("source_locator") or "").strip()
            table = locator.partition(".row.")[0]
            cells = record.get("cells") or []
            course_code = course_name = None
            header = course_table_columns(cells, previous_cells) if previous_table == table else None
            previous_cells, previous_table = cells, table
            labels = tables.get(table)
            if header:
                tables[table] = header
            elif labels and len(cells) == len(labels):
                candidate = str(cells[1]).strip()
                if COURSE_CODE.fullmatch(candidate) and str(cells[2]).strip():
                    course_code, course_name = candidate.upper(), str(cells[2]).strip()
                    text = "\n".join(
                        f"{label}: {value or '(ô trống trong bản gốc)'}"
                        for label, value in zip(labels, cells) if label
                    )
            page = record.get("page")
            if not locator and page not in (None, ""):
                locator = f"page.{page}"
            record_type = str(record.get("record_type") or record.get("extraction_method") or "text").strip()
            program_slug = str(record.get("program_slug") or review_row["program_slug"]).strip()
            prefix = f"VKU | {program_slug} | Khóa {cohort_year} | {source_title} | {locator}\n"
            for chunk_index, chunk in enumerate(_split_text(text, chunk_chars, overlap_chars)):
                identity = f"{source_key}|{locator}|{line_number}|{chunk_index}"
                record_id = hashlib.sha256(identity.encode("utf-8")).hexdigest()
                metadata = {
                    "source_key": source_key,
                    "source_kind": review_row["source_kind"],
                    "source_title": source_title,
                    "source_url": source_url,
                    "source_sha256": source_hash,
                    "program_slug": program_slug,
                    "cohort_year": cohort_year,
                    "record_type": record_type,
                    "source_locator": locator or f"record.{line_number}",
                    "document_type": "course_equivalency" if program_slug == "COURSE_EQUIVALENCIES" else "curriculum",
                    "review_status": "approved",
                    "chunk_index": chunk_index,
                }
                if page not in (None, ""):
                    try:
                        metadata["page"] = int(page)
                    except (ValueError, TypeError):
                        pass
                if course_code:
                    metadata["course_code"] = course_code
                    metadata["course_name"] = course_name
                if len(tracks) == 1:
                    metadata["degree_track"] = next(iter(tracks))
                catalog_program_id = record.get("program_id")
                if catalog_program_id:
                    metadata["catalog_program_id"] = str(catalog_program_id)
                yield record_id, prefix + chunk, metadata


def _get_collection():
    host = os.getenv("CHROMADB_HOST", "localhost")
    port = int(os.getenv("CHROMADB_PORT", "8001"))
    try:
        client = chromadb.HttpClient(host=host, port=port)
        client.heartbeat()
    except Exception:
        client = chromadb.PersistentClient(path=str(BACKEND_DIR / "chroma_local_storage"))
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine", "embedding_model": OLLAMA_EMBEDDING_MODEL},
        embedding_function=None,
    )


def index_approved_sources(
    review_manifest: Path,
    batch_size: int = 24,
    chunk_chars: int = DEFAULT_CHUNK_CHARS,
    overlap_chars: int = DEFAULT_OVERLAP_CHARS,
    skip_indexed: bool = False,
) -> int:
    review_rows = _read_review_rows(review_manifest)
    approved = [
        row for row in review_rows.values()
        if row.get("provenance_review_status", "").strip().casefold() == "approved"
        and row.get("content_review_status", "").strip().casefold() == "approved"
    ]
    if not approved:
        raise ValueError(
            "No approved VKU sources. Approve provenance and extracted content for each source in "
            f"{review_manifest}; pending documents are never indexed."
        )
    for row in approved:
        if not row.get("reviewed_by", "").strip() or not row.get("reviewed_at", "").strip():
            raise ValueError(f"Approved source {row['source_key']} needs reviewer and reviewed_at metadata.")

    collection = _get_collection()
    imported = 0
    batch_ids: List[str] = []
    batch_docs: List[str] = []
    batch_metadata: List[dict] = []

    def flush() -> None:
        nonlocal imported
        if not batch_ids:
            return
        embeddings = embed_texts(batch_docs)
        collection.upsert(
            ids=list(batch_ids),
            documents=list(batch_docs),
            metadatas=list(batch_metadata),
            embeddings=embeddings,
        )
        imported += len(batch_ids)
        if imported % (batch_size * 16) == 0:
            print(f"Indexed {imported} reviewed VKU chunks", flush=True)
        batch_ids.clear()
        batch_docs.clear()
        batch_metadata.clear()

    for row in approved:
        indexed = {}
        if skip_indexed:
            existing = collection.get(where={"$and": [{"source_key": row["source_key"]},
                {"source_sha256": row["source_sha256"]}]}, include=["documents", "metadatas"])
            indexed = dict(zip(existing["ids"], zip(existing["documents"], existing["metadatas"])))
        for record_id, document, metadata in _records(row, chunk_chars, overlap_chars):
            if indexed.get(record_id) == (document, metadata):
                continue
            batch_ids.append(record_id)
            batch_docs.append(document)
            batch_metadata.append(metadata)
            if len(batch_ids) >= batch_size:
                flush()
    flush()
    return imported


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-manifest", type=Path, default=DEFAULT_REVIEW_MANIFEST)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--chunk-chars", type=int, default=DEFAULT_CHUNK_CHARS)
    parser.add_argument("--overlap-chars", type=int, default=DEFAULT_OVERLAP_CHARS)
    parser.add_argument("--skip-indexed", action="store_true", help="Resume an import with the same chunk settings.")
    args = parser.parse_args()
    if args.batch_size < 1 or args.chunk_chars < 128 or not 0 <= args.overlap_chars < args.chunk_chars:
        parser.error("Invalid batch or chunk sizing values.")
    count = index_approved_sources(
        args.review_manifest,
        batch_size=args.batch_size,
        chunk_chars=args.chunk_chars,
        overlap_chars=args.overlap_chars,
        skip_indexed=args.skip_indexed,
    )
    print(f"Indexed {count} reviewed VKU text chunks into {COLLECTION_NAME}.")


if __name__ == "__main__":
    main()
