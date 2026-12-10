"""Import human-reviewed official VKU curriculum CSV rows into ChromaDB."""

import argparse
import csv
import os
from pathlib import Path
from typing import Any, Dict, List
from urllib.parse import urlparse

import chromadb


COLLECTION_NAME = "vku_official_curricula_v1"
REQUIRED_COLUMNS = {
    "cohort_year", "program_id", "program_name", "course_code", "course_name",
    "credits", "prerequisites", "skills", "source_url", "source_title", "page",
}
OFFICIAL_HOST = "daotao.vku.udn.vn"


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_file", type=Path, help="CSV đã được đối chiếu thủ công với tài liệu VKU chính thức")
    args = parser.parse_args()
    records = read_records(args.csv_file)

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
        metadata={"hnsw:space": "cosine"},
    )
    collection.upsert(
        ids=[item["id"] for item in records],
        documents=[item["document"] for item in records],
        metadatas=[item["metadata"] for item in records],
    )
    print(f"Imported {len(records)} reviewed VKU course rows into {COLLECTION_NAME}.")


if __name__ == "__main__":
    main()
