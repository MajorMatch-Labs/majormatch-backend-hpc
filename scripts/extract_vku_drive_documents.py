#!/usr/bin/env python3
"""Extract source-linked records from VKU's official Drive curriculum files.

The raw documents and extracted text stay local and Git-ignored. Only the
metadata-only extraction manifest is tracked.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

try:
    from pypdf import PdfReader
except ImportError as exc:  # pragma: no cover - environment diagnostic
    raise SystemExit("pypdf is required; install the backend-hpc requirements") from exc


HERE = Path(__file__).resolve()
BACKEND_ROOT = HERE.parents[1]
DATA_ROOT = BACKEND_ROOT / "data_sources" / "vku-curricula"
SOURCE_MANIFEST = DATA_ROOT / "DRIVE_SOURCE_MANIFEST.json"
OUTPUT_ROOT = DATA_ROOT / "extracted_drive"
OUTPUT_MANIFEST = DATA_ROOT / "DRIVE_EXTRACTION_MANIFEST.json"
TEMP_ROOT = BACKEND_ROOT / "tmp" / "pdfs" / "vku-drive-extraction"
TESSDATA_ROOT = DATA_ROOT / "tools" / "tessdata"
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inline_text(element: ET.Element) -> str:
    pieces: list[str] = []
    for node in element.iter():
        if node.tag == f"{W}t":
            pieces.append(node.text or "")
        elif node.tag == f"{W}tab":
            pieces.append("\t")
        elif node.tag in (f"{W}br", f"{W}cr"):
            pieces.append("\n")
    return "".join(pieces).strip()


def docx_records(path: Path):
    with zipfile.ZipFile(path) as archive:
        xml = ET.fromstring(archive.read("word/document.xml"))
    body = xml.find(f"{W}body")
    if body is None:
        raise ValueError("DOCX has no document body")
    paragraph_number = 0
    table_number = 0
    for child in body:
        if child.tag == f"{W}p":
            paragraph_number += 1
            text = inline_text(child)
            if text:
                yield {
                    "record_type": "paragraph",
                    "source_locator": f"body.paragraph.{paragraph_number}",
                    "text": text,
                }
        elif child.tag == f"{W}tbl":
            table_number += 1
            for row_number, row in enumerate(child.findall(f"{W}tr"), 1):
                cells = [inline_text(cell) for cell in row.findall(f"{W}tc")]
                if any(cells):
                    yield {
                        "record_type": "table_row",
                        "source_locator": f"body.table.{table_number}.row.{row_number}",
                        "cells": cells,
                        "text": " | ".join(cells),
                    }


def ocr_pdf_page(path: Path, page_number: int) -> str:
    pdftoppm = shutil.which("pdftoppm")
    tesseract = shutil.which("tesseract") or r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    if not pdftoppm or not Path(tesseract).is_file():
        raise FileNotFoundError("pdftoppm or Tesseract is unavailable")
    if not (TESSDATA_ROOT / "vie.traineddata").is_file():
        raise FileNotFoundError(f"Vietnamese Tesseract model missing: {TESSDATA_ROOT}")
    TEMP_ROOT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="page-", dir=TEMP_ROOT) as page_tmp:
        prefix = Path(page_tmp) / "render"
        rendered = subprocess.run(
            [pdftoppm, "-f", str(page_number), "-l", str(page_number), "-r", "250", "-gray", "-singlefile", "-jpeg", "-jpegopt", "quality=92", str(path), str(prefix)],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        if rendered.returncode:
            raise RuntimeError(rendered.stderr.strip() or f"pdftoppm exit {rendered.returncode}")
        image_path = prefix.with_suffix(".jpg")
        recognized = subprocess.run(
            [tesseract, str(image_path), "stdout", "--tessdata-dir", str(TESSDATA_ROOT), "-l", "vie+eng", "--psm", "3"],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        if recognized.returncode:
            raise RuntimeError(recognized.stderr.strip() or f"tesseract exit {recognized.returncode}")
        return recognized.stdout.strip()


def pdf_records(path: Path):
    reader = PdfReader(path)
    for page_number, page in enumerate(reader.pages, 1):
        text = (page.extract_text() or "").strip()
        method = "pdf_text"
        error = None
        if not text:
            method = "tesseract_vie+eng"
            try:
                text = ocr_pdf_page(path, page_number)
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
        yield {
            "record_type": "page",
            "source_locator": f"page.{page_number}",
            "page": page_number,
            "text": text,
            "empty": not bool(text),
            "extraction_method": method,
            "error": error,
        }


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    sources: list[dict[str, Any]] = json.loads(SOURCE_MANIFEST.read_text(encoding="utf-8"))
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    unsupported: list[str] = []
    for index, source in enumerate(sources, 1):
        suffix = Path(source["file_name"]).suffix.lower()
        if suffix not in {".docx", ".pdf"}:
            unsupported.append(source["file_name"])
            continue
        source_path = BACKEND_ROOT / source["local_file"]
        if not source_path.is_file():
            rows.append({
                "file_id": source["file_id"],
                "file_name": source["file_name"],
                "source_sha256": source["sha256"],
                "status": "source_missing",
            })
            print(f"[{index}/{len(sources)}] MISSING {source['file_name']}")
            continue
        output_path = OUTPUT_ROOT / f"{source['file_id']}.jsonl"
        count = 0
        table_rows = 0
        empty_records = 0
        pdf_text_pages = 0
        ocr_pages = 0
        extraction_errors: list[dict[str, Any]] = []
        try:
            records = docx_records(source_path) if suffix == ".docx" else pdf_records(source_path)
            with output_path.open("w", encoding="utf-8", newline="\n") as stream:
                for record in records:
                    count += 1
                    table_rows += record["record_type"] == "table_row"
                    empty_records += bool(record.get("empty", False))
                    pdf_text_pages += record.get("extraction_method") == "pdf_text"
                    ocr_pages += record.get("extraction_method") == "tesseract_vie+eng"
                    if record.get("error"):
                        extraction_errors.append({"locator": record["source_locator"], "error": record["error"]})
                    payload = {
                        "program_slug": source["program_slug"],
                        "cohort_year": source.get("cohort_year"),
                        "source_title": source["file_name"],
                        "source_url": f"https://drive.google.com/file/d/{source['file_id']}/view",
                        "source_file_id": source["file_id"],
                        **record,
                    }
                    stream.write(json.dumps(payload, ensure_ascii=False) + "\n")
            rows.append({
                "program_slug": source["program_slug"],
                "cohort_year": source.get("cohort_year"),
                "source_title": source["file_name"],
                "source_file_id": source["file_id"],
                "source_url": f"https://drive.google.com/file/d/{source['file_id']}/view",
                "source_sha256": source["sha256"],
                "output_path": str(output_path.relative_to(BACKEND_ROOT)).replace("\\", "/"),
                "output_sha256": sha256(output_path),
                "record_count": count,
                "table_row_count": table_rows,
                "empty_record_count": empty_records,
                "pdf_text_pages": pdf_text_pages,
                "ocr_pages": ocr_pages,
                "errors": extraction_errors,
                "format": suffix.lstrip("."),
                "extracted_at_utc": datetime.now(timezone.utc).isoformat(),
                "status": "extracted",
            })
            print(f"[{index}/{len(sources)}] {source['program_slug']} {source.get('cohort_year')}: {count} records ({table_rows} table rows)")
        except Exception as exc:  # keep a complete audit even when a file fails
            rows.append({
                "program_slug": source["program_slug"],
                "cohort_year": source.get("cohort_year"),
                "source_title": source["file_name"],
                "source_file_id": source["file_id"],
                "source_sha256": source["sha256"],
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
            })
            print(f"[{index}/{len(sources)}] ERROR {source['file_name']}: {type(exc).__name__}: {exc}")
    OUTPUT_MANIFEST.write_text(json.dumps({
        "source_manifest": "DRIVE_SOURCE_MANIFEST.json",
        "source_count": len(sources),
        "extracted_count": sum(row.get("status") == "extracted" for row in rows),
        "unsupported_files": unsupported,
        "records": rows,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"extracted={sum(row.get('status') == 'extracted' for row in rows)}/{len(sources)} unsupported={len(unsupported)} manifest={OUTPUT_MANIFEST.relative_to(BACKEND_ROOT)}")
    return 0 if not unsupported and all(row.get("status") == "extracted" for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
