"""Build a page-addressable local corpus from official VKU curriculum PDFs.

Pages with a PDF text layer are extracted with pypdf. Image-only pages use
Tesseract with the Vietnamese and English language models. The extracted page
text stays local; only source fingerprints and extraction counts are recorded
in the tracked extraction manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pypdf import PdfReader


ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "data_sources" / "vku-curricula"
SOURCE_MANIFEST = SOURCE_DIR / "SOURCE_MANIFEST.json"
EXTRACTION_MANIFEST = SOURCE_DIR / "EXTRACTION_MANIFEST.json"
LOCAL_TEXT_DIR = SOURCE_DIR / "extracted"
TEMP_DIR = ROOT / "tmp" / "pdfs" / "vku-page-extraction"
DEFAULT_TESSDATA = SOURCE_DIR / "tools" / "tessdata"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_executable(value: str | None, fallback_name: str) -> str:
    if value:
        candidate = Path(value)
        if candidate.is_file():
            return str(candidate)
        found = shutil.which(value)
        if found:
            return found
        raise FileNotFoundError(f"Executable not found: {value}")
    found = shutil.which(fallback_name)
    if found:
        return found
    if fallback_name == "tesseract":
        windows_path = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
        if windows_path.is_file():
            return str(windows_path)
    raise FileNotFoundError(f"Executable not found on PATH: {fallback_name}")


def sha256_text_file(path: Path) -> str:
    return sha256_file(path)


def render_and_ocr(
    pdf_path: Path,
    page_number: int,
    pdftoppm: str,
    tesseract: str,
    tessdata_dir: Path,
    languages: str,
    dpi: int,
) -> str:
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="page-", dir=TEMP_DIR) as page_tmp:
        prefix = Path(page_tmp) / "render"
        render = subprocess.run(
            [
                pdftoppm,
                "-f",
                str(page_number),
                "-l",
                str(page_number),
                "-r",
                str(dpi),
                "-gray",
                "-singlefile",
                "-jpeg",
                "-jpegopt",
                "quality=92",
                str(pdf_path),
                str(prefix),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if render.returncode:
            raise RuntimeError(
                f"pdftoppm failed on page {page_number}: {render.stderr.strip()}"
            )
        image_path = prefix.with_suffix(".jpg")
        if not image_path.is_file():
            raise RuntimeError(f"pdftoppm did not create {image_path.name}")
        ocr = subprocess.run(
            [
                tesseract,
                str(image_path),
                "stdout",
                "--tessdata-dir",
                str(tessdata_dir),
                "-l",
                languages,
                "--psm",
                "3",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if ocr.returncode:
            raise RuntimeError(
                f"tesseract failed on page {page_number}: {ocr.stderr.strip()}"
            )
        return ocr.stdout.strip()


def extract_document(
    entry: dict[str, Any],
    pdftoppm: str,
    tesseract: str,
    tessdata_dir: Path,
    languages: str,
    dpi: int,
) -> dict[str, Any]:
    pdf_path = ROOT / entry["local_file"]
    if not pdf_path.is_file():
        raise FileNotFoundError(f"Missing source PDF: {pdf_path}")
    source_hash = sha256_file(pdf_path)
    expected_hash = str(entry.get("sha256") or "")
    if expected_hash and source_hash != expected_hash:
        raise ValueError(f"Source checksum changed: {entry['local_file']}")

    relative_output = Path("extracted") / entry["program_slug"] / str(entry["cohort_year"])
    output_dir = SOURCE_DIR / relative_output
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{pdf_path.stem}.jsonl"

    reader = PdfReader(str(pdf_path), strict=False)
    native_pages = 0
    ocr_pages = 0
    nonempty_pages = 0
    empty_pages: list[int] = []
    errors: list[dict[str, Any]] = []

    with output_path.open("w", encoding="utf-8", newline="\n") as stream:
        total_pages = len(reader.pages)
        for page_number, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            method = "pdf_text"
            if text:
                native_pages += 1
            else:
                method = "tesseract_vie+eng"
                ocr_pages += 1
                try:
                    text = render_and_ocr(
                        pdf_path,
                        page_number,
                        pdftoppm,
                        tesseract,
                        tessdata_dir,
                        languages,
                        dpi,
                    )
                except Exception as exc:
                    errors.append(
                        {
                            "page": page_number,
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
                    text = ""

            if text:
                nonempty_pages += 1
            else:
                empty_pages.append(page_number)

            record = {
                "program_slug": entry["program_slug"],
                "program_id": entry["program_id"],
                "program_name": entry["program_name"],
                "cohort_year": int(entry["cohort_year"]),
                "source_title": pdf_path.name,
                "source_url": entry["source_url"],
                "source_sha256": source_hash,
                "page": page_number,
                "page_count": total_pages,
                "extraction_method": method,
                "text": text,
            }
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")

            if page_number % 10 == 0 or page_number == total_pages:
                print(
                    f"{entry['program_slug']} {entry['cohort_year']}: "
                    f"page {page_number}/{total_pages} "
                    f"(native={native_pages}, ocr={ocr_pages}, nonempty={nonempty_pages})",
                    flush=True,
                )

    status = "complete" if not empty_pages and not errors else "review_required"
    return {
        "program_slug": entry["program_slug"],
        "program_id": entry["program_id"],
        "program_name": entry["program_name"],
        "cohort_year": int(entry["cohort_year"]),
        "source_title": pdf_path.name,
        "source_url": entry["source_url"],
        "source_sha256": source_hash,
        "page_count": len(reader.pages),
        "pdf_text_pages": native_pages,
        "ocr_pages": ocr_pages,
        "nonempty_pages": nonempty_pages,
        "empty_pages": empty_pages,
        "errors": errors,
        "output_path": (relative_output / output_path.name).as_posix(),
        "output_sha256": sha256_text_file(output_path),
        "ocr_engine": "Tesseract 5.4.0.20240606",
        "ocr_languages": languages,
        "ocr_dpi": dpi,
        "ocr_model": "tessdata_best/vie.traineddata",
        "ocr_model_sha256": sha256_file(tessdata_dir / "vie.traineddata"),
        "extracted_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": status,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tesseract", help="Path or command name for tesseract")
    parser.add_argument("--pdftoppm", help="Path or command name for pdftoppm")
    parser.add_argument("--tessdata-dir", type=Path, default=DEFAULT_TESSDATA)
    parser.add_argument("--languages", default="vie+eng")
    parser.add_argument("--dpi", type=int, default=250)
    parser.add_argument("--program", action="append", help="Limit to one or more program slugs")
    parser.add_argument("--cohort", action="append", type=int, help="Limit to one or more cohort years")
    args = parser.parse_args()

    if args.dpi < 150 or args.dpi > 400:
        parser.error("--dpi must be between 150 and 400")
    if not (args.tessdata_dir / "vie.traineddata").is_file():
        parser.error(f"Vietnamese traineddata not found in {args.tessdata_dir}")

    tesseract = find_executable(args.tesseract, "tesseract")
    pdftoppm = find_executable(args.pdftoppm, "pdftoppm")
    entries = json.loads(SOURCE_MANIFEST.read_text(encoding="utf-8"))
    selected = [
        entry
        for entry in entries
        if str(entry.get("status", "")).startswith("downloaded")
        and (not args.program or entry["program_slug"] in args.program)
        and (not args.cohort or int(entry["cohort_year"]) in args.cohort)
    ]
    if not selected:
        parser.error("No downloaded source documents matched the filters")

    previous = {}
    if EXTRACTION_MANIFEST.exists():
        previous = {
            (item["program_slug"], int(item["cohort_year"]), item["source_title"]): item
            for item in json.loads(EXTRACTION_MANIFEST.read_text(encoding="utf-8"))
        }

    current_keys: set[tuple[str, int, str]] = set()
    output: list[dict[str, Any]] = []
    run_errors = 0
    for entry in selected:
        key = (entry["program_slug"], int(entry["cohort_year"]), Path(entry["local_file"]).name)
        current_keys.add(key)
        old_result = previous.get(key)
        if old_result:
            old_output = SOURCE_DIR / str(old_result.get("output_path") or "")
            source_hash = str(entry.get("sha256") or "")
            output_hash = str(old_result.get("output_sha256") or "")
            if (
                old_result.get("source_sha256") == source_hash
                and old_output.is_file()
                and output_hash
                and sha256_file(old_output) == output_hash
            ):
                output.append(old_result)
                print(f"reused extracted pages {entry['program_slug']} {entry['cohort_year']}: {old_output.name}")
                continue
        try:
            result = extract_document(
                entry,
                pdftoppm,
                tesseract,
                args.tessdata_dir.resolve(),
                args.languages,
                args.dpi,
            )
            output.append(result)
            run_errors += len(result["errors"])
        except Exception as exc:
            print(
                f"ERROR {entry['program_slug']} {entry['cohort_year']} "
                f"{entry.get('source_url')}: {type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            old = previous.get(key)
            if old:
                output.append(old)
            run_errors += 1

    output.extend(item for key, item in previous.items() if key not in current_keys)
    output.sort(key=lambda item: (item["program_slug"], int(item["cohort_year"]), item["source_title"]))
    EXTRACTION_MANIFEST.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(f"documents_processed={len(selected)} documents_recorded={len(output)}")
    print(f"source_pages={sum(int(item.get('page_count') or 0) for item in output)}")
    print(f"native_text_pages={sum(int(item.get('pdf_text_pages') or 0) for item in output)}")
    print(f"ocr_pages={sum(int(item.get('ocr_pages') or 0) for item in output)}")
    print(f"nonempty_pages={sum(int(item.get('nonempty_pages') or 0) for item in output)}")
    print(f"review_required_documents={sum(item.get('status') != 'complete' for item in output)}")
    print(f"errors={run_errors}")
    return 1 if run_errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
