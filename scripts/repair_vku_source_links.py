"""Retry VKU catalog documents whose published hrefs point to the wrong folder."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

from collect_vku_sources import MANIFEST_FIELDS, ROOT, SOURCE_DIR, fetch, inspect_pdf, resolved_download_url


def main() -> int:
    manifest_path = SOURCE_DIR / "SOURCE_MANIFEST.json"
    entries = json.loads(manifest_path.read_text(encoding="utf-8"))
    for entry in entries:
        entry.setdefault("catalog_href", entry.get("source_url", ""))
        entry.setdefault("resolution_note", "")
    repaired = 0
    for entry in entries:
        if entry.get("status") != "download_error":
            continue
        catalog_href = str(entry["source_url"])
        download_url, note = resolved_download_url(catalog_href)
        if download_url == catalog_href:
            continue
        data, final_url = fetch(download_url)
        if not data.startswith(b"%PDF-"):
            raise ValueError(f"Resolved link did not return a PDF: {final_url}")
        local_path = ROOT / str(entry["local_file"])
        local_path.parent.mkdir(parents=True, exist_ok=True)
        local_path.write_bytes(data)
        pages, text_pages, text_chars = inspect_pdf(local_path)
        entry["catalog_href"] = catalog_href
        entry["source_url"] = final_url
        entry["resolution_note"] = note
        entry["bytes"] = len(data)
        entry["sha256"] = hashlib.sha256(data).hexdigest()
        entry["pdf_pages"] = pages if pages is not None else ""
        entry["extractable_pages"] = text_pages if text_pages is not None else ""
        entry["extractable_chars"] = text_chars if text_chars is not None else ""
        if pages is None:
            entry["status"] = "downloaded_needs_pdf_review"
        elif not text_pages:
            entry["status"] = "downloaded_ocr_required"
        else:
            entry["status"] = "downloaded"
        repaired += 1
        print(f"repaired={entry['program_slug']}:{entry['cohort_year']} {catalog_href} -> {final_url} pages={pages}")

    manifest_path.write_text(json.dumps(entries, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    csv_path = SOURCE_DIR / "SOURCE_MANIFEST.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=MANIFEST_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(entries)
    print(f"repaired_documents={repaired}")
    return 0 if repaired else 1


if __name__ == "__main__":
    raise SystemExit(main())
