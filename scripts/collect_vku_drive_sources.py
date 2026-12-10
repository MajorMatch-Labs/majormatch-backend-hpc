"""Inventory and download VKU's public curriculum Drive folder.

The public folder is linked from VKU's official /ctdt catalog. Documents stay
local under data_sources/vku-curricula/raw_drive/; only names, links, hashes,
and acquisition metadata are written to the tracked manifest.
"""

from __future__ import annotations

import csv
import hashlib
import html
import json
import argparse
import re
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlparse
from urllib.request import Request, urlopen

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="backslashreplace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(errors="backslashreplace")

try:
    from pypdf import PdfReader
except ImportError:  # PDF counts are optional for inventory
    PdfReader = None


ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "data_sources" / "vku-curricula"
RAW_DIR = SOURCE_DIR / "raw_drive"
CATALOG_URL = "https://daotao.vku.udn.vn/ctdt"
MANIFEST_JSON = SOURCE_DIR / "DRIVE_SOURCE_MANIFEST.json"
MANIFEST_CSV = SOURCE_DIR / "DRIVE_SOURCE_MANIFEST.csv"
ITEM_RE = re.compile(r'data-id="([^"]+)"[^>]*data-tooltip="([^"]+)"', re.IGNORECASE)
ROOT_SLUGS = {
    "Ngành An toàn thông tin": "ATTT",
    "Ngành Công nghệ kỹ thuật máy tính": "CNKTMT",
    "Ngành Công nghệ tài chính": "FINTECH",
    "Ngành Công nghệ thông tin": "CNTT",
    "Ngành Công nghệ truyền thông": "CNTrT",
    "Ngành Marketing": "MARKETING",
    "Ngành Quản trị kinh doanh": "QTKD",
    "Ngành Trí tuệ nhân tạo": "TTNT",
    "Danh mục học phần tương đương-thay thế": "COURSE_EQUIVALENCIES",
}
FIELDS = (
    "program_slug",
    "folder_path",
    "folder_id",
    "file_id",
    "file_name",
    "file_format",
    "cohort_year",
    "source_page",
    "download_url",
    "local_file",
    "bytes",
    "sha256",
    "pdf_pages",
    "retrieved_at_utc",
    "status",
)


def fetch(url: str, attempts: int = 3) -> tuple[bytes, str]:
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            request = Request(url, headers={"User-Agent": "MajorMatch-VKU-drive-inventory/1.0"})
            with urlopen(request, timeout=20) as response:
                final_url = response.geturl()
                host = urlparse(final_url).hostname or ""
                if host not in {"daotao.vku.udn.vn", "drive.google.com"} and not host.endswith(".googleusercontent.com"):
                    raise ValueError(f"Unexpected Google Drive redirect host: {final_url}")
                return response.read(), final_url
        except (HTTPError, URLError, TimeoutError, OSError, ValueError) as exc:
            last_error = exc
            if attempt + 1 < attempts:
                time.sleep(1.5 * (attempt + 1))
    assert last_error is not None
    raise last_error


def linked_root_folder_id() -> str:
    body, _ = fetch(CATALOG_URL)
    counts = Counter(re.findall(rb"drive\.google\.com/drive/folders/([A-Za-z0-9_-]+)", body))
    if not counts:
        raise ValueError("No shared curriculum folder was linked from the official catalog")
    most_common = counts.most_common()
    if len(most_common) > 1 and most_common[0][1] == most_common[1][1]:
        raise ValueError("Could not distinguish the curriculum folder from other Drive links")
    return most_common[0][0].decode("ascii")


def parse_items(page_html: str) -> list[dict[str, str]]:
    items: dict[str, dict[str, str]] = {}
    for match in ITEM_RE.finditer(page_html):
        item_id = html.unescape(match.group(1))
        tooltip = html.unescape(match.group(2)).strip()
        if tooltip.endswith(" Shared folder"):
            item = {"id": item_id, "name": tooltip[: -len(" Shared folder")], "kind": "folder", "format": "folder"}
        elif tooltip.endswith(" Microsoft Word"):
            name = tooltip[: -len(" Microsoft Word")].strip()
            suffix = Path(name).suffix.lower()
            if suffix not in {".doc", ".docx"}:
                continue
            item = {"id": item_id, "name": name, "kind": "file", "format": suffix[1:]}
        elif tooltip.endswith(" PDF"):
            name = tooltip[: -len(" PDF")].strip()
            if not name.lower().endswith(".pdf"):
                continue
            item = {"id": item_id, "name": name, "kind": "file", "format": "pdf"}
        else:
            continue
        items[item_id] = item
    return sorted(items.values(), key=lambda item: (item["kind"], item["name"].casefold()))


def cohort_year(name: str, folder_path: str) -> int | str:
    source_label = f"{name} {folder_path}"
    match = re.search(r"\b(20\d{2})\b", source_label)
    if match:
        return int(match.group(1))
    cohort = re.search(r"(?:^|[^A-Za-z0-9])K(1\d|2\d)(?=$|[^0-9])", source_label, re.IGNORECASE)
    return 2000 + int(cohort.group(1)) if cohort else ""


def document_bytes_are_expected(file_format: str, content: bytes) -> bool:
    if file_format == "pdf":
        return content.startswith(b"%PDF-")
    if file_format in {"doc", "docx"}:
        return content.startswith(b"PK\x03\x04") if file_format == "docx" else content.startswith(b"\xd0\xcf\x11\xe0")
    return False


def sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def write_manifest(results: list[dict[str, object]]) -> None:
    MANIFEST_JSON.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with MANIFEST_CSV.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)


def download_with_curl(url: str, output_path: Path) -> bytes:
    partial_path = output_path.with_name(output_path.name + ".part")
    completed = subprocess.run(
        [
            "curl.exe",
            "--fail",
            "--location",
            "--silent",
            "--show-error",
            "--connect-timeout",
            "20",
            "--max-time",
            "90",
            "--retry",
            "1",
            "--retry-delay",
            "1",
            "--output",
            str(partial_path),
            url,
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if completed.returncode:
        partial_path.unlink(missing_ok=True)
        raise RuntimeError(completed.stderr.strip() or f"curl exited {completed.returncode}")
    content = partial_path.read_bytes()
    partial_path.unlink(missing_ok=True)
    return content


def discover(root_id: str) -> tuple[list[dict[str, str]], list[str]]:
    discovered: list[dict[str, str]] = []
    errors: list[str] = []
    visited: set[str] = set()

    def visit(folder_id: str, folder_path: str, slug: str, depth: int) -> None:
        if folder_id in visited:
            return
        if depth > 4:
            errors.append(f"Folder depth exceeded at {folder_path} ({folder_id})")
            return
        visited.add(folder_id)
        folder_url = f"https://drive.google.com/drive/folders/{folder_id}?usp=drive_link"
        print(f"scanning {slug}: {folder_path}", flush=True)
        try:
            body, _ = fetch(folder_url)
            page_html = body.decode("utf-8", errors="replace")
            items = parse_items(page_html)
            print(
                f"  entries={len(items)} folders={sum(item['kind'] == 'folder' for item in items)} "
                f"files={sum(item['kind'] == 'file' for item in items)}",
                flush=True,
            )
        except Exception as exc:
            errors.append(f"{folder_path}: {type(exc).__name__}: {exc}")
            return

        for item in items:
            item_path = f"{folder_path}/{item['name']}" if folder_path else item["name"]
            if item["kind"] == "folder":
                visit(item["id"], item_path, slug, depth + 1)
                continue
            file_id = item["id"]
            download_url = f"https://drive.google.com/uc?export=download&id={quote(file_id)}"
            discovered.append(
                {
                    "program_slug": slug,
                    "folder_path": item_path.rsplit("/", 1)[0],
                    "folder_id": folder_id,
                    "file_id": file_id,
                    "file_name": item["name"],
                    "file_format": item["format"],
                    "cohort_year": str(cohort_year(item["name"], item_path)),
                    "source_page": folder_url,
                    "download_url": download_url,
                }
            )

    root_url = f"https://drive.google.com/drive/folders/{root_id}?usp=drive_link"
    body, _ = fetch(root_url)
    roots = parse_items(body.decode("utf-8", errors="replace"))
    for item in roots:
        if item["kind"] != "folder":
            continue
        slug = ROOT_SLUGS.get(item["name"])
        if not slug:
            continue
        visit(item["id"], item["name"], slug, 1)
    return sorted(discovered, key=lambda entry: (entry["program_slug"], entry["cohort_year"], entry["file_name"])), errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory-only", action="store_true", help="Write discovered file metadata without downloading")
    args = parser.parse_args()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    root_id = linked_root_folder_id()
    sources, errors = discover(root_id)
    old_entries = json.loads(MANIFEST_JSON.read_text(encoding="utf-8")) if MANIFEST_JSON.exists() else []
    old_by_id = {entry.get("file_id"): entry for entry in old_entries}
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    results: list[dict[str, object]] = []

    for source in sources:
        extension = "." + source["file_format"]
        safe_name = re.sub(r"[^A-Za-z0-9._ -]+", "_", source["file_name"]).strip()
        if not safe_name.lower().endswith(extension):
            safe_name += extension
        cohort_part = source["cohort_year"] or "unlabeled"
        local_path = RAW_DIR / source["program_slug"] / cohort_part / f"{source['file_id']}__{safe_name}"
        record: dict[str, object] = {
            **source,
            "local_file": local_path.relative_to(ROOT).as_posix(),
            "bytes": "",
            "sha256": "",
            "pdf_pages": "",
            "retrieved_at_utc": timestamp,
            "status": "discovered",
        }
        previous = old_by_id.get(source["file_id"])
        previous_path = ROOT / str(previous.get("local_file") or "") if previous else Path()
        if previous and previous_path.is_file() and sha256_bytes(previous_path.read_bytes()) == previous.get("sha256"):
            if previous_path.resolve() != local_path.resolve():
                local_path.parent.mkdir(parents=True, exist_ok=True)
                previous_path.replace(local_path)
            record.update(previous)
            record.update(source)
            record["local_file"] = local_path.relative_to(ROOT).as_posix()
            print(f"reused {source['program_slug']} {cohort_part}: {source['file_name']}", flush=True)
        else:
            record["status"] = "discovered"
        results.append(record)

    write_manifest(results)
    if args.inventory_only:
        print(f"drive_root={root_id} documents={len(results)} discovered_only=true")
        for error in errors:
            print(f"ERROR {error}", file=sys.stderr)
        return 1 if errors else 0

    for index, record in enumerate(results, start=1):
        local_path = ROOT / str(record["local_file"])
        if str(record["status"]).startswith("downloaded") and local_path.is_file():
            if sha256_bytes(local_path.read_bytes()) == record.get("sha256"):
                print(f"reused {index}/{len(results)} {record['program_slug']}: {record['file_name']}", flush=True)
                continue
        print(f"downloading {index}/{len(results)} {record['program_slug']}: {record['file_name']}", flush=True)
        try:
            local_path.parent.mkdir(parents=True, exist_ok=True)
            content = download_with_curl(str(record["download_url"]), local_path)
            if not document_bytes_are_expected(str(record["file_format"]), content):
                raise ValueError(f"Unexpected file bytes ({len(content)} bytes)")
            local_path.parent.mkdir(parents=True, exist_ok=True)
            local_path.write_bytes(content)
            record["bytes"] = len(content)
            record["sha256"] = sha256_bytes(content)
            record["retrieved_at_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            record["status"] = "downloaded"
            if record["file_format"] == "pdf" and PdfReader is not None:
                try:
                    record["pdf_pages"] = len(PdfReader(str(local_path), strict=False).pages)
                except Exception:
                    record["status"] = "downloaded_needs_review"
            print(f"  saved {len(content)} bytes sha256={record['sha256']}", flush=True)
        except Exception as exc:
            record["status"] = "download_error"
            errors.append(f"{record['file_name']} ({record['file_id']}): {type(exc).__name__}: {exc}")
            print(f"  ERROR {type(exc).__name__}: {exc}", flush=True)
        write_manifest(results)

    downloaded = sum(str(item["status"]).startswith("downloaded") for item in results)
    total_bytes = sum(int(item.get("bytes") or 0) for item in results)
    print(f"drive_root={root_id} documents={len(results)} downloaded={downloaded} bytes={total_bytes}")
    print("program_counts:")
    for slug, count in sorted(Counter(item["program_slug"] for item in results).items()):
        print(f"  {slug}: {count}")
    for error in errors:
        print(f"ERROR {error}", file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
