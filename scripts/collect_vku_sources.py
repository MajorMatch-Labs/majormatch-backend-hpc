"""Collect official VKU computing-program curriculum PDFs and a source manifest.

Raw PDFs stay under data_sources/vku-curricula/raw/ and are ignored by Git.
Only URLs, metadata, page counts, hashes, and review notes belong in Git.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
import time
from datetime import date, datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote, unquote, urljoin, urlparse
from urllib.request import Request, urlopen

try:
    from pypdf import PdfReader
except ImportError:  # pragma: no cover - collection still records bytes and hashes
    PdfReader = None


ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "data_sources" / "vku-curricula"
RAW_DIR = SOURCE_DIR / "raw"
MANIFEST_JSON = SOURCE_DIR / "SOURCE_MANIFEST.json"
MANIFEST_CSV = SOURCE_DIR / "SOURCE_MANIFEST.csv"
CATALOG_PAGES = (
    "https://daotao.vku.udn.vn/chuong-trinh-dao-tao/1.html",
    "https://daotao.vku.udn.vn/chuong-trinh-dao-tao/2.html",
    "https://daotao.vku.udn.vn/chuong-trinh-dao-tao/3.html",
)
PROGRAMS = {
    "CNTT": ("7480201", "Công nghệ thông tin"),
    "TTNT": ("7480107", "Trí tuệ nhân tạo"),
    "CNTrT": ("7320106", "Công nghệ truyền thông"),
    "CNKTMT": ("7480108", "Công nghệ kỹ thuật máy tính"),
    "ATTT": ("7480202", "An toàn thông tin"),
    "QTKD": ("7340101", "Quản trị kinh doanh"),
    "MARKETING": ("7340115", "Marketing"),
    "FINTECH": ("7340205", "Công nghệ Tài chính"),
}
MANIFEST_FIELDS = (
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


class CatalogParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: list[dict[str, object]] = []
        self.comments: list[str] = []
        self._row: dict[str, object] | None = None
        self._anchor: dict[str, object] | None = None

    def handle_comment(self, data: str) -> None:
        self.comments.append(data)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        if tag == "tr":
            self._row = {"text": [], "links": []}
        elif tag == "a" and self._row is not None and attributes.get("href"):
            self._anchor = {"href": attributes["href"], "text": []}

    def handle_data(self, data: str) -> None:
        if self._row is None:
            return
        self._row["text"].append(data)
        if self._anchor is not None:
            self._anchor["text"].append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._row is not None and self._anchor is not None:
            self._row["links"].append(self._anchor)
            self._anchor = None
        elif tag == "tr" and self._row is not None:
            self.rows.append(self._row)
            self._row = None
            self._anchor = None


def fetch(url: str, attempts: int = 3) -> tuple[bytes, str]:
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            request = Request(url, headers={"User-Agent": "MajorMatch-VKU-source-collector/1.0"})
            with urlopen(request, timeout=30) as response:
                final_url = response.geturl()
                if urlparse(final_url).hostname != "daotao.vku.udn.vn":
                    raise ValueError(f"Unexpected redirect host: {final_url}")
                return response.read(), final_url
        except (HTTPError, URLError, TimeoutError, OSError, ValueError) as exc:
            last_error = exc
            if attempt + 1 < attempts:
                time.sleep(1.5 * (attempt + 1))
    assert last_error is not None
    raise last_error


def catalog_sources() -> list[dict[str, str]]:
    candidates: dict[str, dict[str, str]] = {}
    for page_url in CATALOG_PAGES:
        body, _ = fetch(page_url)
        parser = CatalogParser()
        parser.feed(body.decode("utf-8", errors="replace"))
        for row in parser.rows:
            row_text = " ".join(" ".join(row["text"]).split())
            for anchor in row["links"]:
                href = quote(urljoin(page_url, str(anchor["href"])), safe=":/%?#[]@!$&'()*+,;=")
                parsed = urlparse(href)
                parts = [unquote(part) for part in parsed.path.split("/") if part]
                try:
                    ctdt_idx = parts.index("CTDT")
                    slug = parts[ctdt_idx + 1]
                except (ValueError, IndexError):
                    continue
                if slug not in PROGRAMS or not href.lower().endswith(".pdf"):
                    continue
                filename = unquote(parts[-1]).lower()
                if not any(token in filename for token in ("ctdt", "chuong trinh", "chuong-trinh")):
                    continue
                if any(token in filename for token in ("tuongduong", "thaythe", "thay the", "thong bao", "quyet dinh", "dean", "qd-ctdt")):
                    continue
                if urlparse(href).hostname != "daotao.vku.udn.vn":
                    continue
                label = " ".join(str(item) for item in anchor["text"])
                candidates[href] = {
                    "catalog_page": page_url,
                    "catalog_row": row_text,
                    "document_label": " ".join(label.split()),
                    "source_url": href,
                    "program_slug": slug,
                }

        # The visible catalog lists Marketing cohorts 2024 and 2025, but the
        # corresponding official PDF anchors are currently inside an HTML
        # comment. Retain those official links as candidates and record why.
        if page_url.endswith("/3.html"):
            for comment in parser.comments:
                for match in re.finditer(
                    r"<a\b[^>]*href\s*=\s*['\"]([^'\"]+\.pdf)['\"][^>]*>(.*?)</a\s*>",
                    comment,
                    flags=re.IGNORECASE | re.DOTALL,
                ):
                    href = quote(urljoin(page_url, match.group(1)), safe=":/%?#[]@!$&'()*+,;=")
                    parsed = urlparse(href)
                    parts = [unquote(part) for part in parsed.path.split("/") if part]
                    try:
                        slug = parts[parts.index("CTDT") + 1]
                    except (ValueError, IndexError):
                        continue
                    if slug != "MARKETING" or slug not in PROGRAMS or parsed.hostname != "daotao.vku.udn.vn":
                        continue
                    filename = unquote(parts[-1]).lower()
                    if not filename.startswith("ctdt_marketing_"):
                        continue
                    label = re.sub(r"<[^>]+>", " ", match.group(2))
                    candidates[href] = {
                        "catalog_page": page_url,
                        "catalog_row": (
                            "Visible VKU catalog row lists Marketing cohort; official PDF link is "
                            "currently present in a commented page-source block."
                        ),
                        "document_label": " ".join(label.split()) or "Marketing curriculum",
                        "source_url": href,
                        "program_slug": slug,
                    }
    return sorted(candidates.values(), key=lambda item: (item["program_slug"], item["source_url"]))


def cohort_year(source: dict[str, str]) -> int | None:
    url = source["source_url"]
    filename = unquote(urlparse(url).path.rsplit("/", 1)[-1])
    suffix = re.search(r"(?:KS|CN)(\d{2})(?=\.)", filename, flags=re.IGNORECASE)
    if suffix:
        return 2000 + int(suffix.group(1))
    catalog_year = re.search(r"Khóa\s*(20\d{2})", source["catalog_row"], flags=re.IGNORECASE)
    if catalog_year:
        return int(catalog_year.group(1))
    directory_year = re.search(r"/((?:19|20)\d{2})/", urlparse(url).path)
    return int(directory_year.group(1)) if directory_year else None


def resolved_download_url(catalog_href: str) -> tuple[str, str]:
    # The VKU cohort-2025 catalog row currently points these two files at /2024/;
    # the same official filenames are served successfully from /2025/.
    for filename in ("CTDT_OTO_KS25.pdf", "CTDT_VIMACH_KS25.pdf"):
        wrong_path = f"/CNKTMT/2024/{filename}"
        if wrong_path in catalog_href:
            return (
                catalog_href.replace(wrong_path, f"/CNKTMT/2025/{filename}"),
                "Catalog hyperlink points to /2024/ and returns 403; matching official cohort-2025 file is served from /2025/.",
            )
    return catalog_href, ""


def inspect_pdf(path: Path) -> tuple[int | None, int | None, int | None]:
    if PdfReader is None:
        return None, None, None
    try:
        reader = PdfReader(str(path), strict=False)
        text_pages = 0
        text_chars = 0
        for page in reader.pages:
            text = page.extract_text() or ""
            if text.strip():
                text_pages += 1
                text_chars += len(text.strip())
        return len(reader.pages), text_pages, text_chars
    except Exception:  # record extraction defects for review; never silently trust the file
        return None, None, None


def main() -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    entries: list[dict[str, object]] = []
    errors: list[str] = []
    fetched_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    existing_entries = json.loads(MANIFEST_JSON.read_text(encoding="utf-8")) if MANIFEST_JSON.exists() else []
    existing_by_key = {
        (entry.get("program_slug"), int(entry.get("cohort_year") or 0), Path(entry.get("local_file", "")).name): entry
        for entry in existing_entries
    }

    for source in catalog_sources():
        slug = source["program_slug"]
        program_id, program_name = PROGRAMS[slug]
        year = cohort_year(source)
        if year is None:
            errors.append(f"Could not infer cohort year: {source['source_url']}")
            continue
        filename = unquote(urlparse(source["source_url"]).path.rsplit("/", 1)[-1])
        download_url, resolution_note = resolved_download_url(source["source_url"])
        local_path = RAW_DIR / slug / str(year) / filename
        record: dict[str, object] = {
            **source,
            "catalog_href": source["source_url"],
            "resolution_note": resolution_note,
            "program_id": program_id,
            "program_name": program_name,
            "cohort_year": year,
            "local_file": local_path.relative_to(ROOT).as_posix(),
            "bytes": "",
            "sha256": "",
            "pdf_pages": "",
            "extractable_pages": "",
            "extractable_chars": "",
            "retrieved_at_utc": fetched_at,
            "status": "pending",
        }
        try:
            key = (slug, year, filename)
            previous = existing_by_key.get(key)
            if previous and local_path.is_file() and previous.get("sha256") == hashlib.sha256(local_path.read_bytes()).hexdigest():
                record.update(previous)
                record.update(
                    {
                        **source,
                        "catalog_href": source["source_url"],
                        "source_url": download_url,
                        "resolution_note": resolution_note,
                        "program_id": program_id,
                        "program_name": program_name,
                        "cohort_year": year,
                        "local_file": local_path.relative_to(ROOT).as_posix(),
                    }
                )
                print(f"reused {slug} {year}: {filename}")
            else:
                data, final_url = fetch(download_url)
                if not data.startswith(b"%PDF-"):
                    raise ValueError(f"Response is not a PDF ({len(data)} bytes)")
                local_path.parent.mkdir(parents=True, exist_ok=True)
                local_path.write_bytes(data)
                page_count, extractable_pages, extractable_chars = inspect_pdf(local_path)
                record["source_url"] = final_url
                record["bytes"] = len(data)
                record["sha256"] = hashlib.sha256(data).hexdigest()
                record["pdf_pages"] = page_count if page_count is not None else ""
                record["extractable_pages"] = extractable_pages if extractable_pages is not None else ""
                record["extractable_chars"] = extractable_chars if extractable_chars is not None else ""
                if page_count is None:
                    record["status"] = "downloaded_needs_pdf_review"
                elif not extractable_pages:
                    record["status"] = "downloaded_ocr_required"
                else:
                    record["status"] = "downloaded"
        except Exception as exc:
            record["status"] = "download_error"
            errors.append(f"{source['source_url']}: {type(exc).__name__}: {exc}")
        entries.append(record)

    MANIFEST_JSON.write_text(json.dumps(entries, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with MANIFEST_CSV.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=MANIFEST_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(entries)

    downloaded = sum(str(entry["status"]).startswith("downloaded") for entry in entries)
    print(f"catalog_sources={len(entries)} downloaded={downloaded} errors={len(errors)}")
    print(f"manifest_json={MANIFEST_JSON.relative_to(ROOT)}")
    print(f"manifest_csv={MANIFEST_CSV.relative_to(ROOT)}")
    print("program_year_counts:")
    counts: dict[tuple[str, int], int] = {}
    for entry in entries:
        key = (str(entry["program_slug"]), int(entry["cohort_year"]))
        counts[key] = counts.get(key, 0) + 1
    for (slug, year), count in sorted(counts.items()):
        print(f"  {slug} {year}: {count}")
    for error in errors:
        print(f"ERROR {error}", file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
