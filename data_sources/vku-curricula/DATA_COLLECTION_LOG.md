# VKU curriculum source collection log

Snapshot date: 2026-12-11

Purpose: gather source-linked, cohort-specific VKU curriculum material for future retrieval and Qwen fine-tuning work. This log records acquisition and extraction only; it does not certify a reviewed training dataset.

## Step 1 — Establish the official scope

- Started from the official [VKU curriculum catalog](https://daotao.vku.udn.vn/ctdt), which lists 11 program/code entries across computing, media, and business: `7480201`, `7480107`, `7320106`, `7480201B`, `7480201DT`, `7480108`, `7480108B`, `7480202`, `7340101`, `7340115`, and `7340205`.
- Also checked the official cohort lists for [Computer Science and related programs](https://daotao.vku.udn.vn/chuong-trinh-dao-tao/1.html), [Computer Engineering and Information Security](https://daotao.vku.udn.vn/chuong-trinh-dao-tao/2.html), and [Business, Marketing, and FinTech](https://daotao.vku.udn.vn/chuong-trinh-dao-tao/3.html).
- The cohort pages link to a public [VKU curriculum Drive folder](https://drive.google.com/drive/folders/1j88OYvYp6vfMBK29W7azk4Tm3nOay-D9). We treat VKU's files as the authoritative source, keep every source file and track separate, and retain the cohort and source locator on every extracted record.
- The project scope is broader than MajorMatch's technical recommendation directions. Interest/major matching remains based on the shared international framework; VKU curriculum material is intended for VKU-specific roadmaps and study questions.

## Step 2 — Collect catalog-linked PDF programs

- The VKU cohort pages exposed 49 official curriculum PDFs. All 49 were downloaded from the VKU site and fingerprinted in `SOURCE_MANIFEST.json` and `SOURCE_MANIFEST.csv`.
- Snapshot size: 238,000,956 bytes, 1,083 PDF pages, and 8 program groups: ATTT, CNKTMT, CNTT, CNTrT, FinTech, Marketing, QTKD, and TTNT.
- The catalog PDF coverage is: ATTT 2024–2025; CNKTMT and CNTT 2017–2025; CNTrT 2024–2025; FinTech 2025; Marketing 2024–2025; QTKD 2017–2025; TTNT 2023–2025.
- Two 2025 CNKTMT specialization links on the catalog page pointed into `/2024/` and returned HTTP 403. Matching files under the VKU site's `/2025/` path returned PDFs; the original and resolved URLs and resolution note are retained in the manifest.
- The original PDFs are local under the ignored `raw/` tree. They are not staged for repository publication.

## Step 3 — Extract and OCR the catalog PDFs

- Page extraction completed for all 49 PDFs: 891 pages had a native text layer; 192 pages used Tesseract 5.4 with `vie+eng` at 250 DPI; 1,075/1,083 pages yielded text; extraction errors: 0.
- Eight pages produced no text after OCR. They were rendered and visually checked; they appear blank or contain only bleed-through. They remain marked for human review rather than being treated as empty curriculum facts.
- The Vietnamese model `vie.traineddata` came from the official `tesseract-ocr/tessdata_best` repository. Its SHA-256 is recorded in `EXTRACTION_MANIFEST.json`; the model file is local and ignored.
- Page-addressable text is stored locally in ignored `extracted/`. `EXTRACTION_MANIFEST.json` contains hashes and coverage counts, not extracted curriculum text.

## Step 4 — Inventory the VKU public Drive

- The linked Drive tree contains 64 files in 8 program folders plus 6 course-equivalency documents: 56 DOCX, 7 PDF, and 1 legacy DOC. All 64 are downloaded; total size is 60,970,532 bytes. Every downloaded source hash currently matches `DRIVE_SOURCE_MANIFEST.json`.
- Program-folder counts: ATTT 3, CNKTMT 19, CNTT 14, CNTrT 3, FinTech 2, Marketing 3, QTKD 8, and TTNT 6. The six equivalency files are tracked under `COURSE_EQUIVALENCIES` and are not counted as separate program plans.
- Drive files add cohort/track material through 2026. In particular, the folders contain separate degree variants and specializations such as CNTT bachelor/engineer/Game, TTNT general/data analytics, CNKTMT specializations, and the 2026 QTKD digital entertainment and media track. These must not be deduplicated using only the parent program code and year.
- The collector reuses validated local files by Drive file ID and SHA-256, and stores raw files under ignored `raw_drive/`. `DRIVE_SOURCE_MANIFEST.json` and `.csv` retain source IDs, folder paths, source-page URL, cohort, file format, size, and checksum.

## Step 5 — Extract Drive DOCX/PDF content

- `scripts/extract_vku_drive_documents.py` processed 63/64 files: 56 DOCX and 7 PDF. The DOCX parser records body paragraphs and table rows with OOXML locators. PDFs are extracted page-by-page, with OCR for image-only pages.
- The extraction produced 15,595 source-linked records, including 9,633 table rows. The 35 pages in the seven Drive PDFs needed OCR; all 35 yielded text and there were no extraction errors.
- Extracted records are local in ignored `extracted_drive/`. `DRIVE_EXTRACTION_MANIFEST.json` records only source/output hashes, source locators, counts, format, and status.
- One QTKD 2021 Drive file is legacy `.doc` and was not converted: Windows denied Word COM automation (`0x80070005`). The separate official VKU cohort PDF for QTKD 2021 is already collected and text/OCR extracted. The Drive DOC and PDF are kept as distinct sources until their contents are compared.

## Step 6 — Coverage gaps and training readiness

- The catalog lists code `7480201DT` (CNTT bachelor's program with enterprise cooperation). VKU's official program page confirms the code and high-level degree facts, but the linked public Drive snapshot has no separate curriculum file for this variant. It is a source gap for course-level answers; do not silently substitute the regular CNTT bachelor's or engineering plan. Check the [VKU program information page](https://vku.udn.vn/dao-tao/information-technology-special/) or request the missing official curriculum from VKU before claiming complete code-level coverage.
- Initial code review found official-source discrepancies: current catalog CNTT code `7480201` vs curriculum document code `7840201`; catalog AI code `7480107` vs curriculum code `7480207`; CNTT/Game and AI/Data Analytics documents also carry subcodes or placeholders. These are preserved as printed and need VKU confirmation before normalization. The evidence and per-track handling are listed in [PROGRAM_CODE_REVIEW.md](./PROGRAM_CODE_REVIEW.md).
- Catalog-linked PDFs cover older cohorts while Drive contains newer files and specialization variants. Same-program/same-year files can represent different degrees or tracks; keep source identity and track label through review and mapping.
- Collection and OCR are not human verification. OCR, course equivalencies, prerequisites, credits, and course titles still need source-span review. No course rows have been imported into the runtime vector collection; no Q&A examples or training/evaluation splits have been generated; no fine-tuning has been run.
- Before training, resolve the `7480201DT` gap, compare overlapping versions, review the source-linked course records, separate retrieval/evaluation sources by document or cohort, and prepare human-checked Q&A grounded only in cited VKU facts. Do not generate mock or unsupported facts.

## Collection artifacts

- `SOURCE_MANIFEST.csv` / `.json` — VKU catalog-linked PDF inventory and hashes.
- `EXTRACTION_MANIFEST.json` — PDF page coverage, OCR, and output hashes.
- `DRIVE_SOURCE_MANIFEST.csv` / `.json` — public Drive inventory and hashes.
- `DRIVE_EXTRACTION_MANIFEST.json` — Drive extraction metadata and file statuses.
- `scripts/collect_vku_sources.py` — collects catalog-linked PDFs.
- `scripts/repair_vku_source_links.py` — records and resolves the two 2025 URL mismatches.
- `scripts/inspect_vku_pdfs.py` — inspects PDF page and text-layer coverage.
- `scripts/extract_vku_pages.py` — extracts/OCRs catalog-linked PDFs.
- `scripts/collect_vku_drive_sources.py` — inventories and downloads the linked Drive tree.
- `scripts/extract_vku_drive_documents.py` — extracts paragraphs, table rows, and PDF pages from Drive materials.

## Reproduction

Run from `backend-hpc/`:

```powershell
python scripts/collect_vku_sources.py
python scripts/collect_vku_drive_sources.py
python scripts/extract_vku_pages.py
python scripts/extract_vku_drive_documents.py
```

The two collection commands contact official VKU/Google Drive sources. Extracted text, original documents, and OCR models remain local and Git-ignored; commit the manifests and process logs only.
