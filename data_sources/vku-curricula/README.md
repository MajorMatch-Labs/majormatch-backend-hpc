# VKU curriculum sources

This folder holds a source inventory and local, Git-ignored copies of VKU curricula for future VKU-grounded roadmap and chatbot work. It is an acquisition/extraction workspace, not a reviewed training corpus.

## Scope and sources

- The [VKU catalog](https://daotao.vku.udn.vn/ctdt) lists 11 program/code entries. The [cohort pages](https://daotao.vku.udn.vn/chuong-trinh-dao-tao/1.html), [page 2](https://daotao.vku.udn.vn/chuong-trinh-dao-tao/2.html), and [page 3](https://daotao.vku.udn.vn/chuong-trinh-dao-tao/3.html) link to historical curricula and a public [VKU Drive folder](https://drive.google.com/drive/folders/1j88OYvYp6vfMBK29W7azk4Tm3nOay-D9) with newer files.
- The 2026-12-11 snapshot contains 49 catalog PDFs (238,000,956 bytes, 1,083 pages) and 64 Drive files (60,970,532 bytes: 56 DOCX, 7 PDF, 1 DOC).
- Catalog PDFs cover ATTT 2024–2025; CNKTMT/CNTT 2017–2025; CNTrT 2024–2025; FinTech 2025; Marketing 2024–2025; QTKD 2017–2025; TTNT 2023–2025. Drive adds newer material through 2026, separate degree variants and specializations, and course-equivalency references.
- The public Drive snapshot contains no separate detailed course plan for catalog code `7480201DT` (CNTT bachelor's with enterprise cooperation). VKU's [program information page](https://vku.udn.vn/dao-tao/information-technology-special/) confirms high-level degree information but does not fill the course-level source gap in this collection. Do not map it to another CNTT plan without evidence.
- One Drive QTKD 2021 `.doc` was not extracted because Windows denied Word automation. The separate official QTKD 2021 PDF is present and was extracted; the two sources remain distinct pending content comparison.

Detailed collection progress, coverage limits, and OCR review notes are in [DATA_COLLECTION_LOG.md](./DATA_COLLECTION_LOG.md). Catalog/code discrepancies and mapping rules are recorded in [PROGRAM_CODE_REVIEW.md](./PROGRAM_CODE_REVIEW.md).

The 2026-12-13 Drive review is recorded in [the approved manifest](./review/DRIVE_REVIEW_2026-12-13.csv) and [the full decision list](./review/DRIVE_REVIEW_2026-12-13.json). See the [roadmap ingestion log](../../docs/VKU_ROADMAP_DRIVE_INGESTION_LOG.md) for local indexing commands and the live Qwen test.

## Manifests and scripts

- `SOURCE_MANIFEST.csv` / `.json` — VKU cohort-page PDF links, resolved links, checksums, sizes, and page counts.
- `EXTRACTION_MANIFEST.json` — page text/OCR counts, output checksums, and blank-page review status for catalog PDFs.
- `DRIVE_SOURCE_MANIFEST.csv` / `.json` — Drive file IDs, folder, title, cohort, size, format, and checksum.
- `DRIVE_EXTRACTION_MANIFEST.json` — source-linked extraction status, output checksum, record/table counts, and page OCR coverage for Drive files.
- `scripts/collect_vku_sources.py`, `scripts/repair_vku_source_links.py`, `scripts/inspect_vku_pdfs.py`, and `scripts/extract_vku_pages.py` handle the VKU cohort PDF sources.
- `scripts/collect_vku_drive_sources.py` inventories/downloads the linked Drive files. `scripts/extract_vku_drive_documents.py` reads DOCX paragraphs and table rows and extracts/OCRs Drive PDFs page by page.

## Local data and next steps

Raw sources are kept under ignored `raw/` and `raw_drive/`; extracted text under ignored `extracted/` and `extracted_drive/`; the OCR model under ignored `tools/tessdata/`. Commit manifests, code, and logs only, not the curriculum files, OCR text, or model weights.

Do not import these outputs into the runtime vector collection or use them as fine-tuning examples until cohort/track mappings, OCR text, course fields, credits, prerequisites, and citations have been reviewed against the original source. Build evaluation splits by source document/cohort so near-duplicate versions cannot leak across train and evaluation sets. No mock Q&A or unsupported course facts are included.

Run from `backend-hpc/`:

```powershell
python scripts/collect_vku_sources.py
python scripts/collect_vku_drive_sources.py
python scripts/extract_vku_pages.py
python scripts/extract_vku_drive_documents.py
```
