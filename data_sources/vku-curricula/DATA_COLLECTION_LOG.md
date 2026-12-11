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
- Collection and OCR are not human verification. OCR, course equivalencies, prerequisites, credits, and course titles still need source-span review. The runtime RAG vector collection remains empty because all 113 source review rows are pending.
- The `7480201DT` gap, overlapping versions, and code discrepancies remain unresolved. They must be represented as source limitations, not filled by inference or mock facts.

## Step 7 — Build the VKU assistant RAG and QLoRA workflow

- Added `review/SOURCE_REVIEW.csv` with 113 source rows (49 catalog PDFs and 64 Drive files). Provenance and content review are separate; both must be approved before a source can enter the RAG index.
- Added a separate Chroma collection for source-reviewed document chunks. Indexing verifies source and extraction SHA-256 values and uses the same configured Ollama embedding model for indexing and query. The existing course-row collection remains a separate path for roadmaps.
- Added deterministic SFT generation from exact course-code/title rows in source-hashed VKU Drive DOCX files. It creates 1,200 source-cited examples across 8 program groups and cohorts 2020–2026; it excludes OCR, PDFs, equivalency files, and non-course table rows. No LLM creates the labels.
- Corrected prepared splits contain 955 train, 120 validation, and 125 held-out examples across 346/43/43 course-code groups. Repeated course codes are grouped across cohorts. The examples are marked `auto_verified`: source locator, text, and hashes validate mechanically; no person has reviewed the curriculum facts. Source documents overlap splits because the source/code relationship graph is connected.
- Added `scripts/evaluate_vku_qlora.py` to compare base Qwen and the adapter on the same held-out prompts. It records exact course-code/title, source citation, and evidence-unsupported course-code results. The report explicitly marks the mechanically validated set as not human-reviewed.
- The QLoRA environment is local and Git-ignored. An initial run with Python 3.14 / PyTorch 2.13+cu126 failed with a CUDA launch failure at training step 2. A Python 3.12 / PyTorch 2.8+cu128 retry stopped before training when Transformers 5.27 attempted to load an unverified third-party kernel; remote kernel trust remains disabled. A fused-loss run failed at step 127/387 with `CUBLAS_STATUS_EXECUTION_FAILED`. The standard causal-LM-loss retry reached step 140 and completed epoch-one validation, but was discarded as independent evidence after a course-code leak was found in its old program/cohort split. The final corrected course-code split then completed training; see the dated result below. These failed attempts are retained in local logs, not presented as successful metrics.

## Step 8 — Complete corrected QLoRA training and held-out comparison

- The final adapter uses base `Qwen/Qwen2.5-7B-Instruct`, revision `a09a35458c702b33eeacc393d103063234e8bc28`, and dataset SHA-256 `c6a0386756c09b3cd338130c83d158f45f19d17309c489797496efc18ded2c9a`. It completed 3 epochs / 360 optimizer steps on an RTX 4060 8 GB. Validation loss was `8.2463e-05`. Configuration: max length 512, NF4 4-bit with double quantization, LoRA rank 8, gradient accumulation 8, learning rate `1e-4`, checkpoint every 25 steps, standard causal-LM loss. Environment: Python 3.12, PyTorch `2.8.0+cu128`, Transformers `5.13.0`, TRL `1.20.0`, PEFT `0.22.0`, bitsandbytes `0.50.2`, datasets `5.2.0`, accelerate `1.16.0`. The adapter and checkpoints remain ignored and were not pushed; the full run manifest is local at `artifacts/vku-qlora/20261210T222659Z/run_manifest.json`.
- A same-prompt comparison ran base Qwen + retrieved evidence and QLoRA Qwen + the same evidence on all 125 held-out examples. Mechanical exact code/title match was 92.8% vs 96.8%; citation match was 1.6% vs 100%; evidence-unsupported course-code mentions were 1.6% vs 0%. The report is `artifacts/vku-qlora-evaluation/20261211T003030Z.json` locally. These scores are not human-reviewed academic accuracy results, and the source-document overlap remains a limitation.
- Human review is still required for an independent fact/citation/abstention benchmark and for all 113 provenance/content review rows before RAG indexing. The `7480201DT` curriculum gap and official code/track discrepancies remain unresolved. The Ollama serving model was not changed.

## Step 9 — Audit source file integrity and revisit program coverage

- Added `scripts/audit_vku_source_integrity.py` to compare every local source and extraction file with the SHA-256 values in `review/SOURCE_REVIEW.csv`; it does not alter reviewer statuses. Audit result: all 113 raw files exist and match their hashes; all 112 available extracted outputs match; there are no missing raw files or checksum mismatches. One legacy Drive `.doc` has no extracted output because Word conversion was unavailable.
- The ledger contains 49 source URLs on `daotao.vku.udn.vn` and 64 files from the shared Google Drive folder linked by VKU's [official curriculum catalog](https://daotao.vku.udn.vn/ctdt). The official catalog currently lists 11 program codes, including `7480201DT`.
- Five catalog PDFs remain `review_required` because eight pages yielded no text: ATTT 2024 page 2; ATTT 2025 page 2; CNKTMT 2018 pages 2, 4, and 52; CNKTMT 2019 page 4; CNTT 2017 pages 2 and 4. I rendered and visually rechecked these pages during this audit: they are blank or show only faint bleed-through/stamps, with no legible curriculum rows. They had no extraction errors, but remain flagged rather than being treated as proof that the curriculum contains no content.
- VKU's [official information page for CNTT special](https://vku.udn.vn/dao-tao/information-technology-special/) gives high-level facts (126 credits, four years/eight semesters), but the page header says `7480108DT` while the body says `7480201DT`. The [official curriculum catalog](https://daotao.vku.udn.vn/ctdt) lists `7480201DT`, but this code discrepancy and the missing course-by-course plan remain unresolved. Do not substitute the regular CNTT plan.
- All 113 provenance and content review statuses remain `pending`; the audit verifies file integrity and source hosts, not academic correctness. The RAG importer therefore continues to reject this unreviewed corpus.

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
- `scripts/audit_vku_source_integrity.py` — checks source/extraction presence and SHA-256 values without changing human review statuses.

## Reproduction

Run from `backend-hpc/`:

```powershell
python scripts/collect_vku_sources.py
python scripts/collect_vku_drive_sources.py
python scripts/extract_vku_pages.py
python scripts/extract_vku_drive_documents.py
python scripts/audit_vku_source_integrity.py
```

The two collection commands contact official VKU/Google Drive sources. Extracted text, original documents, and OCR models remain local and Git-ignored; commit the manifests and process logs only.
