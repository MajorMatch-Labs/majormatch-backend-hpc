# AI advisor source and backend change log

Date: 2026-12-10
Scope: career references stay international/common; roadmap and academic chat use official VKU curriculum records for the learner's cohort.
Status: implementation is in progress; no training run or runtime verification is claimed.

## Step 1 — Confirm scope and existing provenance

- Confirmed career-interest recommendations must not take taxonomy/benchmark facts from VKU course data.
- Confirmed roadmap/chat must filter official VKU records by cohort; RAG documents are evidence, while Qwen writes the language response.
- Inspected the current RIASEC survey and backend. The 10-question questionnaire is project-authored; it is not established as a validated O*NET Interest Profiler instrument.
- Found the existing `MAJOR_BENCHMARKS` are internal configuration and the course collection used the prior sample-oriented collection name.
- Outcome: do not claim validated international scoring until actual versioned reference data and reviewed crosswalks are imported.

## Step 2 — Record source references and collection layout

- Added `backend-hpc/data_sources/` with separate `international-career/` and `vku-curricula/` subfolders.
- Recorded O*NET 31.0, CC BY 4.0 requirements, ESCO v1.2.1, VKU catalog cohort coverage, and the 2023 IT curriculum source.
- Added empty/header-only templates. They contain no synthetic occupation or course records.
- O*NET retrieval in the shell was unavailable at that time (DNS lookup for `www.onetcenter.org` failed). No O*NET rows, reviewed crosswalk, or fine-tuning corpus were fabricated or claimed. VKU document collection is recorded separately in `data_sources/vku-curricula/DATA_COLLECTION_LOG.md`.

## Step 3 — Separate course evidence from career taxonomy

- Replaced the old VKU career-taxonomy note with `docs/VKU_2023_COURSE_EVIDENCE.md`.
- Restricted the note to two verified course rows from the 2023 IT engineering curriculum. It does not claim standalone Mobile/DevOps programs, competency standards, or full curriculum coverage.
- The course catalog is not learner evidence; only an explicitly submitted course record may represent the learner's history.

## Step 4 — Make roadmap/chat fail closed without verified cohort sources

- Switched RAG to `vku_official_curricula_v1`; the old `curriculum_courses` sample collection is not queried.
- Require a valid cohort year (explicitly or parsed from a VKU `YYITnnn` student ID), and filter roadmap retrieval by both cohort and program.
- Require imported records to carry source URLs and source text.
- Removed hard-coded deterministic roadmap generation and fabricated chat fallback from `rag_service.py`.
- Validate Qwen's three phase objects and every recommended course against retrieved course code, exact title, credits, and source-listed skills. Reject duplicates or invented course codes.
- Readiness stays null unless a real score was supplied. Roadmap persistence occurs only when the request has a real student ID and readiness value.
- Persist cohort and source URLs with saved roadmaps; old rows without provenance are rejected as stale. Chat ignores saved roadmap context when its cohort/source metadata is absent or mismatched.

## Step 5 — Fine-tuning plan

- `docs/QWEN_VKU_FINE_TUNING_SPEC.md` documents a source-grounded SFT/LoRA evaluation plan for VKU academic Q&A across cohorts.
- Fine-tuning has not started. The source corpus and reviewed Q&A set do not exist yet; the local 8 GB GPU constraint needs a measured training feasibility check before choosing Qwen 7B QLoRA.
- Continue retrieval at inference time for exact cohort-specific facts; compare base, RAG, and fine-tuned RAG on held-out official source documents.

## Step 6 — Verification and Git publication

- Static checks: Python AST parse passed for `rag_service.py`, `main.py`, `database.py`, `schemas.py`, `scripts/import_vku_curriculum.py`, and `recommendation_service.py`; `git diff --check` passed.
- Unit tests, live Chroma import, Qwen generation, browser QA, and source-data accuracy: NOT RUN / NOT VERIFIED.
- No fine-tuning or dataset download was run. The shell could not resolve `www.onetcenter.org`; source imports remain pending.
- Git publication plan: client subtree → backend HPC subtree → gateway/infra subtree → parent repository. Remotes map to `majormatch-client`, `majormatch-backend-hpc`, `MajorMatch-Cloud-Infra`, and parent `MajorMatch`; personal mirror is outside the requested four repositories.
- Repository layout: the parent `MajorMatch` repository contains the full system with all three node implementations; each child repository contains the standalone code for its corresponding node.
- Implementation commit: `8ff72f6fd3313fc988f8304fa9d9f784c85b5ad8` (`fix(system): ground AI advising in verified source data`); author and committer are both `NhatPrv <torikun2005@gmail.com>`.
- Published the same feature branch, `fix/longnhat-w9-cv-evidence-extraction`, to all four organization repositories. The `git subtree push` commands for client, backend, and infra and the parent `git push` each exited successfully and reported a newly created branch:
  - Client subtree: `c9cd4885e84f973d0acbfad036be0031d9e3b7c9` → `majormatch-client`.
  - Backend subtree: `54eb55c33c3f2b2083b141484bd621f0eefec68d` → `majormatch-backend-hpc`.
  - Infra subtree: `4c47aa54120fb7259906782fd93d5c38b054711a` → `MajorMatch-Cloud-Infra`.
  - Full parent monorepo: `8ff72f6fd3313fc988f8304fa9d9f784c85b5ad8` → `MajorMatch`.
- A post-push `git ls-remote` read-back could not run because local DNS lookup setup failed (`getaddrinfo() thread failed to start`); publication status above is based on the successful push responses. The personal mirror was not pushed.

## Step 7 — Gather official VKU curriculum documents (2026-12-11)

- Initial acquisition covered the five computing programs considered at that point. It was superseded by the full-catalog source audit in Step 8; see `data_sources/vku-curricula/DATA_COLLECTION_LOG.md` for the authoritative totals.

## Step 8 — Expand to full VKU curriculum sources (2026-12-11)

- Expanded from the initial technical-only scope to VKU's 11 catalog program/code entries, following the user's scope that VKU curricula ground the advisor while international standards continue to guide interest matching.
- Collected 49 catalog-linked PDFs and all 64 files in the linked official Drive tree. Page extraction/OCR covers 1,083 PDF pages; the Drive extractor processed 56 DOCX and 7 PDFs into 15,595 source-linked records, including 9,633 table rows. Raw documents and extracted text remain Git-ignored.
- One Drive QTKD 2021 `.doc` was not converted because Word COM returned access denied. The official QTKD 2021 cohort PDF is collected and extracted separately; equality between the two sources is not assumed.
- Source review found catalog/curriculum code discrepancies (including CNTT and AI) and no separate detailed course plan for `7480201DT` in the public Drive snapshot. Preserve source identifiers and tracks; resolve these gaps before canonical mapping or training. See `data_sources/vku-curricula/PROGRAM_CODE_REVIEW.md`.
- No course records have been imported into Chroma, no synthetic or source-grounded Q&A set has been generated, and no fine-tuning has been run. Extraction metadata and coverage counts do not constitute human validation.

## Step 9 — Select learner context for each chat question (2026-12-11)

- Requirement: use only the current learner's relevant saved information so Qwen can identify the topic they are asking about and personalize recommendations without exposing unrelated profile fields in every turn.
- Updated `VKU_ASSISTANT_RAG_QLORA_SPEC.md`: transcript, skill, roadmap, and interest questions each receive their corresponding bounded fields; explicit personalized recommendations can combine available evidence from those areas; generic and official curriculum lookups receive no unrelated learner profile data.
- Updated `rag_service.py` context selection for transcript/GPA, skill, roadmap, RIASEC, and personalized-advice intents. GPA remains unavailable unless a verified source is added; course grades are never aggregated into GPA. The prompt no longer claims that prior chat turns are present when only the current question and selected profile context are sent.
- Validation: `git diff --check` passed. Unit tests, live Qwen response quality, and browser verification were not run in this change.

## Step 10 — Remove gateway mock fallbacks (2026-12-12)

- Confirmed `cloud_gateway.py` still generated and saved a canned chat response when HPC was unreachable, and generated a three-phase roadmap from hard-coded course templates when roadmap generation failed. These gateway fallbacks contradicted the fail-closed behavior already specified in `rag_service.py`.
- Changed chat streaming to proxy Qwen SSE only. Upstream connection, timeout, and HTTP errors now return an explicit SSE error; the gateway no longer reads the learner profile to invent an answer or appends fallback chat rows.
- Changed roadmap generation to proxy the HPC response only. Upstream errors are returned as HTTP errors, and persistence uses returned values without default course, major, or readiness values. Removed the unused synthetic roadmap template generator.
- Fixed client clarification state: the original VKU question is resent only when the next message identifies one VKU program. A new unrelated question no longer inherits a stale pending clarification; a program-selection retry keeps the original question.
- Replaced sample prompts that asserted `CS402` was Machine Learning or supplied a hard-coded GPA of `2.89` with neutral prompts.
- Refined curriculum intent detection so a bare mention of VKU does not block general certification/project questions behind curriculum retrieval. Official program/course terms and course codes still require cohort/program scoping and reviewed RAG evidence.
- Existing chat history and roadmaps created before this change were not modified; their provenance cannot be determined from the stored rows. No new fallback records are written after this change.
- Validation: Python AST parsing and `git diff --check` passed. Unit tests, live Qwen response quality, and browser verification were not run.

## Step 11 — Align chat stream idle timeouts (2026-12-12)

- The chat UI reported `STREAM_TIMEOUT` after 45 seconds with no SSE bytes, while the HPC-to-Ollama read timeout was 90 seconds and the gateway read timeout was 120 seconds. This let the browser abort before the model's cold load or prompt prefill completed.
- Increased the frontend stream idle timeout to 240 seconds, HPC-to-Ollama timeout to 180 seconds, and gateway-to-HPC timeout to 210 seconds. The backend timeouts are inactivity/read limits, not a cap on the full answer duration; their order leaves room for an upstream timeout error to reach the client.
- Kept the existing Qwen model label and model selection unchanged.
- Validation: Python AST parsing and `git diff --check` passed. Live Qwen generation and browser verification were not run; the local services need restart to load backend changes.
