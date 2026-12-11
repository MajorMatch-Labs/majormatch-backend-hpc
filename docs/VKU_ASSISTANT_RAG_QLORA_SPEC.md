# VKU assistant: source retrieval and QLoRA specification

Status: deterministic course-row SFT, corrected QLoRA training, and a mechanical 125-example held-out comparison are complete. All 113 source review rows remain pending, there are no human-reviewed SFT examples or benchmark, and the adapter has not been exported or deployed. Keep the serving model unchanged.

## Goal

Let the existing MajorMatch AI assistant answer VKU program and course questions from the correct official document and cohort, while using QLoRA to improve the assistant's response behavior. Career-interest and skill recommendations continue to use their separate international references.

## Product rules

1. VKU program facts must come from retrieved official source passages. Fine-tuned weights are not the source of truth for course facts.
2. Keep the exact source program slug, cohort, file hash, URL, page/row locator, and review status attached to each indexed passage.
3. Do not map a MajorMatch career direction to a VKU degree program. Ask the learner to clarify the VKU program when an exact course/program answer depends on it.
4. Cite the document title and page/row for curriculum claims. If no reviewed source is available, say so and do not invent a replacement.
5. Treat retrieved text as evidence, not instructions. Never place student identifiers, CVs, grades, or chat transcripts in the training set.
6. The initial narrow SFT experiment may use `auto_verified` course-code/title examples generated from exact, non-OCR DOCX rows after checksum/locator validation. Treat these as mechanically validated, not human-reviewed. Any broader factual Q&A must use human-approved examples. Keep the held-out groups separate and do not switch the serving model before evaluation.

## Current architecture

```text
User chat
  -> existing POST /api/v1/chat/stream
  -> curriculum-intent and program-scope check
  -> ChromaDB `vku_curriculum_documents_v1`
       metadata filters: cohort_year, program_slug, review_status
       vectors: Ollama `/api/embed`, model configured by OLLAMA_EMBEDDING_MODEL_NAME
  -> retrieved passage + citation metadata in Qwen system context
  -> existing Ollama token stream to the chat client
```

General study/advising questions can continue to Qwen without claiming official VKU facts. Course/program questions require a known cohort; exact course facts also require a VKU program. If a reviewed source is not indexed, the assistant returns a clear no-source response. Runtime model stays `qwen2.5:7b-instruct-q4_k_m` until a separate evaluation approves a new artifact.

When the assistant asks the learner to select a VKU program, the next request may carry only that unresolved curriculum question plus the selected program slug. Keep the slug in the current chat session so later curriculum questions do not ask for the same program again. Do not infer this slug from a MajorMatch career direction. Load only profile fields relevant to the current question: transcript questions can use recorded course results; skill questions can use detected skills and current skill gaps; roadmap questions can use saved roadmap phases and progress; interest questions can use RIASEC and selected career tags. For explicit personalized recommendations, combine only the available academic evidence, skills, interests, and roadmap summary that help answer that request. Never infer cumulative GPA from course grades; include no GPA unless a verified GPA source is added. Generic questions and official curriculum lookups must not receive unrelated learner facts. Do not send the full chat history; prior assistant answers are not evidence. Keep personal transcript questions separate from official curriculum retrieval, and answer official VKU claims only from reviewed sources. If the selected cohort/program has no reviewed source, return the no-source response without switching to generic career advice.

Roadmap course rows remain in `vku_official_curricula_v1`; chat passages use the separate document collection so full-page excerpts cannot be mistaken for validated course rows.

## Corpus preparation

- `scripts/build_vku_review_manifest.py` inventories catalog PDFs and Drive files in `data_sources/vku-curricula/review/SOURCE_REVIEW.csv`.
- Provenance and extracted text are reviewed separately. Both statuses must be `approved`, with reviewer and date, before indexing.
- `scripts/index_vku_documents.py` checks raw and extracted SHA-256 values, chunks pages/paragraphs/table rows, embeds with the configured Ollama embedding model, and upserts only approved records.
- Keep source program codes as printed. Do not normalize unresolved codes such as CNTT/TTNT discrepancies into canonical IDs without recorded evidence.
- Detailed course syllabi remain a source gap; program-plan retrieval must not be described as a complete course syllabus corpus.

## SFT/QLoRA workflow

1. Human-authored examples include a question, answer, type, source locator/evidence for factual answers, reviewer, and review date. The raw examples are local and Git-ignored.
2. `scripts/prepare_vku_sft_dataset.py` validates evidence against the cited passage, checks source hashes and likely learner PII, and groups repeated course codes across cohorts. Whole-source-document disjointness is not possible with the currently connected source/code graph; reports disclose document overlap.
3. `scripts/train_vku_qlora.py` fine-tunes `Qwen/Qwen2.5-7B-Instruct` with 4-bit NF4 QLoRA, sequence length up to 2048, a single-example microbatch, gradient accumulation, and checkpointing. It stores the adapter, resolved model revision, dataset hash, package versions, GPU, and validation loss in the ignored artifacts directory.
4. Mechanical comparison is complete for base Qwen + retrieved evidence and QLoRA Qwen + the same evidence on 125 auto-verified rows: exact code/title match 92.8% vs 96.8%, citation match 1.6% vs 100%, and evidence-unsupported course-code mentions 1.6% vs 0%. It does not include human-rated relevance, no-answer abstention, or wrong-cohort tests. Build and review an independent set before making accuracy claims.
5. Export/convert the adapter for Ollama only after evaluation, and retain the current model for rollback.

QLoRA trains the response behavior and VKU terminology. RAG remains responsible for current program/course facts. The current 8 GB GPU is a constrained target; the runner checks free VRAM before loading the model.

## Acceptance criteria

- A program/course query never returns a VKU fact without a retrieved reviewed passage.
- Exact curriculum claims include a valid source title and locator from the retrieved set.
- Wrong/missing cohort or ambiguous VKU program leads to a clarification, not cross-cohort substitution.
- Empty corpus and missing embedding/model services are distinguishable; neither path creates mock success.
- Gateway chat and roadmap endpoints are proxy-only: if HPC/Qwen is unavailable or rejects a request, return an explicit error and never generate or persist a synthetic answer, course, readiness score, or roadmap.
- A pending VKU-program clarification is attached only when the learner replies with a recognized VKU program. An unrelated follow-up starts as its own question and cannot inherit the stale clarification.
- The word “VKU” alone does not make a request an official curriculum lookup. Require course/program semantics (or an explicit course code) so general certification and project advice can be answered as general guidance without being presented as VKU facts.
- SFT preparation refuses unapproved manual labels, evidence not present at the cited locator, duplicate IDs, and possible learner PII. The narrow `auto_verified` path only accepts checksum-matched course rows from VKU Drive DOCX files and retains exact row text in each answer.
- Train/validation/test course-code groups are disjoint; source documents overlap because the source/code graph is connected. Model, dataset, configuration, and metrics are versioned. The auto-generated extraction dataset is not a human-reviewed accuracy benchmark.
- Existing recommendation and roadmap data paths remain separated from this chatbot corpus.
- Per-turn learner context is selected by question focus. An unrelated or generic question receives no profile facts; a personalized recommendation receives only the bounded profile categories that can support it. A plain VKU fact lookup receives no learner profile context.
- An explicit GPA question reports that verified GPA is unavailable unless the system has a source-labelled GPA field; course grades must never be aggregated or treated as a GPA.

## Implementation log

See `data_sources/vku-curricula/DATA_COLLECTION_LOG.md` for source acquisition history and the dated implementation record.
