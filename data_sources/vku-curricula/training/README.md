# VKU assistant fine-tuning data

This folder tracks the schema and workflow only. Generated examples and prepared datasets belong in the Git-ignored `local/` directory.

Fine-tuning teaches Qwen how to use retrieved VKU evidence: ask for a missing program/cohort, answer in concise Vietnamese, cite the provided source, and abstain when the source does not support an answer. It is not the authoritative store for course facts; the assistant retrieves those facts from the versioned corpus.

## Validation rules

- The initial experiment is generated deterministically from course-code/title table rows in source-hashed VKU Drive DOCX files. Each Q&A preserves the exact source row and citation; no model generates labels, and OCR/PDF rows are excluded.
- Manually authored examples must be checked against an official VKU passage; do not use generated model answers as labels.
- Grounded answers and abstentions must name an approved source, cohort, program slug, and exact page/row locator.
- The preparation script checks exact evidence, source hashes, document type, citation, and source-level approval for manually authored examples. Deterministic examples use `auto_verified`; this means the row copy and metadata checks passed, not that a person reviewed the curriculum facts.
- Clarification examples teach policy and must cite the policy section they implement. They must not invent program/course facts.
- Keep student IDs, names, CVs, grades, chat logs, and other learner data out of this dataset.
- For course-row SFT, split by normalized course code so the same code across program/cohort documents cannot leak between train, validation, and test. The source-level `split_group` remains `PROGRAM:COHORT` and is still validated. Non-course policy examples fall back to their scenario group.
- A source document may still contribute different course codes to different splits because the current source/code relationship graph is one connected component. The evaluation prompt supplies each exact cited row, while the held-out course codes themselves never appear in train; this checks evidence extraction on unseen course facts, not whole-document generalization.

## Workflow

1. Review the document in `../review/SOURCE_REVIEW.csv`. Set provenance and content review to `approved` only after checking the original source and extracted text. Fill reviewer and date before indexing RAG material.
2. Add source-grounded examples to the local file `local/reviewed_examples.jsonl` using `examples.schema.json`.
3. Generate the deterministic course-code/title extraction examples from the collected DOCX sources, then prepare train, validation, and held-out test files:

   ```powershell
   python scripts/generate_vku_sft_rows.py --max-examples 1200
   python scripts/prepare_vku_sft_dataset.py --input data_sources/vku-curricula/training/local/generated_rows.jsonl --split-strategy course-code
   ```

   This first run teaches a narrow source-row extraction behavior. It is not a human-reviewed factual evaluation set and must not be presented as proof of improved curriculum accuracy.

4. Run QLoRA from a separate Python environment after installing the optional packages in `backend-hpc/requirements-qlora.txt` and a CUDA-enabled PyTorch build:

   ```powershell
   python scripts/train_vku_qlora.py
   ```

5. Compare the base model and adapter on the exact same held-out prompts:

   ```powershell
   python scripts/evaluate_vku_qlora.py --adapter artifacts/vku-qlora/<run-id>/adapter
   ```

   The report is stored under the ignored `backend-hpc/artifacts/vku-qlora-evaluation/` path. Its mechanically validated scores do not replace a human-reviewed factual evaluation.

The script saves only an adapter and a run manifest under the ignored `backend-hpc/artifacts/vku-qlora/` path. The app continues using its current Ollama model until a separate evaluation and deployment decision.

`examples.template.jsonl` shows the record shape. It is deliberately not a training example.
