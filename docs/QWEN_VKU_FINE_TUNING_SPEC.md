# Qwen fine-tuning for VKU-focused advising

Status: the QLoRA pipeline and held-out comparison script are implemented; a narrow, deterministic 1,200-example DOCX course-code/title dataset is prepared. These examples are machine-validated, not human-reviewed. An initial Python 3.14/PyTorch 2.13 run failed with a CUDA launch error; Transformers 5.27 also attempted an unverified third-party kernel and was stopped. A Python 3.12/PyTorch 2.8 fused-loss retry failed at step 127 with `CUBLAS_STATUS_EXECUTION_FAILED`. The checkpointed standard causal-LM-loss retry reached step 140 and completed epoch-one validation; however, the old program/cohort split allowed repeated course codes across splits, so that validation is not independent and the run was stopped. The split utility now groups repeated course codes across all cohorts. Different rows from a source document can still occur across splits because the current source/code relationship graph is one connected component; this limitation is disclosed. Corrected-dataset training and held-out comparison remain pending. See [VKU_ASSISTANT_RAG_QLORA_SPEC.md](./VKU_ASSISTANT_RAG_QLORA_SPEC.md).

## Goal

Fine-tune the current Qwen instruct model to answer VKU curriculum and MajorMatch advising questions across the supported VKU cohorts in concise, relevant Vietnamese. The model should distinguish verified VKU facts from international career-interest references, cite the supplied source context where available, and say when the source does not contain an answer.

Fine-tuning is for response behavior and domain terminology. Exact, versioned curriculum facts should continue to come from retrieved official source documents at inference time; fine-tuning alone is not a reliable source of current facts.

## Data requirements

- For VKU academic answers, use only official VKU curriculum documents and course descriptions for the declared cohort. Keep international career-interest/skills references in a separate corpus and retrieval namespace; never use VKU course descriptions as career taxonomy or skill benchmarks.
- Record the VKU program and cohort on every curriculum training example. Never answer a cohort-specific course question from a different cohort's document.
- Keep career taxonomy/skill benchmark examples linked to a pinned international source release (such as O*NET or ESCO), with a separately reviewed crosswalk where a source occupation is mapped to a MajorMatch UI direction.
- Keep each training example linked to a source identifier and page/row. Store the source text needed to verify the answer.
- Include answerable questions, questions that require clarification, and questions whose correct answer is “not specified in the source.”
- Do not generate the training corpus from unreviewed LLM answers. Do not include student names, IDs, CVs, transcripts, or other personal data.
- Keep a frozen evaluation set with repeated course codes grouped together across cohorts. The current source/code relationship graph connects the collected documents into one component, so a simultaneous whole-document and fact-disjoint split is not possible from this corpus; document overlap must be disclosed, and a separate human-reviewed academic evaluation is still required.
- Version the VKU corpus by program and cohort and record who reviewed each fact. Version international occupational sources and crosswalks separately.

## Training approach

- Start from the Hugging Face Qwen instruct checkpoint corresponding to the deployed Qwen family; do not attempt to train from scratch or train directly on the serving-only Q4 GGUF artifact.
- Use supervised fine-tuning with LoRA/QLoRA (for example, Hugging Face TRL plus PEFT) and save the adapter, base-model revision, tokenizer revision, dataset version, and training configuration.
- Export a deployment artifact compatible with Ollama and update the configured runtime model only after evaluation.
- Keep the current base model available for an A/B comparison and rollback.

## Evaluation and acceptance

Compare the base model, base model with retrieval, and fine-tuned model with the same frozen prompts and inputs. Split evaluation by source document and cohort. Record exact fact accuracy for course code/title/credits/prerequisite/program direction, citation/source accuracy, unsupported-claim rate, abstention accuracy for out-of-scope or wrong-cohort questions, and answer relevance/conciseness. Evaluate the international career-reference path separately from curriculum Q&A.

Do not claim the fine-tuned model is more accurate unless held-out results improve over the base-model baseline without increasing unsupported claims. Exact curriculum fields must match their source; questions not answerable from the supplied source must be declined or qualified. Model unavailability must continue to return an error rather than mock data.

## Current readiness

The source collection is an acquisition/extraction snapshot, not an approved RAG corpus. The initial SFT experiment contains 1,200 automatically generated course-code/title examples copied from exact rows in official VKU Drive DOCX sources. Its labels are mechanically checked against source locators and hashes, but have not been reviewed by a person; it is only a narrow pipeline experiment, not a factual-accuracy result. The RTX 4060 has 8 GB VRAM; the runner uses constrained 4-bit QLoRA settings and checks available VRAM before starting. The Python 3.12/CUDA PyTorch training environment is active; no completed adapter is available yet.

Never switch the runtime model until the held-out comparison in this specification is complete.
