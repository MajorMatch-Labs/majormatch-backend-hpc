# Qwen fine-tuning for VKU-focused advising

Status: corrected course-code-disjoint QLoRA training and a 125-example held-out comparison are complete. The adapter is local at `../artifacts/vku-qlora/20261210T222659Z/`; it is not deployed. The comparison improved mechanical exact code/title match from 92.8% to 96.8% and source citation match from 1.6% to 100% on the auto-verified set. This is not a human-reviewed academic accuracy benchmark, and source documents overlap across splits. All 113 VKU source records still require provenance and content review before RAG indexing. See [VKU_ASSISTANT_RAG_QLORA_SPEC.md](./VKU_ASSISTANT_RAG_QLORA_SPEC.md).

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

The source collection is an acquisition/extraction snapshot, not an approved RAG corpus. The SFT set contains 1,200 automatically generated course-code/title examples copied from exact rows in official VKU Drive DOCX sources. Its labels are mechanically checked against source locators and hashes, but have not been reviewed by a person. The corrected 955/120/125 course-code-disjoint split completed 3 epochs / 360 optimizer steps on an RTX 4060 8 GB using 4-bit NF4 QLoRA; validation loss was `8.2463e-05`. A local held-out report compares base Qwen + evidence and QLoRA Qwen + evidence on 125 examples: exact code/title match 92.8% vs 96.8%, citation match 1.6% vs 100%, and evidence-unsupported course-code mentions 1.6% vs 0%. These are automatic scores on unreviewed examples, not a factual-accuracy claim. The source-document overlap and evaluation limitations remain. The adapter has not been exported or deployed.

Never switch the runtime model until a human-reviewed evaluation and source review are complete.
