# Qwen fine-tuning for VKU-focused advising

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
- Keep a frozen evaluation set split by document/source, so paraphrases from the same curriculum page cannot leak between train and evaluation.
- Version the VKU corpus by program and cohort and record who reviewed each fact. Version international occupational sources and crosswalks separately.

## Training approach

- Start from the Hugging Face Qwen instruct checkpoint corresponding to the deployed Qwen family; do not attempt to train from scratch or train directly on the serving-only Q4 GGUF artifact.
- Use supervised fine-tuning with LoRA/QLoRA (for example, Hugging Face TRL plus PEFT) and save the adapter, base-model revision, tokenizer revision, dataset version, and training configuration.
- Export a deployment artifact compatible with Ollama and update the configured runtime model only after evaluation.
- Keep the current base model available for an A/B comparison and rollback.

## Evaluation and acceptance

Compare the base model, base model with retrieval, and fine-tuned model with the same frozen prompts and inputs. Split evaluation by source document and cohort. Record exact fact accuracy for course code/title/credits/prerequisite/program direction, citation/source accuracy, unsupported-claim rate, abstention accuracy for out-of-scope or wrong-cohort questions, and answer relevance/conciseness. Evaluate the international career-reference path separately from curriculum Q&A.

Do not claim the fine-tuned model is more accurate unless held-out results improve over the base-model baseline without increasing unsupported claims. Exact curriculum fields must match their source; questions not answerable from the supplied source must be declined or qualified. Model unavailability must continue to return an error rather than mock data.

## Not yet authorized by this specification

This document defines a training plan only. A model has not been fine-tuned, no training dataset has been assembled, and runtime model configuration must not be switched until the verified multi-cohort corpus, reviewed source-backed examples, compute environment, held-out evaluation, and artifact are ready. The current local GPU has 8 GB VRAM; feasibility for Qwen 7B QLoRA is not established and must be measured before committing to that run.
