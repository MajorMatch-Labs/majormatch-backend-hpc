"""Fine-tune a Qwen2.5 adapter with reviewed, source-linked VKU examples."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import math
from datetime import datetime, timezone
from pathlib import Path


BACKEND_DIR = Path(__file__).resolve().parents[1]
SOURCE_DIR = BACKEND_DIR / "data_sources" / "vku-curricula"
DEFAULT_DATA_DIR = SOURCE_DIR / "training" / "local" / "prepared"
DEFAULT_OUTPUT_ROOT = BACKEND_DIR / "artifacts" / "vku-qlora"
DEFAULT_MODEL = "Qwen/Qwen2.5-7B-Instruct"


def _package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def _read_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8-sig") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_runtime():
    try:
        import torch
        from datasets import Dataset
        from peft import LoraConfig
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from trl import SFTConfig, SFTTrainer
    except ImportError as exc:
        raise RuntimeError(
            "QLoRA packages are missing. Use a separate Python 3.10+ environment, install a CUDA-enabled "
            "PyTorch build, then install backend-hpc/requirements-qlora.txt."
        ) from exc
    return torch, Dataset, LoraConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, SFTConfig, SFTTrainer


def _format_rows(rows, tokenizer):
    formatted = []
    for row in rows:
        system_prompt = row.get("system_prompt") or (
            "Bạn là trợ lý học tập MajorMatch. Trả lời tiếng Việt rõ ràng và ngắn gọn. "
            "Với dữ kiện chương trình VKU, chỉ dựa trên nguồn được cung cấp, ghi nguồn tài liệu và vị trí, "
            "hỏi lại khi thiếu chương trình/khóa, và nói rõ khi nguồn không có câu trả lời. "
            "Không suy diễn hướng nghề nghiệp thành mã chương trình VKU."
        )
        evidence_parts = []
        for key, label in (("program_slug", "Chương trình"), ("cohort_year", "Khóa"),
                           ("source_title", "Tài liệu"), ("source_locator", "Vị trí"),
                           ("source_url", "Liên kết nguồn")):
            value = row.get(key)
            if value not in (None, ""):
                evidence_parts.append(f"{label}: {value}")
        if row.get("evidence_text"):
            evidence_parts.append("Trích đoạn nguồn:\n" + row["evidence_text"])
        user_content = str(row["question"]).strip()
        if evidence_parts:
            user_content += "\n\nNGUỒN CTĐT ĐÃ TRUY XUẤT:\n" + "\n".join(evidence_parts)
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        completion = str(row["answer"]).strip() + (tokenizer.eos_token or "")
        formatted.append({"prompt": prompt, "completion": completion})
    return formatted


def train(
    data_dir: Path,
    output_root: Path,
    model_name: str,
    revision: str,
    max_length: int,
    epochs: float,
    min_free_vram_gib: float,
    save_steps: int,
    resume_from_checkpoint: Path | None,
) -> Path:
    train_path = data_dir / "train.jsonl"
    validation_path = data_dir / "validation.jsonl"
    test_path = data_dir / "test.jsonl"
    dataset_manifest_path = data_dir / "dataset_manifest.json"
    for path in (train_path, validation_path, test_path, dataset_manifest_path):
        if not path.is_file():
            raise FileNotFoundError(f"Prepared dataset artifact is missing: {path}")
    dataset_manifest = json.loads(dataset_manifest_path.read_text(encoding="utf-8"))
    if dataset_manifest.get("contains_unapproved_examples") is not False:
        raise ValueError("Refusing to train on examples that have not passed the recorded validation policy.")
    if not dataset_manifest.get("contains_auto_verified_examples") and not dataset_manifest.get("contains_human_approved_examples"):
        raise ValueError("Prepared dataset has no examples with an accepted validation status.")
    allowed_statuses = {"approved", "auto_verified"}
    if set(dataset_manifest.get("example_validation_status_counts", {})) - allowed_statuses:
        raise ValueError("Prepared dataset contains an unsupported validation status.")

    torch, Dataset, LoraConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, SFTConfig, SFTTrainer = _load_runtime()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is not available; QLoRA run was not started.")
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    free_gib = free_bytes / (1024 ** 3)
    if free_gib < min_free_vram_gib:
        raise RuntimeError(
            f"Only {free_gib:.2f} GiB VRAM is free of {total_bytes / (1024 ** 3):.2f} GiB; "
            f"free GPU memory first (required threshold: {min_free_vram_gib:.2f} GiB)."
        )

    train_rows = _read_jsonl(train_path)
    validation_rows = _read_jsonl(validation_path)
    if not train_rows or not validation_rows:
        raise ValueError("Training and validation splits must both contain reviewed examples.")

    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        revision=revision,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        ),
        dtype=torch.float16,
        device_map={"": 0},
        low_cpu_mem_usage=True,
    )
    model.config.use_cache = False

    train_dataset = Dataset.from_list(_format_rows(train_rows, tokenizer))
    eval_dataset = Dataset.from_list(_format_rows(validation_rows, tokenizer))
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = output_root / run_id
    args = SFTConfig(
        output_dir=str(output_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=8,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        fp16=True,
        bf16=False,
        learning_rate=1e-4,
        warmup_steps=max(1, math.ceil((math.ceil(len(train_rows) / 8) * epochs) * 0.05)),
        lr_scheduler_type="cosine",
        optim="paged_adamw_8bit",
        logging_steps=5,
        eval_strategy="epoch",
        save_strategy="steps",
        save_steps=save_steps,
        save_total_limit=2,
        load_best_model_at_end=False,
        max_length=max_length,
        completion_only_loss=True,
        eos_token=tokenizer.eos_token,
        packing=False,
        report_to="none",
        seed=42,
        data_seed=42,
    )
    peft_config = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    class StandardForwardSFTTrainer(SFTTrainer):
        """Use the model's ordinary causal-LM loss instead of TRL's fused-head patch."""

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            inputs["use_cache"] = False
            outputs = model(**inputs)
            loss = outputs.loss
            return (loss, outputs) if return_outputs else loss

    trainer = StandardForwardSFTTrainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        peft_config=peft_config,
    )
    trainer.train(
        resume_from_checkpoint=str(resume_from_checkpoint) if resume_from_checkpoint else None
    )
    evaluation = trainer.evaluate()
    trainer.save_model(str(output_dir / "adapter"))
    tokenizer.save_pretrained(output_dir / "adapter")

    model_revision = getattr(model.config, "_commit_hash", None) or revision
    tokenizer_revision = getattr(tokenizer, "_commit_hash", None) or revision
    run_manifest = {
        "run_id": run_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "base_model": model_name,
        "base_revision": model_revision,
        "tokenizer_revision": tokenizer_revision,
        "dataset_sha256": dataset_manifest["dataset_sha256"],
        "prepared_split_sha256s": {
            "train": _sha256(train_path),
            "validation": _sha256(validation_path),
            "test": _sha256(test_path),
        },
        "dataset_counts": dataset_manifest["example_counts"],
        "dataset_validation_status_counts": dataset_manifest.get("example_validation_status_counts", {}),
        "train_examples": len(train_rows),
        "validation_examples": len(validation_rows),
        "heldout_test_examples": dataset_manifest["example_counts"].get("test", 0),
        "training_config": {
            "epochs": epochs,
            "max_length": max_length,
            "quantization": "4-bit NF4 with double quantization",
            "lora_rank": 8,
            "gradient_accumulation_steps": 8,
            "learning_rate": 1e-4,
            "checkpoint_save_steps": save_steps,
            "forward_loss": "standard_causal_lm",
        },
        "packages": {
            name: _package_version(name)
            for name in ("torch", "transformers", "trl", "peft", "bitsandbytes", "datasets", "accelerate")
        },
        "gpu": torch.cuda.get_device_name(0),
        "validation_metrics": evaluation,
        "resumed_from_checkpoint": str(resume_from_checkpoint) if resume_from_checkpoint else None,
        "serving_model_switched": False,
    }
    (output_dir / "run_manifest.json").write_text(
        json.dumps(run_manifest, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--revision", default="main")
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--min-free-vram-gib", type=float, default=5.5)
    parser.add_argument("--save-steps", type=int, default=25)
    parser.add_argument("--resume-from-checkpoint", type=Path)
    args = parser.parse_args()
    if args.max_length < 128 or args.max_length > 2048:
        parser.error("--max-length must be between 128 and 2048 for this 8 GB VRAM profile.")
    if args.epochs <= 0:
        parser.error("--epochs must be positive.")
    if args.save_steps <= 0:
        parser.error("--save-steps must be positive.")
    if args.resume_from_checkpoint and not args.resume_from_checkpoint.is_dir():
        parser.error("--resume-from-checkpoint must point to a saved checkpoint directory.")
    output_dir = train(
        args.data_dir,
        args.output_root,
        args.model,
        args.revision,
        args.max_length,
        args.epochs,
        args.min_free_vram_gib,
        args.save_steps,
        args.resume_from_checkpoint,
    )
    print(f"QLoRA adapter and run manifest saved at {output_dir}.")


if __name__ == "__main__":
    main()
