"""Compare base Qwen and a QLoRA adapter on the held-out VKU extraction set."""

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List


BACKEND_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = BACKEND_DIR / "data_sources" / "vku-curricula" / "training" / "local" / "prepared"
DEFAULT_OUTPUT_ROOT = BACKEND_DIR / "artifacts" / "vku-qlora-evaluation"
DEFAULT_MODEL = "Qwen/Qwen2.5-7B-Instruct"
COURSE_CODE_RE = re.compile(r"\b[A-Z]{2,5}\s?\d{3,5}\b", re.IGNORECASE)
SOURCE_CITATION_RE = re.compile(r"\[Nguồn:[^\]]*\]", re.IGNORECASE)


def _read_rows(path: Path) -> List[dict]:
    rows = []
    with path.open("r", encoding="utf-8-sig") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _normalize(value: str) -> str:
    return " ".join(value.casefold().split())


def _course_codes(value: str) -> set[str]:
    return {code.upper().replace(" ", "") for code in COURSE_CODE_RE.findall(value)}


def _score_prediction(prediction: dict, row: dict) -> dict:
    answer = str(prediction.get("answer", ""))
    expected_code = str(row.get("expected_course_code", "")).strip()
    expected_title = str(row.get("expected_course_title", "")).strip()
    source_title = str(row.get("source_title", "")).strip()
    locator = str(row.get("source_locator", "")).strip()
    answer_body = SOURCE_CITATION_RE.sub("", answer)
    code_mentions = _course_codes(answer_body)
    evidence_codes = _course_codes(str(row.get("evidence_text", "")))
    if expected_code:
        evidence_codes.add(expected_code.upper().replace(" ", ""))

    prediction["fact_exact_match"] = bool(expected_code and expected_title)
    prediction["fact_exact_match"] = prediction["fact_exact_match"] and (
        expected_code.casefold() in answer.casefold()
        and _normalize(expected_title) in _normalize(answer)
    )
    prediction["citation_match"] = bool(source_title and locator) and (
        source_title.casefold() in answer.casefold()
        and locator.casefold() in answer.casefold()
    )
    prediction.pop("unexpected_course_codes", None)
    prediction["unsupported_course_codes"] = sorted(code_mentions - evidence_codes)
    return prediction


def _generate(model, tokenizer, rows: List[dict], torch, label: str, on_progress=None) -> List[dict]:
    predictions = []
    for index, row in enumerate(rows, start=1):
        system_prompt = row.get("system_prompt") or (
            "Bạn là trợ lý học tập MajorMatch. Trả lời tiếng Việt rõ ràng và ngắn gọn. "
            "Với dữ kiện chương trình VKU, chỉ dựa trên nguồn được cung cấp, ghi nguồn tài liệu và vị trí, "
            "hỏi lại khi thiếu chương trình/khóa, và nói rõ khi nguồn không có câu trả lời. "
            "Không suy diễn hướng nghề nghiệp thành mã chương trình VKU."
        )
        evidence_parts = []
        for key, field_label in (("program_slug", "Chương trình"), ("cohort_year", "Khóa"),
                           ("source_title", "Tài liệu"), ("source_locator", "Vị trí"),
                           ("source_url", "Liên kết nguồn")):
            value = row.get(key)
            if value not in (None, ""):
                evidence_parts.append(f"{field_label}: {value}")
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
        input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(model.device)
        with torch.inference_mode():
            output_ids = model.generate(
                input_ids=input_ids,
                max_new_tokens=160,
                do_sample=False,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.eos_token_id,
            )
        generated = output_ids[0, input_ids.shape[-1]:]
        answer = tokenizer.decode(generated, skip_special_tokens=True).strip()
        predictions.append(_score_prediction({
            "example_id": row["example_id"],
            "answer": answer,
        }, row))
        if on_progress is not None:
            on_progress(predictions)
        if index % 10 == 0 or index == len(rows):
            print(f"{label}: generated {index}/{len(rows)} held-out answers", flush=True)
    return predictions


def _metrics(predictions: List[dict]) -> dict:
    count = len(predictions)
    return {
        "example_count": count,
        "fact_exact_match_rate": sum(row["fact_exact_match"] for row in predictions) / count if count else 0.0,
        "citation_match_rate": sum(row["citation_match"] for row in predictions) / count if count else 0.0,
        "unsupported_course_code_rate": sum(bool(row["unsupported_course_codes"]) for row in predictions) / count if count else 0.0,
    }


def rescore_report(report_path: Path, data_dir: Path) -> Path:
    """Recalculate deterministic metrics for a saved comparison without loading a model."""
    test_path = data_dir / "test.jsonl"
    if not report_path.is_file() or not test_path.is_file():
        raise FileNotFoundError("Both the saved report and prepared test.jsonl must exist.")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    rows_by_id = {row["example_id"]: row for row in _read_rows(test_path)}
    for prediction_key, metric_key in (
        ("base_qwen_with_retrieved_evidence", "base_qwen_with_retrieved_evidence"),
        ("qlora_qwen_with_retrieved_evidence", "qlora_qwen_with_retrieved_evidence"),
    ):
        predictions = report["predictions"][prediction_key]
        for prediction in predictions:
            row = rows_by_id.get(prediction.get("example_id"))
            if row is None:
                raise ValueError(f"Example {prediction.get('example_id')} is not in the prepared test split.")
            _score_prediction(prediction, row)
        report["metrics"][metric_key] = _metrics(predictions)
    report["warning"] = (
        "Mechanical scores on auto-verified examples are not a human-reviewed academic accuracy benchmark. "
        "Unsupported course codes exclude citation metadata and allow codes present in the retrieved evidence."
    )
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report_path


def evaluate(data_dir: Path, adapter_path: Path, model_name: str, output_root: Path) -> Path:
    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    except ImportError as exc:
        raise RuntimeError("The QLoRA environment is missing PyTorch/PEFT/Transformers dependencies.") from exc
    if not adapter_path.is_dir():
        raise FileNotFoundError(f"Adapter directory not found: {adapter_path}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is not available; held-out evaluation was not started.")

    test_path = data_dir / "test.jsonl"
    manifest_path = data_dir / "dataset_manifest.json"
    if not test_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError(f"Held-out split or dataset manifest is missing under {data_dir}.")
    dataset_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = _read_rows(test_path)
    if not rows:
        raise ValueError("Held-out test split is empty.")
    source_keys_by_split = {
        split: {row.get("source_key") for row in _read_rows(data_dir / f"{split}.jsonl") if row.get("source_key")}
        for split in ("train", "validation", "test")
    }
    source_sets = list(source_keys_by_split.values())
    source_documents_overlap = any(
        source_sets[left] & source_sets[right]
        for left in range(len(source_sets))
        for right in range(left + 1, len(source_sets))
    )
    output_root.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    partial_path = output_root / f"{run_id}.partial.json"
    output_path = output_root / f"{run_id}.json"

    def save_partial(stage: str, base_rows=None, adapter_rows=None):
        partial_path.write_text(
            json.dumps({
                "run_id": run_id,
                "stage": stage,
                "base_predictions": base_rows or [],
                "adapter_predictions": adapter_rows or [],
            }, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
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
    model.eval()
    base_predictions = _generate(
        model, tokenizer, rows, torch, "base", on_progress=lambda partial: save_partial("base", partial)
    )
    save_partial("base_complete", base_predictions)
    model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    adapter_predictions = _generate(
        model,
        tokenizer,
        rows,
        torch,
        "adapter",
        on_progress=lambda partial: save_partial("adapter", base_predictions, partial),
    )
    report = {
        "run_id": run_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "base_model": model_name,
        "adapter_path": str(adapter_path),
        "dataset_sha256": dataset_manifest.get("dataset_sha256"),
        "split_strategy": dataset_manifest.get("split_strategy", "legacy-program-cohort"),
        "heldout_split_group_count": dataset_manifest.get("independent_group_counts", {}).get("test"),
        "source_documents_overlap_splits": source_documents_overlap,
        "heldout_examples_are_human_reviewed": dataset_manifest.get("contains_human_approved_examples", False),
        "warning": "Mechanically validated row extraction results are not a human-reviewed academic accuracy benchmark.",
        "metrics": {
            "base_qwen_with_retrieved_evidence": _metrics(base_predictions),
            "qlora_qwen_with_retrieved_evidence": _metrics(adapter_predictions),
        },
        "predictions": {
            "base_qwen_with_retrieved_evidence": base_predictions,
            "qlora_qwen_with_retrieved_evidence": adapter_predictions,
        },
    }
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    partial_path.unlink(missing_ok=True)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--rescore-report", type=Path, help="Recompute deterministic metrics for an existing report without loading Qwen.")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    args = parser.parse_args()
    if args.rescore_report:
        output = rescore_report(args.rescore_report, args.data_dir)
    else:
        if not args.adapter:
            parser.error("--adapter is required unless --rescore-report is provided.")
        output = evaluate(args.data_dir, args.adapter, args.model, args.output_root)
    print(f"Held-out comparison report saved at {output}.")


if __name__ == "__main__":
    main()
