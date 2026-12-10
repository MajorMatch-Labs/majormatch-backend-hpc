"""Validate source-grounded VKU examples and split repeated course facts together."""

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Dict, Iterable, List


BACKEND_DIR = Path(__file__).resolve().parents[1]
SOURCE_DIR = BACKEND_DIR / "data_sources" / "vku-curricula"
DEFAULT_INPUT = SOURCE_DIR / "training" / "local" / "reviewed_examples.jsonl"
DEFAULT_OUTPUT = SOURCE_DIR / "training" / "local" / "prepared"
DEFAULT_SOURCE_REVIEW = SOURCE_DIR / "review" / "SOURCE_REVIEW.csv"
ALLOWED_TYPES = {"grounded_answer", "source_abstention", "clarification", "source_row_extraction"}
PII_PATTERNS = [
    re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE),
    re.compile(r"(?<!\d)(?:\+?84|0)(?:\s|\.)?(?:\d[\s.-]?){8,10}(?!\d)"),
    re.compile(r"\b\d{2}(?:IT|AI|AT|MT)\d{2,4}\b", re.IGNORECASE),
]


def _normalized(text: str) -> str:
    return " ".join(text.split()).casefold()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_source_reviews(path: Path) -> Dict[str, dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return {row["source_key"]: row for row in csv.DictReader(handle) if row.get("source_key")}


def _resolve_manifest_path(value: str) -> Path:
    candidate = Path(value)
    if candidate.is_absolute():
        return candidate
    if value.replace("\\", "/").startswith("data_sources/"):
        return BACKEND_DIR / candidate
    return SOURCE_DIR / candidate


def _source_records(source: dict) -> List[dict]:
    path = _resolve_manifest_path(source["extracted_path"])
    if not path.is_file():
        raise FileNotFoundError(f"Approved source extraction not found: {path}")
    if _sha256(path) != source.get("extracted_sha256", "").strip():
        raise ValueError(f"Extracted source checksum changed for {source.get('source_key', 'unknown source')}.")
    with path.open("r", encoding="utf-8-sig") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _validate_source_example(example: dict, sources: Dict[str, dict], records_cache: dict) -> None:
    source_key = str(example.get("source_key", "")).strip()
    source = sources.get(source_key)
    if not source:
        raise ValueError(f"{example['example_id']}: source_key is absent from the review manifest.")
    auto_verified_row = example["example_type"] == "source_row_extraction"
    if auto_verified_row:
        if example.get("validation_method") != "verbatim_docx_course_row_v1":
            raise ValueError(f"{example['example_id']}: unsupported automatic validation method.")
        if source.get("source_kind") != "drive_document" or source.get("source_format", "").casefold() != "docx":
            raise ValueError(f"{example['example_id']}: automatic row examples are allowed only from VKU Drive DOCX files.")
        if source.get("extraction_status") != "extracted" or not source.get("source_folder_id"):
            raise ValueError(f"{example['example_id']}: source is not a successfully extracted Drive curriculum document.")
        if "drive.google.com" not in source.get("source_url", "").casefold():
            raise ValueError(f"{example['example_id']}: expected a VKU Drive source URL.")
        if f"/drive/folders/{source.get('source_folder_id', '')}" not in source.get("source_page", ""):
            raise ValueError(f"{example['example_id']}: source folder is not linked to its review manifest.")
    else:
        if source.get("provenance_review_status", "").casefold() != "approved" or source.get("content_review_status", "").casefold() != "approved":
            raise ValueError(f"{example['example_id']}: source provenance and content must both be approved.")
        if not source.get("reviewed_by", "").strip() or not source.get("reviewed_at", "").strip():
            raise ValueError(f"{example['example_id']}: source review metadata is incomplete.")
    try:
        cohort = int(example["cohort_year"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{example['example_id']}: cohort_year must be an integer.") from exc
    if str(cohort) != str(source.get("cohort_year", "")).strip():
        raise ValueError(f"{example['example_id']}: example cohort differs from its reviewed source.")
    if example.get("program_slug", "").strip() != source.get("program_slug", "").strip():
        raise ValueError(f"{example['example_id']}: program_slug differs from its reviewed source.")
    expected_split_group = f"{source.get('program_slug', '').strip()}:{cohort}"
    if example.get("split_group", "").strip() != expected_split_group:
        raise ValueError(
            f"{example['example_id']}: source-grounded split_group must be {expected_split_group} "
            "so parallel plans for the same program/cohort stay in one split."
        )

    if source_key not in records_cache:
        raw_path = _resolve_manifest_path(source["source_path"])
        if not raw_path.is_file() or _sha256(raw_path) != source.get("source_sha256", "").strip():
            raise ValueError(f"{example['example_id']}: raw source checksum does not match the review manifest.")
        records_cache[source_key] = _source_records(source)
    records = records_cache[source_key]
    locator = str(example.get("source_locator", "")).strip()
    source_texts = []
    locator_found = False
    for record in records:
        record_locator = str(record.get("source_locator") or "").strip()
        if not record_locator and record.get("page") not in (None, ""):
            record_locator = f"page.{record['page']}"
        if locator == record_locator and (not auto_verified_row or record.get("record_type") == "table_row"):
            locator_found = True
            source_texts.append(str(record.get("text") or ""))
    if not locator_found:
        raise ValueError(f"{example['example_id']}: source_locator does not exist in the extracted source.")
    evidence = _normalized(str(example.get("evidence_text", "")))
    if not evidence or not any(evidence in _normalized(text) for text in source_texts):
        raise ValueError(f"{example['example_id']}: evidence_text is not an exact excerpt from the cited locator.")
    answer = str(example.get("answer", ""))
    source_title = source.get("source_title", "").strip()
    if not source_title or source_title.casefold() not in answer.casefold():
        raise ValueError(f"{example['example_id']}: grounded answer must cite its source title.")
    if auto_verified_row and str(example.get("evidence_text", "")).strip() not in answer:
        raise ValueError(f"{example['example_id']}: row extraction answer must preserve the exact source text.")
    example["source_title"] = source_title
    example["source_url"] = source.get("source_url", "").strip()


def _validate_example(example: dict, sources: Dict[str, dict], records_cache: dict) -> None:
    required = ["example_id", "example_type", "review_status", "validated_by", "validated_at", "split_group", "question", "answer"]
    missing = [field for field in required if not str(example.get(field, "")).strip()]
    if missing:
        raise ValueError(f"Example is missing required values: {', '.join(missing)}")
    if example["example_type"] not in ALLOWED_TYPES:
        raise ValueError(f"{example['example_id']}: unsupported example_type.")
    is_auto_verified = example["example_type"] == "source_row_extraction"
    if is_auto_verified:
        if example["review_status"] != "auto_verified":
            raise ValueError(f"{example['example_id']}: generated row examples must be marked auto_verified.")
        if not example.get("validation_method"):
            raise ValueError(f"{example['example_id']}: auto_verified example is missing validation_method.")
    else:
        if example["review_status"] != "approved":
            raise ValueError(f"{example['example_id']}: only approved examples may enter SFT.")
        if not example.get("reviewed_by", "").strip() or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", example.get("reviewed_at", "")):
            raise ValueError(f"{example['example_id']}: reviewed_at must use YYYY-MM-DD.")
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", example["validated_at"]):
        raise ValueError(f"{example['example_id']}: validated_at must use YYYY-MM-DD.")
    combined_text = "\n".join(str(example.get(key, "")) for key in ("question", "answer", "evidence_text"))
    if any(pattern.search(combined_text) for pattern in PII_PATTERNS):
        raise ValueError(f"{example['example_id']}: possible learner PII is not allowed in training data.")

    if example["example_type"] in {"grounded_answer", "source_abstention", "source_row_extraction"}:
        _validate_source_example(example, sources, records_cache)
    elif not str(example.get("policy_reference", "")).strip():
        raise ValueError(f"{example['example_id']}: clarification examples need a policy_reference.")


def _load_examples(path: Path) -> List[dict]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Reviewed examples not found: {path}. Start from training/examples.schema.json; "
            "the template is not itself training data."
        )
    examples = []
    seen = set()
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                example = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at line {line_number}.") from exc
            example_id = str(example.get("example_id", "")).strip()
            if example_id in seen:
                raise ValueError(f"Duplicate example_id: {example_id}")
            seen.add(example_id)
            examples.append(example)
    return examples


def _independent_group(example: dict, split_strategy: str) -> str:
    course_code = re.sub(r"\s+", "", str(example.get("expected_course_code", ""))).casefold()
    if split_strategy == "course-code" and course_code:
        return f"course-code:{course_code}"
    return f"scenario:{example['split_group'].strip()}"


def split_by_group(examples: List[dict], seed: int, split_strategy: str = "course-code") -> Dict[str, List[dict]]:
    group_by_example = {
        example["example_id"]: _independent_group(example, split_strategy) for example in examples
    }
    groups = sorted(set(group_by_example.values()))
    if len(groups) < 3:
        raise ValueError("Need at least three independent split_group values to keep train/validation/test separate.")
    ordered = sorted(groups, key=lambda group: hashlib.sha256(f"{seed}:{group}".encode("utf-8")).hexdigest())
    test_count = max(1, round(len(ordered) * 0.1))
    validation_count = max(1, round(len(ordered) * 0.1))
    if test_count + validation_count >= len(ordered):
        raise ValueError("Not enough independent split groups to produce all three datasets.")
    group_split = {}
    for group in ordered[:test_count]:
        group_split[group] = "test"
    for group in ordered[test_count:test_count + validation_count]:
        group_split[group] = "validation"
    for group in ordered[test_count + validation_count:]:
        group_split[group] = "train"
    return {
        split: [example for example in examples if group_split[group_by_example[example["example_id"]]] == split]
        for split in ("train", "validation", "test")
    }


def prepare_dataset(
    input_path: Path,
    source_review_path: Path,
    output_dir: Path,
    seed: int = 42,
    split_strategy: str = "course-code",
) -> dict:
    if split_strategy not in {"course-code", "program-cohort"}:
        raise ValueError("split_strategy must be course-code or program-cohort.")
    examples = _load_examples(input_path)
    sources = _read_source_reviews(source_review_path)
    records_cache = {}
    for example in examples:
        _validate_example(example, sources, records_cache)
    splits = split_by_group(examples, seed, split_strategy)
    if not splits["train"] or not splits["validation"] or not splits["test"]:
        raise ValueError("Dataset split is empty; add independently reviewed source groups.")

    output_dir.mkdir(parents=True, exist_ok=True)
    for split, rows in splits.items():
        path = output_dir / f"{split}.jsonl"
        with path.open("w", encoding="utf-8", newline="\n") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    digest = hashlib.sha256(input_path.read_bytes()).hexdigest()
    manifest = {
        "dataset_sha256": digest,
        "input_file": str(input_path),
        "seed": seed,
        "split_strategy": split_strategy,
        "split_group_count": len({_independent_group(example, split_strategy) for example in examples}),
        "example_counts": {split: len(rows) for split, rows in splits.items()},
        "independent_group_counts": {
            split: len({_independent_group(row, split_strategy) for row in rows}) for split, rows in splits.items()
        },
        "source_document_counts": {
            split: len({row.get("source_key", "") for row in rows if row.get("source_key")})
            for split, rows in splits.items()
        },
        "contains_unapproved_examples": False,
        "contains_auto_verified_examples": any(row.get("review_status") == "auto_verified" for row in examples),
        "contains_human_approved_examples": any(row.get("review_status") == "approved" for row in examples),
        "source_validation_methods": sorted({row.get("validation_method", "human-reviewed") for row in examples}),
        "example_validation_status_counts": {
            status: sum(1 for row in examples if row.get("review_status") == status)
            for status in sorted({str(row.get("review_status", "unknown")) for row in examples})
        },
    }
    (output_dir / "dataset_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--source-review", type=Path, default=DEFAULT_SOURCE_REVIEW)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-strategy", choices=("course-code", "program-cohort"), default="course-code")
    args = parser.parse_args()
    manifest = prepare_dataset(args.input, args.source_review, args.output_dir, args.seed, args.split_strategy)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
