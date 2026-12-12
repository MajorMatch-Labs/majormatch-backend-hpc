"""Create a local transcript of the structured-content review of VKU Drive sources."""

import argparse
import csv
import json
import re
import unicodedata
from pathlib import Path

from review_vku_extractions import DEFAULT_MANIFEST, review
from index_vku_documents import _manifest_path


PROGRAM_NAMES = {
    "ATTT": "an toan thong tin", "CNKTMT": "cong nghe ky thuat may tinh",
    "CNTT": "cong nghe thong tin", "CNTrT": "cong nghe truyen thong",
    "FINTECH": "cong nghe tai chinh", "MARKETING": "marketing", "QTKD": "quan tri kinh doanh",
    "TTNT": "tri tue nhan tao",
}
ATTT_COHORT_IN_DRIVE = {
    "drive:1F3rbybe5FRpkmbOwXsdq7eruz4-fkFBk",
    "drive:13ihKrgQpFXIIjTpTCWGa6FuJ4e86KYJI",
}


def fold(value: str) -> str:
    return " ".join("".join(char for char in unicodedata.normalize("NFD", value.casefold().replace("đ", "d"))
                            if not unicodedata.combining(char)).split())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-output", type=Path, required=True)
    parser.add_argument("--report-output", type=Path, required=True)
    parser.add_argument("--review-date", required=True)
    args = parser.parse_args()
    compared = {result["source_key"]: result for result in review()["results"]}
    with DEFAULT_MANIFEST.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames
        source_rows = list(reader)
    decisions = []
    approved = []
    for row in source_rows:
        if row["source_kind"] != "drive_document":
            continue
        result = compared[row["source_key"]]
        identifier = row["source_key"].removeprefix("drive:")
        reason = result["status"]
        if reason == "docx_extract_matches":
            records = _manifest_path(row["extracted_path"]).read_text(encoding="utf-8-sig").splitlines()
            first = fold("\n".join(json.loads(line)["text"] for line in records[:45] if line.strip()))
            program = PROGRAM_NAMES[row["program_slug"]]
            year = row["cohort_year"]
            declared_cohorts = set(re.findall(r"\bkhoa\s+tuyen\s+sinh(?:\s+rieng)?\s+(20\d{2})\b", first))
            catalog_cohort = row["source_key"] in ATTT_COHORT_IN_DRIVE and year in row["source_title"]
            approved_scope = (program in first and (not declared_cohorts or declared_cohorts == {year})
                              and (catalog_cohort or bool(re.search(rf"\b{re.escape(year)}\b", first))))
            if not approved_scope:
                reason = "program_or_cohort_needs_review"
            elif not re.fullmatch(r"[A-Za-z0-9_-]{10,}", identifier) or f"id={identifier}" not in row["source_url"] or not row["source_folder_id"]:
                reason = "drive_provenance_needs_review"
            else:
                reason = "approved_as_published_source"
                row.update(provenance_review_status="approved", content_review_status="approved",
                           reviewed_by="Codex (local structured source review)", reviewed_at=args.review_date,
                           notes="Source and extract hashes verified. DOCX records match OOXML. Program checked against front matter. Preserve original degree, track and program codes. Approval is for source-scoped retrieval only."
                                 + (" Cohort comes from VKU Drive filename; front matter has no confirmation." if catalog_cohort else " Cohort appears in front matter."))
                approved.append(row)
        decisions.append({"source_key": row["source_key"], "source_title": row["source_title"],
                          "cohort": row["cohort_year"], "program": row["program_slug"], "decision": reason,
                          "ocr_or_blank_pages": result.get("ocr_or_blank_pages", [])})
    args.manifest_output.parent.mkdir(parents=True, exist_ok=True)
    with args.manifest_output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(approved)
    args.report_output.write_text(json.dumps(decisions, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Approved {len(approved)} of {len(decisions)} Drive sources; remaining decisions in {args.report_output}")


if __name__ == "__main__":
    main()
