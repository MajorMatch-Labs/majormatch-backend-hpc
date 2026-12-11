# VKU program-code reconciliation

Status: source review required before assigning a canonical program ID or generating training labels. This file records what the official catalog and collected curriculum documents say; it does not decide which source is correct.

## Observed discrepancies

| Program / track | Official catalog entry | Code shown in collected curriculum sources | Evidence and handling |
| --- | --- | --- | --- |
| Information Technology, engineering | `7480201` | Multiple VKU curriculum documents from 2020–2026 show `7840201`. | The catalog lists `7480201`; the [official 2025 CNTT PDF](https://daotao.vku.udn.vn/uploads/CTDT/CNTT/2025/CTDT_CNTT_KS25.pdf#page=1) shows `7840201`. Preserve both values with source and cohort until VKU confirms the relationship. |
| Information Technology, bachelor's | `7480201B` | Collected DOCX files show `7840201B` (case varies in text). | Do not normalize the prefix or map by code alone. Retain degree level and cohort. |
| Game Technology, CNTT track | Not listed as a separate row in the 11-entry catalog | The [VKU 2025 Game curriculum PDF](https://daotao.vku.udn.vn/uploads/CTDT/CNTT/2025/CTDT_CNTT_Game_KS25.pdf#page=1) shows `7840201GT`. | Keep it as a distinct track. Reconcile its code with the current catalog/admissions nomenclature before canonical mapping. |
| Artificial Intelligence | Catalog entry `7480107` | VKU's 2023–2025 AI curricula show `7480207`. | The [official 2025 TTNT PDF](https://daotao.vku.udn.vn/uploads/CTDT/TTNT/2025/CTDT_TTNT_KS25.pdf#page=1) shows `7480207`; preserve the source value and request confirmation before mapping to the catalog ID. |
| AI, Data Analytics specialization | Catalog entry `7480107`; the official admissions reference uses specialization code `7480107DA`. | The collected 2025/2026 specialization DOCX has placeholder `xxxxx` in its code field. | Treat the track as distinct and the document code as unresolved; do not train on the placeholder as an identifier. |
| Business Administration, Digital Entertainment and Media specialization | Catalog entry `7340101` | The 2026 specialization DOCX shows `7340101DE`. | Preserve the track label and exact source code. Confirm whether this is an internal specialization code or a separate current identifier. |
| CNTT bachelor's with enterprise cooperation | The [official catalog](https://daotao.vku.udn.vn/ctdt) lists `7480201DT`. | No separate detailed course-plan file was found in the public Drive snapshot. VKU's [program information page](https://vku.udn.vn/dao-tao/information-technology-special/) gives 126 credits and four years/eight semesters, but its header says `7480108DT` while the body says `7480201DT`. | Keep the official catalog entry and page discrepancy as separate evidence. Neither resolves the missing course-by-course plan or the inconsistent page code. Do not substitute a regular CNTT plan until VKU confirms the program's detailed curriculum. |

The official catalog currently lists 11 program/code rows. The curriculum folder has multiple degree variants and tracks under parent folders, so `program_slug + year` or code-only deduplication would merge distinct plans. Keep at least `source_file_id`, exact source title, cohort, degree, track, and the code as printed in the source. Add a canonical MajorMatch ID only after review.

## Review decisions needed

1. Ask VKU or verify current official decrees for the CNTT and AI code differences.
2. Confirm whether subcodes such as `7840201GT`, `7480107DA`, and `7340101DE` are current program codes or track identifiers.
3. Ask VKU to confirm the conflicting codes on the official CNTT special page (`7480108DT` in its header, `7480201DT` in its body) and obtain the detailed curriculum for `7480201DT`, or document that course-level coverage is unavailable. The page's 126 credits and four years/eight semesters are high-level facts only.
4. Compare same-year catalog PDFs and Drive DOCX/DOC versions before selecting a current source of record.

Until those decisions are recorded, retrieval can cite the exact source document and cohort, but training labels and normalized-code claims should not be produced.
