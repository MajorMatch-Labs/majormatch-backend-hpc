# MajorMatch verified data sources

This directory holds source manifests, import templates, and reviewed source-derived records for career references and VKU curricula. Raw source datasets are not bundled yet. Do not add generated examples or learner records here.

## Separation of responsibilities

| Product capability | Evidence source | Must not be used for |
|---|---|---|
| Career-interest exploration | International occupational-interest/skills references (O*NET; ESCO as a complementary taxonomy) and the project's clearly identified RIASEC questionnaire | VKU course catalog as career taxonomy or as a skill benchmark |
| Skills benchmark | Versioned international skills references, with an explicit crosswalk to MajorMatch capability axes | Student evidence or official VKU learning outcomes unless the curriculum explicitly states them |
| Roadmap and academic chatbot | Official VKU curriculum documents, selected by program and cohort | Career-interest scoring or claims about learner mastery |

The current 10-question RIASEC questionnaire is project-authored and is not documented as a validated O*NET instrument. O*NET and ESCO are source frameworks/data references; they do not automatically validate the project's questionnaire or the crosswalk to its UI majors.

## Current source status

- O*NET 31.0 files are available from the official Resource Center under CC BY 4.0. The Career Interest Types file contains RIASEC profiles by O*NET-SOC occupation. Attribution and modification notices are required. No downloaded O*NET file or reviewed occupation-to-MajorMatch crosswalk is currently packaged here.
- ESCO v1.2.1 is the European Commission's multilingual occupation/skill classification. No ESCO export or reviewed crosswalk is currently packaged here.
- VKU's official program catalog lists IT cohorts 2017–2025, AI cohorts 2023–2025, and Communication Technology cohorts 2024–2025. A cohort/program is usable only after its own curriculum is imported and reviewed. The 2023 IT curriculum note covers two course rows only.
- The Chroma collection `vku_official_curricula_v1` is intentionally separate from the old sample collection. Until records are imported, roadmap and chat endpoints return a source/data error instead of fabricating an answer.
- Existing backend `MAJOR_BENCHMARKS` remain legacy internal configuration. They must not be called O*NET, ESCO, VKU, or internationally validated benchmarks.

## Source links checked 2026-12-10

- [O*NET Database 31.0](https://www.onetcenter.org/database.html) — occupation, skills, and Career Interest Types files.
- [O*NET 31.0 database license](https://www.onetcenter.org/license_db.html) — CC BY 4.0 attribution and change-notice conditions.
- [ESCO overview](https://esco.ec.europa.eu/en/about-esco) — official version, multilingual skills and occupations.
- [VKU official program catalog](https://daotao.vku.udn.vn/chuong-trinh-dao-tao/1.html) — available programs and cohorts.
- [VKU IT engineering curriculum, cohort 2023](https://daotao.vku.udn.vn/uploads/CTDT/CNTT/2023/CTDT_CNTT_KS23.pdf) — limited course evidence documented separately.

## Import rules

1. Record source URL, title, version/cohort, retrieval date, license, and reviewer for every source-derived artifact.
2. Keep the original data file and a transformation/change log outside the runtime collection; commit only when redistribution terms and file size are checked.
3. A VKU course record must include exact cohort, program ID/name, code, title, credits, prerequisites, official source URL, and page/section.
4. Never infer skills from a course title. Import learning outcomes only if an official source states them, and keep that evidence separate from a learner's transcript.
5. Do not index a cohort until the full cohort document has been reviewed and the record count/source coverage is recorded.
6. Do not use generated Q&A as fine-tuning truth. Training examples must point to human-reviewed source spans and be split by source for evaluation.

## File map

- `vku-curricula/curriculum_records.template.csv` — empty import template; contains no example records.
- `vku-curricula/README.md` — cohort source collection workflow.
- `international-career/README.md` — O*NET/ESCO data and crosswalk workflow.
- `international-career/career_reference.template.json` — empty normalized reference structure.
