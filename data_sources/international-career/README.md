# International career and skills references

## O*NET

Use a pinned O*NET database release for occupation titles, RIASEC Career Interest Types, and skills. O*NET 31.0 is the source version recorded on 2026-12-10. Its taxonomy describes the U.S. economy, so treat it as an international reference framework/data source, not as a VKU curriculum or a Vietnam labor-market census. Attribute the U.S. Department of Labor/ETA and O*NET 31.0, link CC BY 4.0, and disclose modifications.

## ESCO

ESCO is the European Commission's multilingual occupation and skills classification; the source page lists v1.2.1. Use it as a complementary terminology/crosswalk reference, not as proof that a specific VKU program teaches a skill.

## Required reviewed artifacts before production use

1. Pin the source release and retain its license/attribution notice.
2. Import the actual occupation and RIASEC/skill data; record file names, row counts, and checksums.
3. Build a reviewed `career_tag_id`/MajorMatch program ↔ source occupation crosswalk. Store the rationale and reviewer; do not generate the crosswalk with Qwen and treat it as truth.
4. Define one transparent scoring method against the sourced RIASEC profiles and evaluate it against a held-out set.
5. Map sourced skills to the six radar axes with explicit source IDs and version. Until then, keep the existing benchmark label as legacy/internal and do not claim international validation.

No source export or reviewed crosswalk is present in this folder yet. `career_reference.template.json` is empty by design.
