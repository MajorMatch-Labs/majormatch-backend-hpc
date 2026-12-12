"""Generate and verify a real Qwen roadmap through the local web app."""

import argparse
import json
import secrets
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:3000")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    def call(path, data=None, token=None):
        headers = {"Content-Type": "application/json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        request = Request(args.base + path, json.dumps(data).encode() if data is not None else None, headers)
        try:
            with urlopen(request, timeout=150) as response:
                return json.load(response)
        except HTTPError as exc:
            raise RuntimeError(f"{path} HTTP {exc.code}: {exc.read().decode()}") from exc

    student_id = f"LOCAL-ROADMAP-{secrets.token_hex(5).upper()}"
    registration = call("/api/v1/auth/register", {"student_id": student_id, "cohort": "K23",
        "email": f"{student_id}@example.invalid", "password": secrets.token_urlsafe(24), "full_name": "Local Roadmap Check"})
    token = registration["token"]
    try:
        start = time.monotonic()
        roadmap = call("/api/v1/roadmap/generate", {"target_major_id": "SE_FULLSTACK"}, token)
        elapsed = round(time.monotonic() - start, 2)
        saved = call(f"/api/v1/roadmap/{student_id}?major_id=SE_FULLSTACK", token=token)
        assert saved == roadmap
        assert roadmap["curriculum_cohort_year"] == 2023 and len(roadmap["phases"]) == 3
        assert any("1hz_FxxpkIWn5lMjbEgk5QqYpZcSJ9Pe9" in source for source in roadmap["curriculum_sources"])
        courses = [course for phase in roadmap["phases"] for course in phase["recommended_courses"]]
        assert courses and all(course.get("source_url") for course in courses)
        assert all(course.get("source_locator", "").startswith("body.table.") for course in courses)
        assert len({course["course_code"] for course in courses}) == len(courses)
        del roadmap["student_id"]
        args.output.write_text(json.dumps({"elapsed_seconds": elapsed, "roadmap": roadmap}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"PASS Qwen roadmap, {elapsed}s, three phases, {len(courses)} source-linked courses, persisted and re-read")
        print(", ".join(course["course_code"] for course in courses))
    finally:
        call("/api/v1/auth/logout", {}, token)


if __name__ == "__main__":
    main()
