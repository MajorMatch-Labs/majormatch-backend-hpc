"""Exercise real compute and SSE through a Gateway connected to a local SQS emulator."""

import argparse
import json
from pathlib import Path
import secrets
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:3000")
    parser.add_argument("--pdf", required=True, type=Path)
    args = parser.parse_args()

    def api(path, body=None, token=None, code=200, content_type="application/json"):
        if isinstance(body, dict):
            body = json.dumps(body).encode()
        headers = {"Content-Type": content_type}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        request = Request(args.base + path, body, headers)
        try:
            with urlopen(request, timeout=30) as response:
                assert response.status == code, response.status
                return response.read().decode(), response.headers.get("X-Request-ID")
        except HTTPError as exc:
            assert exc.code == code, (path, exc.code, exc.read().decode())
            return exc.read().decode(), exc.headers.get("X-Request-ID")

    def account():
        sid = "LOCAL-QUEUE-" + secrets.token_hex(5).upper()
        body, _ = api("/api/v1/auth/register", {
            "student_id": sid, "email": f"{sid}@example.invalid", "cohort": "K23",
            "password": secrets.token_urlsafe(24), "full_name": "Local Queue Check",
        })
        return sid, json.loads(body)["token"]

    student, token = account()
    _, other = account()

    def job(path, payload, content_type="application/json"):
        start = time.monotonic()
        accepted, request = api(path, payload, token, 202, content_type)
        job_id = json.loads(accepted)["job_id"]
        assert request and len(request) == 32
        status_url = f"/api/v1/jobs/{job_id}"
        api(status_url, token=other, code=404)
        print(f"ACCEPTED {path} {time.monotonic() - start:.2f}s request_id={request}", flush=True)
        deadline = start + 285
        while time.monotonic() < deadline:
            result = json.loads(api(status_url, token=token)[0])
            if result["status"] in ("succeeded", "failed"):
                assert result["status"] == "succeeded", result
                print(f"PASS {path} {time.monotonic() - start:.2f}s attempts={result['attempts']}", flush=True)
                return result["result"]
            time.sleep(2)
        raise TimeoutError(path)

    try:
        boundary = secrets.token_hex(12)
        multipart = (
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"fixture.pdf\"\r\n"
            "Content-Type: application/pdf\r\n\r\n"
        ).encode() + args.pdf.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
        profile = job("/api/v1/profile/upload-transcript", multipart, f"multipart/form-data; boundary={boundary}")
        assert profile["profile_data"]["is_valid_profile"]
        result = job("/api/v1/assessment/calculate-match", {
            "target_career_tags": ["fullstack_dev"],
        })
        assert result["top_matches"]
        roadmap = job("/api/v1/roadmap/generate", {"target_major_id": "SE_FULLSTACK"})
        saved = json.loads(api(f"/api/v1/roadmap/{student}?major_id=SE_FULLSTACK", token=token)[0])
        assert saved == roadmap and roadmap["curriculum_cohort_year"] == 2023 and roadmap["curriculum_sources"]
        chat, request = api("/api/v1/chat/stream", {
            "message": "QTKD khóa 2021 tại VKU, DE1001 có mấy tín chỉ?", "model_id": "qwen-base",
        }, token)
        events = [json.loads(line[6:]) for line in chat.splitlines() if line.startswith("data: ")]
        assert request and len(request) == 32
        assert events[-1].get("done") and "body.table.4.row.4" in "".join(e.get("token", "") for e in events)
        print(f"PASS real Qwen SSE and cited VKU source request_id={request}", flush=True)
    finally:
        for session in (token, other):
            api("/api/v1/auth/logout", {}, session)


if __name__ == "__main__":
    main()
