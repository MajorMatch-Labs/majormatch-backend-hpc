"""Local end-to-end check against the real Next.js, Gateway, HPC and Ollama."""

import argparse
import json
import secrets
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--client", default="http://127.0.0.1:3000")
    parser.add_argument("--hpc", default="http://127.0.0.1:8017")
    args = parser.parse_args()

    def call(path, status=200, token=None, data=None, host=None):
        headers = {"Content-Type": "application/json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        request = Request((host or args.client) + path, json.dumps(data).encode() if data is not None else None, headers)
        try:
            with urlopen(request, timeout=295) as response:
                assert response.status == status, (path, response.status, status)
                return response.read().decode()
        except HTTPError as error:
            assert error.code == status, (path, error.code, status, error.read())
            return error.read().decode()

    prefix = secrets.token_hex(4).upper()
    accounts = []
    for index in range(2):
        student_id = f"LOCAL-{prefix}-{index}"
        password = secrets.token_urlsafe(24)
        call("/api/v1/auth/register", data={"student_id": student_id, "email": f"{student_id}@example.invalid",
             "password": password, "full_name": "Local Test Student", "cohort": "K23"})
        login = json.loads(call("/api/v1/auth/login", data={"identifier": student_id, "password": password}))
        accounts.append((student_id, login["token"]))

    owner, token = accounts[0]
    other, other_token = accounts[1]
    call(f"/api/v1/profile/{owner}", token=token, data={"detected_skills": ["Python"], "total_credits": 3})
    private = f"/api/v1/user/{owner}/full-state"
    assert json.loads(call(private, token=token))["profile"]["detected_skills"] == ["Python"]
    call(private, status=401)
    call(private, status=403, token=other_token)
    call("/api/v1/chat/stream", status=403, token=token, data={"student_id": other, "message": "Kỹ năng trong CV?"})
    call("/api/v1/chat/models", status=401, host=args.hpc)
    call(private, status=404, token=token, host=args.hpc)
    models = json.loads(call("/api/v1/chat/models", token=token))
    assert any(model["id"] == "qwen-base" and model["available"] for model in models)
    print("PASS session ownership, separate HPC credential and actual Ollama catalog", flush=True)

    answer = call("/api/v1/chat/stream", token=token, data={
        "model_id": "qwen-base", "message": "Hồ sơ của tôi có kỹ năng nào? Trả lời một câu.",
    })
    frames = [json.loads(line[6:]) for line in answer.splitlines() if line.startswith("data: ")]
    body = "".join(frame.get("token", "") for frame in frames)
    assert frames[-1].get("done") and "Python" in body, body
    print("PASS actual Qwen SSE with a skill from the Gateway profile", flush=True)

    roadmap = call("/api/v1/roadmap/generate", status=503, token=token, data={"target_major_id": "CS_DATA_AI"})
    assert "CTĐT" in roadmap
    assert json.loads(call(f"/api/v1/roadmaps/{owner}", token=token))["roadmaps"] == []
    print("PASS missing curriculum stops generation and does not save a plan", flush=True)

    for student_id, active in accounts:
        call("/api/v1/auth/logout", token=active, data={})
        call(f"/api/v1/auth/me/{student_id}", token=active, status=401)
    print("PASS session revoke through Next.js", flush=True)


if __name__ == "__main__":
    main()
