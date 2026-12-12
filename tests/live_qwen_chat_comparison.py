"""Compare actual local chat streams, including cold and warm model runs."""

import argparse
import json
from pathlib import Path
import secrets
import time
from urllib.request import Request, urlopen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app", default="http://127.0.0.1:3000")
    parser.add_argument("--ollama", default="http://127.0.0.1:11435")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    def open_api(base, path, body=None, token=None):
        headers = {"Content-Type": "application/json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        return urlopen(Request(base + path, json.dumps(body).encode() if body is not None else None, headers), timeout=220)

    student_id = f"LOCAL-CHAT-{secrets.token_hex(5).upper()}"
    with open_api(args.app, "/api/v1/auth/register", {
        "student_id": student_id, "cohort": "K21", "full_name": "Local Chat Check",
        "email": f"{student_id}@example.invalid", "password": secrets.token_urlsafe(24),
    }) as response:
        token = json.load(response)["token"]
    measurements = []
    failures = []
    try:
        with open_api(args.app, "/api/v1/chat/models", token=token) as response:
            catalog = json.load(response)
        print("Catalog", catalog, flush=True)
        for model, tag in (("qwen-base", "qwen2.5:7b-instruct-q4_k_m"), ("qwen-vku-qlora", "majormatch-vku:q4_k_m")):
            with open_api(args.ollama, "/api/generate", {"model": tag, "keep_alive": 0}) as response:
                response.read()
            for run in ("cold", "warm", "warm"):
                with open_api(args.ollama, "/api/ps") as response:
                    resident = {entry["name"] for entry in json.load(response).get("models", [])}
                assert (tag in resident) == (run == "warm"), (tag, run, resident)
                events = []
                first = None
                start = time.monotonic()
                with open_api(args.app, "/api/v1/chat/stream", {
                    "model_id": model,
                    "message": "Theo CTĐT VKU ngành Quản trị kinh doanh khóa 2021, học phần DE1001 tên gì và có bao nhiêu tín chỉ?",
                }, token) as stream:
                    for line in stream:
                        if line.startswith(b"data: "):
                            event = json.loads(line[6:])
                            events.append(event)
                            if event.get("token") and first is None:
                                first = time.monotonic() - start
                elapsed = time.monotonic() - start
                answer = "".join(event.get("token", "") for event in events)
                result = {"model": model, "run": run, "first_seconds": round(first, 3) if first is not None else None,
                          "total_seconds": round(elapsed, 3), "answer": answer, "events": events}
                measurements.append(result)
                args.output.write_text(json.dumps(measurements, ensure_ascii=False, indent=2), encoding="utf-8")
                print({key: value for key, value in result.items() if key != "events"}, flush=True)
                normalized = answer.casefold().replace("**", "")
                if not (
                    events and events[-1].get("done") and not any(event.get("error") for event in events)
                    and all(value in normalized for value in ("tin học đại cương", "3 tín chỉ", "body.table.4.row.4"))
                    and answer.count("[Nguồn:") == 1
                    and answer.rstrip().endswith("body.table.4.row.4]")
                    and len(answer.split("\n\n[Nguồn:", 1)[0].splitlines()) == 1
                    and all(event.get("progress", {}).get("phase") != "choosing" for event in events)
                ):
                    failures.append((model, run))
    finally:
        with open_api(args.app, "/api/v1/auth/logout", {}, token):
            pass
    if failures:
        raise SystemExit(f"Unexpected answer, source or routing: {failures}")


if __name__ == "__main__":
    main()
