import argparse
import concurrent.futures
import json
import os
import time
import urllib.request

MODEL = "socratic-tutor"
ADAPTER_REVISION = "83e64b4eeb0ec550a0dd839c290a59fcfb802c0f"
ADAPTER_PATH = f"/cache/runs/jaylen-{ADAPTER_REVISION[:7]}"


def validate_models(payload):
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
        raise ValueError("Invalid model list")
    models = payload["data"]
    if (
        len(models) != 1
        or not isinstance(models[0], dict)
        or (models[0].get("id"), models[0].get("root")) != (MODEL, ADAPTER_PATH)
    ):
        raise ValueError("Endpoint does not expose only the trained alias")


def first_content(lines):
    for line in lines:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        chunk = json.loads(data)
        if chunk.get("error"):
            raise ValueError("Stream returned an error")
        for choice in chunk.get("choices") or []:
            content = (choice.get("delta") or {}).get("content")
            if isinstance(content, str) and content:
                return content
    raise ValueError("Stream ended without user-visible text")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--concurrency", type=int, default=1, choices=range(1, 5))
    parser.add_argument("--timeout", type=float, default=900)
    parser.add_argument("--cancel", action="store_true")
    args = parser.parse_args()
    base = os.environ.get("LLM_BASE_URL", "").rstrip("/")
    key = os.environ.get("LLM_API_KEY", "")
    if not base.startswith("https://") or not key:
        parser.error("Set HTTPS LLM_BASE_URL and LLM_API_KEY in the environment")
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    body = json.dumps(
        {
            "model": MODEL,
            "messages": [
                {"role": "user", "content": "Explain one way to add two fractions."}
            ],
            "stream": True,
            "max_tokens": 128,
        }
    ).encode()

    def trial(cancel=False):
        request = urllib.request.Request(
            base + "/chat/completions", data=body, headers=headers
        )
        started = time.monotonic()
        with urllib.request.urlopen(request, timeout=args.timeout) as response:
            first_content(response)
            elapsed = round(time.monotonic() - started, 3)
            if not cancel:
                for _ in response:
                    pass
        return elapsed

    cold_candidate = trial()
    request = urllib.request.Request(base + "/models", headers=headers)
    with urllib.request.urlopen(request, timeout=args.timeout) as response:
        models = json.load(response)
    validate_models(models)
    warm = trial()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        concurrent_results = list(pool.map(lambda _: trial(), range(args.concurrency)))
    result = {
        "model_list": models,
        "expected_adapter_revision": ADAPTER_REVISION,
        "first_request_seconds": cold_candidate,
        "warm_first_text_seconds": warm,
        "concurrent_first_text_seconds": concurrent_results,
        "cold_start_verified": False,
    }
    if args.cancel:
        result["cancel_client_closed_after_first_text_seconds"] = trial(cancel=True)
        result["server_cancellation_verified"] = False
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
