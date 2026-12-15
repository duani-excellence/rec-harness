"""One frozen, tool-free text task for a scientific teacher. No automatic retries."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import json
from pathlib import Path
from time import monotonic

from recoverability.native import astra
from access_check import MODEL, ROOT, credential

API = "https://api.openai.com/v1/responses"
BUNDLE = ROOT / "bundle"
ARTIFACTS = {"hypotheses": "hypotheses.md", "model_source": "model.py", "design": "design.md"}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def record(path: Path, value) -> None:
    if not isinstance(value, bytes):
        value = (json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode()
    with path.open("xb") as fp:
        fp.write(value)


def payload() -> dict:
    question = (ROOT / "prompt.txt").read_text()
    observations = json.loads((ROOT / "observations.json").read_bytes())
    data = json.dumps(observations, separators=(",", ":"), allow_nan=False, ensure_ascii=False)
    schema = json.loads((ROOT / "output_schema.json").read_bytes())
    return dict(model=MODEL, input=question + "\n\n" + data,
                reasoning={"effort": "high"}, truncation="disabled",
                text={"format": {"type": "json_schema", "name": "causal_study",
                                 "strict": True, "schema": schema}})


def send(stage: str, request: dict, key: str, timeout: float) -> dict:
    suffix = {"count": "/input_tokens", "generation": ""}[stage]
    raw = json.dumps(request, allow_nan=False).encode()
    if key.encode() in raw:
        raise RuntimeError("Credentials may not be embedded in the request")
    record(BUNDLE / f"{stage}.request.json", raw)
    time_started = monotonic()
    status = "transport_error"
    reply = None
    try:
        reply = astra._post(suffix, request, key, time_started + timeout)
        status = "ok"
        return reply
    except astra.GenerationError as exc:
        status = exc.code
        reply = exc.record.get("raw_response")
        raise
    finally:
        elapsed = monotonic() - time_started
        if reply is not None:
            record(BUNDLE / f"{stage}.response.json", reply)
        record(BUNDLE / f"{stage}.transport.json", dict(endpoint=API + suffix, method="POST",
               body_sha256=sha(raw), duration_s=elapsed, status=status))


def parse(reply: dict) -> None:
    text = astra._text(reply)
    record(BUNDLE / "output.json", text.encode())
    result = json.loads(text)
    fields = json.loads((ROOT / "output_schema.json").read_bytes())["required"]
    if set(result) != set(fields) or not all(isinstance(result[k], str) and result[k].strip() for k in fields):
        raise ValueError("Incomplete model artifact")
    for k, destination in ARTIFACTS.items():
        record(BUNDLE / destination, result[k].encode())


def generate(request: dict, settings, key: str) -> None:
    summary = dict(model=MODEL, llm_calls=0, count_requests=0, retries=0,
                   status="preflight", api_cost_usd=0, timestamp_utc=datetime.now(timezone.utc).isoformat())
    start = monotonic()
    try:
        summary["count_requests"] = 1
        count_info = send("count", request, key, 120)
        n = astra._token(count_info["input_tokens"])
        reserve = (n * max(settings.normal, settings.cached, settings.written)
                   + settings.max_output_tokens * settings.output) / Decimal(1_000_000)
        summary.update(counted_input_tokens=n, reservation_usd=float(reserve))
        if n > settings.max_input_tokens or reserve > settings.max_cost:
            raise astra.GenerationError("budget_rejected", "Input token budget exceeded.")
        summary.update(llm_calls=1, api_cost_usd=None)
        request = {**request, "store": False, "service_tier": "default",
                   "max_output_tokens": settings.max_output_tokens}
        reply = send("generation", request, key, settings.timeout_seconds)
        summary["served_model"] = reply.get("model")
        if not astra._matches_model(MODEL, reply.get("model")) or reply.get("service_tier") != "default":
            raise astra.GenerationError("unexpected_model_or_tier", "Check provider response.")
        reported, cost = astra._usage(reply, settings)
        usage = reply["usage"]
        details = usage["input_tokens_details"].get("cache_write_tokens_details", {})
        if details and (details.get("ttl_12h_tokens") != 0 or
                        details.get("ttl_30m_tokens") != reported["cache_write_tokens"]):
            raise astra.GenerationError("unexpected_cache_ttl", "Check provider token breakdown.")
        summary.update(reported, api_cost_usd=float(cost), total_tokens=usage["total_tokens"],
                       reasoning_tokens=usage.get("output_tokens_details", {}).get("reasoning_tokens"))
        summary["count_matches"] = n == reported["input_tokens"]
        summary["within_budget"] = cost <= settings.max_cost
        parse(reply)
        summary["status"] = "generated"
    except astra.GenerationError as exc:
        summary["status"] = exc.code
    except (KeyError, TypeError, ValueError):
        summary["status"] = "invalid_output"
    finally:
        summary["elapsed_seconds"] = monotonic() - start
        if (BUNDLE / "generation.transport.json").exists():
            summary["generation_seconds"] = json.loads((BUNDLE / "generation.transport.json").read_bytes())["duration_s"]
        record(BUNDLE / "usage.json", summary)
        print(json.dumps(summary))
    if summary["status"] != "generated":
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["freeze", "generate"])
    op = parser.parse_args().operation
    settings = astra._Settings.load(json.loads((ROOT / "provider.json").read_bytes()))
    if settings.model != MODEL or settings.effort != "high" or settings.max_output_tokens != 24000:
        raise ValueError("Unexpected model or effort")
    if astra._BASE_URL != API or not json.loads((ROOT / "access.json").read_bytes())["confirmed"]:
        raise ValueError("Verify provider and account before generation")
    body = payload()
    hashes = {filename: sha((ROOT / filename).read_bytes()) for filename in [
        "access_check.py", "request_teacher.py", "provider.json", "output_schema.json",
        "prompt.txt", "observations.json"]}
    hashes["request_before_output_limit"] = sha(json.dumps(body, allow_nan=False).encode())
    if op == "freeze":
        record(ROOT / "request_hashes.json", hashes)
        print("Frozen input members:", len(hashes), "UTF8 bytes:", len(body["input"].encode()))
        return
    if json.loads((ROOT / "request_hashes.json").read_bytes()) != hashes:
        raise ValueError("Input changed after the scientific protocol was frozen")
    key = credential()
    BUNDLE.mkdir(exist_ok=False)
    generate(body, settings, key)


if __name__ == "__main__":
    main()
