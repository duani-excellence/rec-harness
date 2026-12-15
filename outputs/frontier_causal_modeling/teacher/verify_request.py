"""Offline check of teacher provenance, data scope, metering and verbatim source."""

from __future__ import annotations

import ast
from decimal import Decimal
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BUNDLE = ROOT / "bundle"


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition: bool, message: str):
    if not condition:
        raise ValueError(message)


def verify():
    signatures = read(ROOT / "request_hashes.json")
    for filename, expected in signatures.items():
        if filename != "request_before_output_limit":
            require(digest(ROOT / filename) == expected, "Frozen request file changed")
    request = read(BUNDLE / "generation.request.json")
    count = read(BUNDLE / "count.request.json")
    require(
        digest(BUNDLE / "count.request.json") == signatures["request_before_output_limit"],
        "Count payload changed",
    )
    for stage in ("count", "generation"):
        req = BUNDLE / f"{stage}.request.json"
        tx = read(BUNDLE / f"{stage}.transport.json")
        endpoint = "https://api.openai.com/v1/responses" + (
            "/input_tokens" if stage == "count" else ""
        )
        require(
            tx["endpoint"] == endpoint
            and tx["status"] == "ok"
            and tx["body_sha256"] == digest(req),
            "Transport integrity",
        )
    model = "gpt-6.3-astra"
    require(
        count["model"] == model and count["reasoning"] == {"effort": "high"}, "Model and reasoning"
    )
    require(
        set(count) == {"input", "model", "reasoning", "text", "truncation"},
        "Unexpected count fields",
    )
    require(
        request == {**count, "store": False, "service_tier": "default", "max_output_tokens": 24000},
        "One generation body",
    )
    require(count["text"]["format"]["schema"] == read(ROOT / "output_schema.json"), "Schema")
    preface = (ROOT / "prompt.txt").read_text() + "\n\n"
    require(request["input"].startswith(preface), "Prompt")
    observations = json.loads(request["input"][len(preface) :])
    require(
        observations == read(ROOT / "observations.json") and len(observations) == 12, "Initial data"
    )
    fields = {"k", "t", "p", "q", "v", "w", "table", "fingers", "supports", "tcp", "width"}
    for item in observations:
        require(
            set(item) == {"state", "intervention", "trajectory", "y"}, "Unexpected trial metadata"
        )
        for physical_frame in [item["state"]] + item["trajectory"]:
            require(set(physical_frame) == fields, "Unexpected frame metadata")
    reply = read(BUNDLE / "generation.response.json")
    require(reply["model"] == model or reply["model"].startswith(model + "-"), "Returned model")
    require(
        reply["service_tier"] == "default" and reply["status"] == "completed",
        "Service tier and completion",
    )
    text = "".join(
        part["text"]
        for turn in reply["output"]
        if turn["type"] == "message"
        for part in turn["content"]
        if part["type"] == "output_text"
    )
    require(text.encode() == (BUNDLE / "output.json").read_bytes(), "Output text fidelity")
    generated = json.loads(text)
    files = {"model_source": "model.py", "design": "design.md", "hypotheses": "hypotheses.md"}
    require(set(files) == set(generated), "Three generated artifacts")
    for field, filename in files.items():
        require(
            generated[field].encode() == (BUNDLE / filename).read_bytes(),
            "Original artifact fidelity",
        )
    usage = reply["usage"]
    details = usage["input_tokens_details"]
    billed = read(BUNDLE / "usage.json")
    counted = read(BUNDLE / "count.response.json")["input_tokens"]
    regular = usage["input_tokens"] - details["cached_tokens"] - details["cache_write_tokens"]
    require(
        regular >= 0
        and details.get("cache_write_tokens_details", {}).get("ttl_12h_tokens", 0) == 0,
        "Short cache metering",
    )
    price = (
        Decimal("8") * regular
        + Decimal("0.40") * details["cached_tokens"]
        + Decimal("10") * details["cache_write_tokens"]
        + Decimal("40") * usage["output_tokens"]
    ) / 1_000_000
    require(Decimal(str(billed["api_cost_usd"])) == price, "Independent cost calculation")
    require(
        billed["reasoning_tokens"] == usage["output_tokens_details"].get("reasoning_tokens"),
        "Reported reasoning",
    )
    require(billed["llm_calls"] == 1 and billed["retries"] == 0, "Generation count")
    source = ast.parse(generated["model_source"])
    return dict(
        passed=True,
        initial_records=len(observations),
        observed_frame_fields=sorted(fields),
        model=reply["model"],
        input_token_preflight=counted,
        actual_usage=usage,
        generated_sources_preserved=True,
        api_cost_usd=float(price),
        request_sha256=digest(BUNDLE / "generation.request.json"),
        response_sha256=digest(BUNDLE / "generation.response.json"),
        model_sha256=digest(BUNDLE / "model.py"),
        public_functions=[
            n.name
            for n in source.body
            if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and not n.name.startswith("_")
        ],
        imports=[
            ast.unparse(s) for s in ast.walk(source) if isinstance(s, (ast.Import, ast.ImportFrom))
        ],
    )


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
