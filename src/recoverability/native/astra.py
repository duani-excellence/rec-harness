"""Single-attempt, image-conditioned OpenAI Responses for native cube tasks."""

import base64
import json
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation
from time import monotonic
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

_MODEL = "gpt-6.3-astra"
_BASE_URL = "https://api.openai.com/v1/responses"
_PNG = b"\x89PNG\r\n\x1a\n"
_MAX_RESPONSE_BYTES = 4 * 1024 * 1024
_MILLION = Decimal(1_000_000)
_STANDARD_INPUT_LIMIT = 272_000

_POLICY_CONTRACT = """Return only the body of one horizon-bounded executable Python policy.
The initial image is a real camera frame. Use the public robot API to ground the live scene.
All positions use world XYZ metres. robot.locate("red") and robot.locate("green") return an
estimated cube centre as [x, y, z], or None when no calibrated camera can see it.
Check visibility before indexing. robot.observe() returns tcp_xyz, gripper_width in metres,
and sim_time in seconds. move_to targets the midpoint between the two gripper finger pads
with vertical orientation. Aim the pads at the detected cube centre when closing: that target
has no extra wrist or fingertip offset. Approach above the cube, lower to its centre, close,
then lift vertically before any lateral movement. Check the cube height after lifting and let
released objects settle before checking their heights and placement.
For restacking the initial upper cube is green and the lower cube is red. Use a clear temporary
table placement if needed, then leave red stably supported by green and release the gripper.

Allowed calls are robot.observe(), robot.locate("red" or "green"), robot.move_to([x, y, z]),
robot.open_gripper(), robot.close_gripper(), robot.wait(seconds), and range, abs, min, max,
round, len. There is no rotation or joint-space control. robot.wait accepts 0 < seconds <= 1.
Motion calls return a dictionary with success, error_code, duration, and observation. Check
success before proceeding, and use object motion or placement to verify contact. A successful
gripper command alone gives no grasp confirmation. Keep the number of API calls small.
Use local variables, numeric and simple collection literals, indexing, arithmetic, comparisons,
if/else and bounded for i in range(...) loops of at most 128 iterations. No imports, functions,
classes, comprehensions, Markdown, or arbitrary objects. Only robot.<allowed method>(...)
can use attributes. The harness independently measures the physical task result."""


class GenerationError(RuntimeError):
    """A failed Responses stage with safe partial evidence for the episode log."""

    def __init__(self, code: str, message: str, record: dict | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.record = record if record is not None else {}


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _fail(code: str, message: str) -> GenerationError:
    return GenerationError(code, message)


def _integer(value: Any, name: str, least: int, most: int) -> int:
    if type(value) is not int or not least <= value <= most:
        raise _fail("invalid_configuration", f"{name} must be an integer in [{least}, {most}].")
    return value


def _price(value: Any, name: str, *, allow_zero: bool = True) -> Decimal:
    try:
        result = Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise _fail("invalid_configuration", f"{name} must be a finite USD amount.") from exc
    if not result.is_finite() or not 0 <= result <= 1_000_000 or (not allow_zero and result == 0):
        raise _fail("invalid_configuration", f"{name} must be a finite USD amount.")
    return result


@dataclass(frozen=True)
class _Settings:
    model: str
    effort: str
    image_detail: str
    max_input_tokens: int
    max_output_tokens: int
    timeout_seconds: float
    max_cost: Decimal
    normal: Decimal
    cached: Decimal
    written: Decimal
    output: Decimal

    @classmethod
    def load(cls, config: dict) -> "_Settings":
        model = config.get("model", _MODEL)
        provider = config.get("provider", "openai")
        deepseek_model = isinstance(model, str) and model.lower().startswith("deepseek")
        if deepseek_model or provider == "deepseek":
            raise _fail(
                "unsupported_model_modality",
                "DeepSeek V4 Pro is not enabled for initial RGB image policy generation.",
            )
        if model != _MODEL or provider not in ("openai", "astra"):
            raise _fail("unsupported_model", f"The image generator requires {_MODEL}.")
        effort = config.get("reasoning_effort", "low")
        detail = config.get("image_detail", "low")
        if effort not in ("low", "medium", "high", "xhigh", "max"):
            raise _fail("invalid_configuration", "Invalid Astra reasoning effort.")
        if detail not in ("low", "high", "auto"):
            raise _fail("invalid_configuration", "Invalid image detail.")
        timeout = config.get("timeout_seconds", 75)
        if type(timeout) not in (int, float) or not 0 < timeout <= 3600:
            raise _fail("invalid_configuration", "Timeout must be in (0, 3600] seconds.")
        if config.get("max_retries", 0) != 0:
            raise _fail("invalid_configuration", "Image policy generation has no retries.")

        return cls(
            model=model,
            effort=effort,
            image_detail=detail,
            max_input_tokens=_integer(
                config.get("max_input_tokens", 4096), "max_input_tokens", 1, _STANDARD_INPUT_LIMIT
            ),
            max_output_tokens=_integer(
                config.get("max_output_tokens", 2048), "max_output_tokens", 16, 128_000
            ),
            timeout_seconds=float(timeout),
            max_cost=_price(
                config.get("max_cost_usd", config.get("max_cost_usd_per_call", "2.00")),
                "max_cost_usd",
                allow_zero=False,
            ),
            normal=_price(config.get("input_usd_per_million", "8.00"), "input_usd_per_million"),
            cached=_price(
                config.get("cached_input_usd_per_million", "0.40"), "cached_input_usd_per_million"
            ),
            written=_price(
                config.get("cache_write_usd_per_million", "10.00"), "cache_write_usd_per_million"
            ),
            output=_price(config.get("output_usd_per_million", "40.00"), "output_usd_per_million"),
        )


def _read_json(response) -> dict:
    def reject_constant(value):
        raise ValueError("Non-standard constant in server JSON")

    data = response.read(_MAX_RESPONSE_BYTES + 1)
    if len(data) > _MAX_RESPONSE_BYTES:
        raise _fail("invalid_response", "Responses API reply exceeded the configured byte limit.")
    result = json.loads(data, parse_constant=reject_constant)
    if not isinstance(result, dict):
        raise _fail("invalid_response", "Responses API reply was not a JSON object.")
    return result


def _redact(value: Any, key: str) -> Any:
    if isinstance(value, str):
        return value.replace(key, "[REDACTED]")
    if isinstance(value, list):
        return [_redact(item, key) for item in value]
    if isinstance(value, dict):
        return {
            _redact(name, key): (
                "[REDACTED]"
                if name.lower() in {"authorization", "api_key", "api-key", "access_token"}
                else _redact(item, key)
            )
            for name, item in value.items()
        }
    return value


def _post(suffix: str, payload: dict, key: str, deadline: float) -> dict:
    remaining = deadline - monotonic()
    if remaining <= 0:
        raise _fail("generation_timeout", "The Responses deadline was exhausted.")
    request = Request(
        _BASE_URL + suffix,
        data=json.dumps(payload, allow_nan=False).encode(),
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        method="POST",
    )
    opener = build_opener(ProxyHandler({}), _NoRedirect())
    try:
        with opener.open(request, timeout=remaining) as response:
            result = _redact(_read_json(response), key)
    except HTTPError as exc:
        error = _fail("http_error", f"Responses API returned HTTP {exc.code}.")
        try:
            with exc:
                error.record["raw_response"] = _redact(_read_json(exc), key)
        except (ValueError, OSError, GenerationError):
            pass
        raise error from None
    except (TimeoutError, URLError) as exc:
        if isinstance(exc, TimeoutError) or isinstance(getattr(exc, "reason", None), TimeoutError):
            raise _fail("generation_timeout", "Responses transport timed out.") from None
        raise _fail("transport_error", "Responses transport failed.") from None
    except (ValueError, OSError) as exc:
        raise _fail("invalid_response", "Responses returned no usable JSON reply.") from exc
    if monotonic() > deadline:
        raise _fail("generation_timeout", "The Responses deadline was exhausted.")
    return result


def _token(value: Any) -> int:
    if type(value) is not int or value < 0:
        raise _fail("unverified_usage", "Responses did not report valid token accounting.")
    return value


def _usage(response: dict, config: _Settings) -> tuple[dict, Decimal]:
    usage = response.get("usage")
    if not isinstance(usage, dict) or usage.get("server_tool_use"):
        raise _fail("unverified_usage", "Responses did not report plain generation token usage.")
    details = usage.get("input_tokens_details")
    if not isinstance(details, dict):
        raise _fail("unverified_usage", "Responses did not report input-token details.")
    inputs = _token(usage.get("input_tokens"))
    outputs = _token(usage.get("output_tokens"))
    cached = _token(details.get("cached_tokens"))
    upper = "cache_write_tokens" not in details and config.written != config.normal
    written = _token(details["cache_write_tokens"]) if "cache_write_tokens" in details else None
    left = inputs - cached
    if left < (written or 0) or _token(usage.get("total_tokens")) != inputs + outputs:
        raise _fail("unverified_usage", "Responses token accounting did not balance.")
    base = cached * config.cached + outputs * config.output
    if written is None:
        base += left * max(config.normal, config.written)
    else:
        base += (left - written) * config.normal + written * config.written
    return {
        "input_tokens": inputs,
        "output_tokens": outputs,
        "cached_tokens": cached,
        "cache_write_tokens": written,
        "api_cost_is_upper_bound": upper,
    }, base / _MILLION


def _text(response: dict) -> str:
    if response.get("status") != "completed" or not isinstance(response.get("output"), list):
        raise _fail("incomplete_response", "Astra did not complete a policy.")
    chunks = []
    for item in response["output"]:
        if not isinstance(item, dict) or item.get("type") != "message":
            continue
        content = item.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if (
                isinstance(part, dict)
                and part.get("type") == "output_text"
                and isinstance(part.get("text"), str)
            ):
                chunks.append(part["text"])
    program = "".join(chunks)
    if not program.strip():
        raise _fail("incomplete_response", "Astra returned no policy text.")
    return program


def _matches_model(requested: str, served: Any) -> bool:
    if served == requested:
        return True
    prefix = requested + "-"
    if not isinstance(served, str) or not served.startswith(prefix):
        return False
    suffix = served.removeprefix(prefix)
    try:
        return date.fromisoformat(suffix).isoformat() == suffix
    except ValueError:
        return False


def generate(
    task: str,
    instruction: str,
    initial_image_png: bytes,
    cfg: dict,
    api_key: str,
    *,
    policy_contract: str = _POLICY_CONTRACT,
) -> dict:
    """Count the exact image prompt and make at most one budgeted generation attempt."""
    started = monotonic()
    record = {
        "program": None,
        "prompt": None,
        "raw_response": None,
        "model": cfg.get("model", _MODEL),
        "served_model": None,
        "counted_input_tokens": None,
        "input_tokens": None,
        "output_tokens": None,
        "cached_tokens": None,
        "cache_write_tokens": None,
        "api_cost_usd": None,
        "api_cost_is_upper_bound": None,
        "reserved_cost_usd": None,
        "latency_seconds": None,
        "llm_calls": 0,
    }
    try:
        settings = _Settings.load(cfg)
        if not api_key or not api_key.isascii() or not api_key.isprintable():
            raise _fail("invalid_api_key", "A valid OpenAI API key is required.")
        if any(character.isspace() for character in api_key):
            raise _fail("invalid_api_key", "The supplied OpenAI API key contains whitespace.")
        if not initial_image_png.startswith(_PNG) or len(initial_image_png) > 8 * 1024 * 1024:
            raise _fail("invalid_initial_image", "Expected a PNG camera frame of at most 8 MiB.")
        if not task.strip() or not instruction.strip() or len(instruction) > 8192:
            raise _fail("invalid_task", "Provide the task and a bounded instruction.")
        geometry = []
        for name, label in (("table_height", "Table height"), ("cube_size", "Cube side length")):
            if name in cfg:
                value = cfg[name]
                if type(value) not in (int, float) or not 0 < value < 5:
                    raise _fail("invalid_configuration", f"{name} must be in (0, 5) metres.")
                geometry.append(f"{label}: {value} m.")
        scene = "\n".join(geometry)
        record["prompt"] = f"Task: {task}\nObjective: {instruction}\n{scene}\n\n{policy_contract}"
        encoded = base64.b64encode(initial_image_png).decode("ascii")
        prompt = {
            "model": settings.model,
            "input": [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": record["prompt"]},
                        {
                            "type": "input_image",
                            "image_url": f"data:image/png;base64,{encoded}",
                            "detail": settings.image_detail,
                        },
                    ],
                }
            ],
            "reasoning": {"effort": settings.effort},
            "truncation": "disabled",
        }
        deadline = started + settings.timeout_seconds
        counted = _token(_post("/input_tokens", prompt, api_key, deadline).get("input_tokens"))
        record["counted_input_tokens"] = counted
        if counted > settings.max_input_tokens:
            raise _fail("input_budget", "Counted image prompt exceeds the input-token budget.")
        max_input_price = max(settings.normal, settings.cached, settings.written)
        reserve = (
            counted * max_input_price + settings.max_output_tokens * settings.output
        ) / _MILLION
        record["reserved_cost_usd"] = float(reserve)
        if reserve > settings.max_cost:
            raise _fail("cost_budget", "The worst-case request cost exceeds the episode budget.")
        if monotonic() >= deadline:
            raise _fail("generation_timeout", "The deadline expired before generation.")
        record["llm_calls"] = 1
        response = _post(
            "",
            prompt
            | {
                "max_output_tokens": settings.max_output_tokens,
                "store": False,
                "service_tier": "default",
            },
            api_key,
            deadline,
        )
        record["raw_response"] = response
        record["served_model"] = response.get("model")
        if (
            not _matches_model(settings.model, record["served_model"])
            or response.get("service_tier") != "default"
        ):
            raise _fail("unexpected_model_or_tier", "Responses returned a different model or tier.")
        usage, cost = _usage(response, settings)
        record.update(usage, api_cost_usd=float(cost))
        if (
            usage["input_tokens"] > counted
            or usage["output_tokens"] > settings.max_output_tokens
            or cost > reserve
        ):
            raise _fail("usage_exceeds_reservation", "Reported usage exceeded the request reserve.")
        record["program"] = _text(response)
    except GenerationError as exc:
        record.update(exc.record)
        if record["llm_calls"] == 0:
            record.update(input_tokens=0, output_tokens=0, cached_tokens=0, api_cost_usd=0.0)
        record["latency_seconds"] = monotonic() - started
        exc.record = record
        raise
    record["latency_seconds"] = monotonic() - started
    return record
