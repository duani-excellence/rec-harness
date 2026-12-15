"""Generate one provider-authored policy, monitor, and recovery bundle and archive it."""

import hashlib
import json
import struct
from collections.abc import Callable, Mapping
from decimal import Decimal, InvalidOperation
from pathlib import Path
from time import monotonic
from types import FunctionType
from typing import Any

import yaml

from recoverability.native import astra
from recoverability.native.episode import load_key

GenerationError = astra.GenerationError

_ROLES = ("policy", "monitor", "recovery")
_PNG_HEADER = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
_RGB_128 = struct.pack("!IIBB", 128, 128, 8, 2)
_RATES = {
    "input_usd_per_million": "8.00",
    "cached_input_usd_per_million": "0.40",
    "cache_write_usd_per_million": "10.00",
    "output_usd_per_million": "40.00",
}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_bytes(path: Path, data: bytes) -> None:
    with path.open("xb") as stream:
        stream.write(data)


def _write_json(path: Path, data: Any) -> None:
    _write_bytes(path, (json.dumps(data, indent=2, allow_nan=False) + "\n").encode("utf-8"))


def _settings(overrides: Mapping[str, Any] | None) -> dict[str, Any]:
    defaults = Path(astra.__file__).with_name("provider.yaml")
    try:
        config = yaml.safe_load(defaults.read_bytes()) | dict(overrides or {})
        cap = Decimal(str(config["max_cost_usd"]))
        rates_match = all(
            Decimal(str(config[key])) == Decimal(rate) for key, rate in _RATES.items()
        )
    except (OSError, KeyError, TypeError, ValueError, InvalidOperation, yaml.YAMLError) as exc:
        raise GenerationError("invalid_configuration", "Could not load valid Astra rates.") from exc
    if not rates_match or not cap.is_finite() or not 0 < cap <= Decimal("2.00"):
        raise GenerationError(
            "invalid_configuration", "Generation requires the study rates and a ceiling of $2.00."
        )
    return config


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate key: {key}")
        result[key] = value
    return result


def _parse_bundle(text: str) -> dict[str, str]:
    try:
        text.encode("utf-8")
        bundle = json.loads(text, object_pairs_hook=_unique_keys)
        if type(bundle) is not dict or set(bundle) != set(_ROLES):
            raise ValueError("Expected exactly policy, monitor, and recovery.")
        for source in bundle.values():
            if type(source) is not str or not source.strip():
                raise ValueError("Expected a nonempty string for every program.")
            source.encode("utf-8")
    except (ValueError, RecursionError) as exc:
        raise GenerationError(
            "invalid_program_bundle",
            "Astra output must be one JSON object with three nonempty UTF-8 program strings.",
        ) from exc
    return bundle


def _recording_generator(directory: Path) -> Callable[..., dict[str, Any]]:
    original = astra.generate
    transport = astra._post

    def post(suffix: str, payload: dict, key: str, deadline: float) -> dict:
        stage = "token_count" if suffix == "/input_tokens" else "generation"
        body = json.dumps(payload, allow_nan=False).encode("utf-8")
        _write_bytes(directory / f"{stage}.request.json", body)
        started = monotonic()
        status = "ok"
        response = None
        try:
            response = transport(suffix, payload, key, deadline)
            return response
        except GenerationError as exc:
            status = exc.code
            response = exc.record.get("raw_response")
            raise
        except Exception:
            status = "transport_internal_error"
            raise
        finally:
            elapsed = monotonic() - started
            if response is not None:
                _write_json(directory / f"{stage}.response.json", response)
            _write_json(
                directory / f"{stage}.transport.json",
                dict(
                    endpoint=astra._BASE_URL + suffix,
                    body_sha256=_sha(body),
                    elapsed_s=elapsed,
                    status=status,
                ),
            )

    # Use the native implementation with a per-call transport observer. Its module globals are
    # never patched, so another run cannot capture this episode's image or credentials.
    wrapped = FunctionType(
        original.__code__,
        original.__globals__ | {"_post": post},
        original.__name__,
        original.__defaults__,
        original.__closure__,
    )
    wrapped.__kwdefaults__ = original.__kwdefaults__
    return wrapped


def generate_programs(
    *,
    task: str,
    instruction: str,
    public_goal: Mapping[str, Any],
    initial_image_png: bytes,
    contract: str,
    output_directory: Path,
    env_file: Path,
    provider_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Send one budgeted generation. Keep its raw JSON and unchanged role source strings.

    Use a fresh or empty archive directory. Generation errors are archived before reraising.
    Request JSON contains the image bytes and prompt, but never the Authorization header.
    """
    directory = Path(output_directory)
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        raise FileExistsError(f"Generation archive contains existing files: {directory}")

    record: dict[str, Any] = {
        "model": "gpt-6.3-astra",
        "served_model": None,
        "llm_calls": 0,
        "counted_input_tokens": None,
        "input_tokens": 0,
        "output_tokens": 0,
        "cached_tokens": 0,
        "cache_write_tokens": None,
        "api_cost_usd": 0.0,
        "api_cost_is_upper_bound": None,
        "reserved_cost_usd": None,
        "latency_seconds": None,
    }
    error: GenerationError | None = None
    programs: dict[str, str] = {}
    png_hash = _sha(initial_image_png)
    try:
        goal = dict(public_goal)
        goal_json = json.dumps(
            goal, ensure_ascii=False, allow_nan=False, separators=(",", ":"), sort_keys=True
        )
    except (TypeError, ValueError, RecursionError) as exc:
        error = GenerationError("invalid_public_goal", "Expected a JSON-serializable public goal.")
        error.__cause__ = exc
        goal = None
        goal_json = ""
    _write_json(
        directory / "request_context.json",
        dict(
            task=task,
            instruction=instruction,
            contract=contract,
            public_goal=goal,
            initial_image_sha256=png_hash,
        ),
    )
    _write_bytes(directory / "initial_rgb.png", initial_image_png)
    try:
        if error is not None:
            raise error
        if not contract.strip():
            raise GenerationError("invalid_contract", "The program bundle contract is required.")
        if not initial_image_png.startswith(_PNG_HEADER + _RGB_128):
            raise GenerationError("invalid_initial_image", "Expected a 128×128 RGB camera PNG.")
        config = _settings(provider_config)
        try:
            key = load_key(Path(env_file))
        except (OSError, UnicodeError) as exc:
            raise GenerationError(
                "credential_read_error", "Could not read the API key file."
            ) from exc
        record = _recording_generator(directory)(
            task,
            instruction + "\n" + goal_json,
            initial_image_png,
            config,
            key,
            policy_contract=contract,
        )
        programs = _parse_bundle(record["program"])
    except GenerationError as exc:
        error = exc
        record.update(exc.record)

    if (prompt := record.get("prompt")) is not None:
        _write_bytes(directory / "prompt.txt", prompt.encode("utf-8"))
    if (raw := record.get("raw_response")) is not None:
        _write_json(directory / "response.json", raw)
    bundle_hash = None
    if isinstance(text := record.get("program"), str):
        try:
            bundle_bytes = text.encode("utf-8")
        except UnicodeEncodeError:
            pass  # The escaped provider response still preserves the exact string.
        else:
            _write_bytes(directory / "program_bundle.json", bundle_bytes)
            bundle_hash = _sha(bundle_bytes)
    hashes = {}
    for role, source in programs.items():
        data = source.encode("utf-8")
        _write_bytes(directory / f"{role}.py", data)
        hashes[role] = _sha(data)
    usage = {k: v for k, v in record.items() if k not in {"program", "prompt", "raw_response"}}
    manifest = dict(
        status="generation_error" if error else "generated",
        failure_reason=error.code if error else None,
        failure_detail=str(error) if error else None,
        initial_image_sha256=png_hash,
        program_bundle_sha256=bundle_hash,
        program_sha256=hashes,
        model_usage=usage,
    )
    _write_json(directory / "generation.json", manifest)
    if error is not None:
        error.record = {**record, **manifest}
        raise error
    return {**manifest, "programs": programs}
