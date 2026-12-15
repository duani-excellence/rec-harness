"""Budgeted OpenAI Responses and DeepSeek Chat adapters for the local backend."""

import base64
import contextlib
import http.client
import json
import math
import re
import socket
import ssl
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from queue import Empty, Queue
from threading import Event, Lock, Thread
from time import monotonic
from typing import Literal, Protocol, Self
from uuid import uuid4

from pydantic import Field, JsonValue, SecretStr, model_validator

from recoverability.backends.capx_local.provider_config import (
    ASTRA_MODEL,
    ProviderName,
    ProviderProfile,
)
from recoverability.backends.capx_local.provider_config import (
    ProviderConfigError as ProviderConfigError,
)
from recoverability.backends.capx_local.provider_config import (
    load_provider_credentials as load_provider_credentials,
)
from recoverability.backends.capx_local.provider_config import (
    load_provider_profiles as load_provider_profiles,
)
from recoverability.providers import LLMRequest, LLMResponse, ProviderError
from recoverability.schemas.program import GenerationMetadata, TokenUsage
from recoverability.schemas.robot import Snapshot

type Payload = dict[str, JsonValue]
type HTTPMethod = Literal["GET", "POST"]
type Phase = Literal["configuration", "preflight", "token_count", "budget", "generation"]

_MAX_JSON_BYTES = 8 * 1024 * 1024
_MAX_REQUEST_BYTES = 48 * 1024 * 1024
_TOKENS_PER_MILLION = Decimal(1_000_000)
_SECRET_FIELDS = frozenset({"api_key", "authorization", "access_token", "api-key", "x-api-key"})
_SECRET_DISPLAY = re.compile(r"\b(?:sk-[a-z0-9_.*-]{5,}|bearer\s+[a-z0-9_.*-]{5,})", re.I)


@dataclass(frozen=True)
class _Endpoints:
    host: str
    models: str
    generate: str
    count: str | None


_OPENAI = _Endpoints("api.openai.com", "/v1/models", "/v1/responses", "/v1/responses/input_tokens")
_DEEPSEEK = _Endpoints("api.deepseek.com", "/models", "/chat/completions", None)


class ProviderCallError(ProviderError):
    """A provider operation failed. Error details and raw JSON are safe for traces."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        phase: Phase,
        status: int | None = None,
        raw_response: Payload | None = None,
        latency_seconds: float = 0.0,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.phase = phase
        self.status = status
        self.raw_response = raw_response
        self.latency_seconds = latency_seconds
        self.generation_attempted = False
        self.usage: TokenUsage | None = None
        self.cost_usd: Decimal | None = None
        self.cost_is_upper_bound: bool | None = None
        self.reserved_cost_usd: Decimal | None = None


class ImageAttachment(Snapshot):
    data: bytes = Field(repr=False, min_length=1, max_length=32 * 1024 * 1024)
    media_type: Literal["image/png", "image/jpeg"]

    @model_validator(mode="after")
    def verify_signature(self) -> Self:
        signatures = {"image/png": b"\x89PNG\r\n\x1a\n", "image/jpeg": b"\xff\xd8\xff"}
        if not self.data.startswith(signatures[self.media_type]):
            raise ValueError("Image bytes do not match the declared media type.")
        return self


class ImageLLMRequest(LLMRequest):
    images: tuple[ImageAttachment, ...] = ()


class ProviderCompletion(LLMResponse):
    raw_response: Payload
    cost_usd: Decimal
    cost_is_upper_bound: bool = False
    reserved_cost_usd: Decimal
    latency_seconds: float


class ProviderPreflight(Snapshot):
    provider: ProviderName
    model: str
    model_available: bool | None


@dataclass(frozen=True)
class _Reservation:
    input_tokens: int
    output_tokens: int
    cost_usd: Decimal

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass(frozen=True)
class EpisodeBudgetState:
    generation_calls: int
    spent_tokens: int
    spent_cost_usd: Decimal
    reserved_tokens: int
    reserved_cost_usd: Decimal
    blocked: bool


class EpisodeBudget:
    """Serialize generation reservations and retain them if billing is uncertain."""

    def __init__(self, *, max_calls: int, max_tokens: int, max_cost_usd: Decimal) -> None:
        if type(max_calls) is not int or type(max_tokens) is not int:
            raise ProviderConfigError("Episode call and token limits must be integers.")
        if (
            max_calls <= 0
            or max_tokens <= 0
            or not isinstance(max_cost_usd, Decimal)
            or not max_cost_usd.is_finite()
            or max_cost_usd <= 0
        ):
            raise ProviderConfigError("Episode call, token and cost limits must be positive.")
        self._max_calls = max_calls
        self._max_tokens = max_tokens
        self._max_cost = max_cost_usd
        self._calls = 0
        self._spent_tokens = 0
        self._spent_cost = Decimal(0)
        self._holds: dict[str, _Reservation] = {}
        self._blocked = False
        self._lock = Lock()

    def ensure_available(self) -> None:
        with self._lock:
            self._check_calls()

    def _check_calls(self) -> None:
        if self._blocked:
            raise ProviderCallError(
                "budget_blocked",
                "An earlier generation stopped this episode budget.",
                phase="budget",
            )
        if self._calls >= self._max_calls:
            raise ProviderCallError(
                "call_limit",
                "The episode generation call limit is exhausted.",
                phase="budget",
            )

    def reserve(self, hold: _Reservation) -> str:
        with self._lock:
            self._check_calls()
            reserved_tokens = sum(item.total_tokens for item in self._holds.values())
            reserved_cost = sum((item.cost_usd for item in self._holds.values()), Decimal(0))
            if self._spent_tokens + reserved_tokens + hold.total_tokens > self._max_tokens:
                raise ProviderCallError(
                    "token_limit",
                    "Generation cannot fit the remaining episode token budget.",
                    phase="budget",
                )
            if self._spent_cost + reserved_cost + hold.cost_usd > self._max_cost:
                raise ProviderCallError(
                    "cost_limit",
                    "Generation cannot fit the remaining episode cost budget.",
                    phase="budget",
                )
            key = uuid4().hex
            self._holds[key] = hold
            self._calls += 1
            return key

    def settle(self, key: str, usage: TokenUsage, cost: Decimal) -> None:
        with self._lock:
            hold = self._holds[key]
            if (
                usage.input_tokens > hold.input_tokens
                or usage.output_tokens > hold.output_tokens
                or cost > hold.cost_usd
            ):
                self._blocked = True
                raise ProviderCallError(
                    "usage_exceeds_reserve",
                    "Reported usage exceeded the generation reservation.",
                    phase="generation",
                )
            del self._holds[key]
            self._spent_tokens += usage.input_tokens + usage.output_tokens
            self._spent_cost += cost

    def block(self) -> None:
        with self._lock:
            self._blocked = True

    def snapshot(self) -> EpisodeBudgetState:
        with self._lock:
            return EpisodeBudgetState(
                generation_calls=self._calls,
                spent_tokens=self._spent_tokens,
                spent_cost_usd=self._spent_cost,
                reserved_tokens=sum(item.total_tokens for item in self._holds.values()),
                reserved_cost_usd=sum((item.cost_usd for item in self._holds.values()), Decimal(0)),
                blocked=self._blocked,
            )


class VendorTransport(Protocol):
    def __call__(
        self,
        *,
        host: str,
        path: str,
        method: HTTPMethod,
        api_key: SecretStr,
        payload: Payload | None,
        timeout_seconds: float,
    ) -> tuple[int, Payload | None]: ...


def _https_json(
    *,
    host: str,
    path: str,
    method: HTTPMethod,
    api_key: SecretStr,
    payload: Payload | None,
    timeout_seconds: float,
) -> tuple[int, Payload | None]:
    """A direct, certificate-checked HTTPS request with no redirects or retries."""

    deadline = monotonic() + timeout_seconds
    encoded = (
        json.dumps(payload, separators=(",", ":"), allow_nan=False).encode() if payload else None
    )
    if encoded is not None and len(encoded) > _MAX_REQUEST_BYTES:
        raise ValueError("Provider request exceeds its transport size limit.")
    connection = http.client.HTTPSConnection(
        host, timeout=timeout_seconds, context=ssl.create_default_context()
    )
    abandoned = Event()
    result: Queue[tuple[int, Payload | None] | Exception] = Queue(maxsize=1)

    def exchange() -> None:
        try:
            if abandoned.is_set() or monotonic() >= deadline:
                raise TimeoutError
            connection.connect()
            sock = connection.sock
            if sock is None or abandoned.is_set() or monotonic() >= deadline:
                raise TimeoutError
            sock.settimeout(deadline - monotonic())
            connection.request(
                method,
                path,
                body=encoded,
                headers={
                    "Authorization": f"Bearer {api_key.get_secret_value()}",
                    "Accept": "application/json",
                    "Content-Type": "application/json",
                },
            )
            with connection.getresponse() as response:
                body = response.read(_MAX_JSON_BYTES + 1)
                parsed = _decode_json(body)
                result.put((response.status, parsed))
        except Exception as exc:
            result.put(exc)
        finally:
            connection.close()

    Thread(target=exchange, daemon=True, name="provider-https").start()
    try:
        received = result.get(timeout=max(0, deadline - monotonic()))
    except Empty:
        abandoned.set()
        sock = connection.sock
        if sock is not None:
            with contextlib.suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)
        raise TimeoutError from None
    if isinstance(received, Exception):
        raise received
    return received


def _decode_json(body: bytes) -> Payload | None:
    if len(body) > _MAX_JSON_BYTES:
        return None
    try:
        value = json.loads(body)
    except (ValueError, UnicodeError, RecursionError):
        return None
    return value if isinstance(value, dict) else None


def _safe_json(value: JsonValue, secret: str) -> JsonValue:
    if isinstance(value, str):
        return _SECRET_DISPLAY.sub("[REDACTED]", value.replace(secret, "[REDACTED]"))
    if isinstance(value, list):
        return [_safe_json(item, secret) for item in value]
    if isinstance(value, dict):
        return {
            key.replace(secret, "[REDACTED]"): (
                "[REDACTED]" if key.lower() in _SECRET_FIELDS else _safe_json(item, secret)
            )
            for key, item in value.items()
        }
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


class CappedProvider:
    """Implement the M1 LLMProvider interface and expose generation evidence to the runner."""

    def __init__(
        self,
        name: ProviderName,
        profile: ProviderProfile,
        api_key: SecretStr,
        budget: EpisodeBudget,
        *,
        transport: VendorTransport | None = None,
    ) -> None:
        profile.validate_vendor(name)
        if not isinstance(api_key, SecretStr) or not api_key.get_secret_value():
            raise ProviderConfigError(f"The local {name} API key is missing.")
        self._name = name
        self.profile = profile
        self._api_key = api_key
        self._budget = budget
        self._transport = transport or _https_json
        self._endpoints = _OPENAI if name == "openai" else _DEEPSEEK

    @property
    def name(self) -> ProviderName:
        return self._name

    def preflight(self, timeout_seconds: float = 10.0) -> ProviderPreflight:
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ProviderConfigError("Preflight timeout must be positive and finite.")
        available = None
        if self.profile.discover_model:
            timeout = min(timeout_seconds, self.profile.timeout_seconds)
            models = self._vendor_json(
                "GET", self._endpoints.models, None, monotonic() + timeout, "preflight"
            ).get("data")
            selected = next(
                (
                    model
                    for model in (models if isinstance(models, list) else ())
                    if isinstance(model, dict) and model.get("id") == self.profile.model
                ),
                None,
            )
            if selected is None:
                raise ProviderCallError(
                    "model_unavailable",
                    "The configured model was not listed for the local API credentials.",
                    phase="preflight",
                )
            modalities = selected.get("input_modalities")
            if (
                self.profile.supports_images
                and isinstance(modalities, list)
                and "image" not in modalities
            ):
                raise ProviderCallError(
                    "unsupported_input_modality",
                    "Model discovery reports no image input support for the configured model.",
                    phase="preflight",
                )
            available = True
        return ProviderPreflight(
            provider=self.name, model=self.profile.model, model_available=available
        )

    def complete(self, request: LLMRequest) -> ProviderCompletion:
        start = monotonic()
        deadline = start + min(request.timeout_seconds, self.profile.timeout_seconds)
        output_tokens = self._check_request(request)
        self._budget.ensure_available()

        inputs = self._prepare_inputs(request)
        if self._endpoints.count is None:
            # DeepSeek does not publish an exact multimodal counting endpoint.
            input_tokens = self.profile.context_window_tokens
            payload: Payload = {
                "model": self.profile.model,
                "messages": inputs,
                "max_tokens": output_tokens,
                "stream": False,
            }
            if self.profile.reasoning_effort is not None:
                payload["reasoning_effort"] = self.profile.reasoning_effort
        else:
            prompt: Payload = {
                "model": self.profile.model,
                "input": inputs,
                "truncation": "disabled",
            }
            if self.profile.reasoning_effort is not None:
                prompt["reasoning"] = {"effort": self.profile.reasoning_effort}
            count = self._vendor_json(
                "POST", self._endpoints.count, prompt, deadline, "token_count"
            )
            input_tokens = _token_count(count.get("input_tokens"), phase="token_count")
            if input_tokens + output_tokens > self.profile.context_window_tokens:
                raise ProviderCallError(
                    "token_limit",
                    "Counted prompt and requested output exceed the model context.",
                    phase="budget",
                )
            payload = {
                **prompt,
                "max_output_tokens": output_tokens,
                "service_tier": "default",
                "store": False,
            }
            if self.profile.model == ASTRA_MODEL:
                payload["prompt_cache_options"] = {"ttl": "30m"}
        hold = self._reservation(input_tokens, output_tokens)
        raw: Payload | None = None
        usage: TokenUsage | None = None
        cost: Decimal | None = None
        cost_is_upper_bound: bool | None = None
        if monotonic() >= deadline:
            raise ProviderCallError("timeout", "Generation deadline was exhausted.", phase="budget")
        key = self._budget.reserve(hold)
        try:
            raw = self._vendor_json(
                "POST", self._endpoints.generate, payload, deadline, "generation"
            )
            served_model = raw.get("model")
            if (
                not isinstance(served_model, str)
                or not self._matches_served_model(served_model)
                or (self.name == "openai" and raw.get("service_tier") != "default")
            ):
                raise ProviderCallError(
                    "unexpected_model_or_tier",
                    "Provider response did not match the configured model and standard tier.",
                    phase="generation",
                )
            usage, cost, cost_is_upper_bound = self._usage_cost(raw)
            self._budget.settle(key, usage, cost)
            output = self._output_text(raw)
        except ProviderCallError as exc:
            self._budget.block()
            if exc.raw_response is None:
                exc.raw_response = raw
            exc.latency_seconds = monotonic() - start
            exc.generation_attempted = True
            exc.usage = usage
            exc.cost_usd = cost
            exc.cost_is_upper_bound = cost_is_upper_bound
            exc.reserved_cost_usd = hold.cost_usd
            raise
        except BaseException:
            self._budget.block()
            raise
        request_id = raw.get("id")
        return ProviderCompletion(
            text=output,
            generation=GenerationMetadata(
                provider=self.name,
                model=served_model,
                request_id=request_id if isinstance(request_id, str) else None,
                usage=usage,
            ),
            raw_response=raw,
            cost_usd=cost,
            cost_is_upper_bound=cost_is_upper_bound,
            reserved_cost_usd=hold.cost_usd,
            latency_seconds=monotonic() - start,
        )

    def _matches_served_model(self, served_model: str) -> bool:
        if served_model == self.profile.model:
            return True
        prefix = f"{ASTRA_MODEL}-"
        if (
            self.name != "openai"
            or self.profile.model != ASTRA_MODEL
            or not served_model.startswith(prefix)
        ):
            return False
        suffix = served_model.removeprefix(prefix)
        try:
            return date.fromisoformat(suffix).isoformat() == suffix
        except ValueError:
            return False

    def _check_request(self, request: LLMRequest) -> int:
        if request.model != self.profile.model:
            raise ProviderCallError(
                "model_mismatch",
                "Request model differs from the verified local model.",
                phase="configuration",
            )
        if (
            isinstance(request, ImageLLMRequest)
            and request.images
            and not self.profile.supports_images
        ):
            raise ProviderCallError(
                "unsupported_input_modality",
                "The configured model does not support image input.",
                phase="configuration",
            )
        maximum = request.max_output_tokens or self.profile.max_output_tokens
        minimum = 16 if self.name == "openai" else 1
        if not minimum <= maximum <= self.profile.max_output_tokens:
            raise ProviderCallError(
                "token_limit",
                "Requested output is outside the verified provider token limits.",
                phase="budget",
            )
        return maximum

    def _prepare_inputs(self, request: LLMRequest) -> list[JsonValue]:
        images = request.images if isinstance(request, ImageLLMRequest) else ()
        user_index = next(
            (
                i
                for i in range(len(request.messages) - 1, -1, -1)
                if request.messages[i].role == "user"
            ),
            None,
        )
        if images and user_index is None:
            raise ProviderCallError(
                "image_message_missing",
                "Image inputs require a user message.",
                phase="configuration",
            )
        body_upper = sum(len(image.data) * 4 // 3 + 64 for image in images)
        if body_upper >= _MAX_REQUEST_BYTES:
            raise ProviderCallError(
                "image_request_too_large",
                "Images exceed the inline request budget.",
                phase="configuration",
            )
        inputs: list[JsonValue] = []
        for i, message in enumerate(request.messages):
            if not images or i != user_index:
                inputs.append({"role": message.role, "content": message.text})
                continue
            text_type = "input_text" if self.name == "openai" else "text"
            parts: list[JsonValue] = [{"type": text_type, "text": message.text}]
            for image in images:
                data_url = f"data:{image.media_type};base64,{base64.b64encode(image.data).decode()}"
                detail = self.profile.image_detail
                if self.name == "openai":
                    parts.append({"type": "input_image", "image_url": data_url, "detail": detail})
                else:
                    parts.append(
                        {
                            "type": "image_url",
                            "image_url": {"url": data_url, "detail": detail},
                        }
                    )
            inputs.append({"role": message.role, "content": parts})
        return inputs

    def _reservation(self, input_tokens: int, output_tokens: int) -> _Reservation:
        profile = self.profile
        if input_tokens > profile.max_input_tokens:
            raise ProviderCallError(
                "token_limit",
                "Input exceeds the verified per-call token limit.",
                phase="budget",
            )
        highest_input = max(
            profile.input_usd_per_million,
            profile.cached_input_usd_per_million,
            profile.cache_write_usd_per_million or Decimal(0),
        )
        cost = (
            input_tokens * highest_input + output_tokens * profile.output_usd_per_million
        ) / _TOKENS_PER_MILLION
        if cost > profile.max_cost_usd_per_call:
            raise ProviderCallError(
                "cost_limit",
                "Generation exceeds the verified per-call cost limit.",
                phase="budget",
            )
        return _Reservation(input_tokens, output_tokens, cost)

    def _vendor_json(
        self,
        method: HTTPMethod,
        path: str,
        payload: Payload | None,
        deadline: float,
        phase: Phase,
    ) -> Payload:
        started = monotonic()
        try:
            if started >= deadline:
                raise TimeoutError
            status, data = self._transport(
                host=self._endpoints.host,
                path=path,
                method=method,
                api_key=self._api_key,
                payload=payload,
                timeout_seconds=deadline - started,
            )
            raw = _safe_json(data, self._api_key.get_secret_value())
        except TimeoutError:
            raise ProviderCallError(
                "timeout",
                "Provider operation exceeded its deadline.",
                phase=phase,
                latency_seconds=monotonic() - started,
            ) from None
        except (OSError, http.client.HTTPException, ValueError, RecursionError):
            raise ProviderCallError(
                "transport_error",
                "Could not complete the provider HTTPS operation.",
                phase=phase,
                latency_seconds=monotonic() - started,
            ) from None
        if not 200 <= status < 300:
            raise ProviderCallError(
                "http_error",
                f"Provider returned HTTP status {status}.",
                phase=phase,
                status=status,
                raw_response=raw if isinstance(raw, dict) else None,
                latency_seconds=monotonic() - started,
            )
        if not isinstance(raw, dict):
            raise ProviderCallError(
                "invalid_response",
                "Provider returned no bounded JSON response object.",
                phase=phase,
                status=status,
                latency_seconds=monotonic() - started,
            )
        return raw

    def _usage_cost(self, raw: Payload) -> tuple[TokenUsage, Decimal, bool]:
        reported = raw.get("usage")
        if not isinstance(reported, dict) or reported.get("server_tool_use"):
            raise _usage_error()
        if self.name == "openai":
            input_tokens = _token_count(reported.get("input_tokens"))
            output_tokens = _token_count(reported.get("output_tokens"))
            details = reported.get("input_tokens_details")
            if not isinstance(details, dict):
                raise _usage_error()
            cached = _token_count(details.get("cached_tokens"))
            written = _cache_writes(details)
        else:
            input_tokens = _token_count(reported.get("prompt_tokens"))
            output_tokens = _token_count(reported.get("completion_tokens"))
            cached = _token_count(reported.get("prompt_cache_hit_tokens"))
            if _token_count(reported.get("prompt_cache_miss_tokens")) + cached != input_tokens:
                raise _usage_error()
            written = 0
        total = _token_count(reported.get("total_tokens"))
        write_price = self.profile.cache_write_usd_per_million
        ordinary = input_tokens - cached - (written or 0)
        if (
            total != input_tokens + output_tokens
            or ordinary < 0
            or (written and write_price is None)
        ):
            raise _usage_error()
        ordinary_price = self.profile.input_usd_per_million
        cost_is_upper_bound = (
            written is None
            and ordinary > 0
            and write_price is not None
            and write_price != ordinary_price
        )
        if written is None and write_price is not None:
            # Without the write breakdown, price uncategorized tokens at the higher rate.
            ordinary_price = max(ordinary_price, write_price)
        estimated_cost = (
            ordinary * ordinary_price
            + cached * self.profile.cached_input_usd_per_million
            + (written or 0) * (write_price or Decimal(0))
            + output_tokens * self.profile.output_usd_per_million
        ) / _TOKENS_PER_MILLION
        return (
            TokenUsage(input_tokens=input_tokens, output_tokens=output_tokens),
            estimated_cost,
            cost_is_upper_bound,
        )

    def _output_text(self, raw: Payload) -> str:
        if self.name == "openai" and raw.get("status") == "completed":
            chunks: list[str] = []
            output = raw.get("output")
            for item in output if isinstance(output, list) else []:
                if not isinstance(item, dict) or item.get("type") != "message":
                    continue
                content = item.get("content")
                for part in content if isinstance(content, list) else []:
                    if isinstance(part, dict) and part.get("type") == "output_text":
                        text = part.get("text")
                        if isinstance(text, str):
                            chunks.append(text)
            if "".join(chunks).strip():
                return "".join(chunks)
        if self.name == "deepseek":
            choices = raw.get("choices")
            if (
                isinstance(choices, list)
                and choices
                and isinstance(choice := choices[0], dict)
                and choice.get("finish_reason") == "stop"
                and isinstance(message := choice.get("message"), dict)
            ):
                value = message.get("content")
                if isinstance(value, str) and value.strip():
                    return value
        raise ProviderCallError(
            "incomplete_response",
            "Provider did not complete a nonempty text response.",
            phase="generation",
        )


def _cache_writes(details: Payload) -> int | None:
    aggregate = details.get("cache_write_tokens")
    written = _token_count(aggregate) if aggregate is not None else None
    ttl = details.get("cache_write_tokens_details")
    if ttl is None:
        return written
    if not isinstance(ttl, dict):
        raise _usage_error()
    # This client only requests 30-minute retention and has no 12-hour rate card.
    if _token_count(ttl.get("ttl_12h_tokens")):
        raise _usage_error()
    short = _token_count(ttl.get("ttl_30m_tokens"))
    if written is not None and written != short:
        raise _usage_error()
    return short


def _usage_error(phase: Phase = "generation") -> ProviderCallError:
    return ProviderCallError(
        "unverified_usage",
        "Provider did not report consistent token accounting.",
        phase=phase,
    )


def _token_count(value: JsonValue, phase: Phase = "generation") -> int:
    if type(value) is not int or value < 0:
        raise _usage_error(phase)
    return value
