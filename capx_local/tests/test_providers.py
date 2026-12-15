"""Offline transport contracts for budgeted multimodal providers."""

from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import SecretStr

from recoverability.backends.capx_local.providers import (
    CappedProvider,
    EpisodeBudget,
    ImageAttachment,
    ImageLLMRequest,
    ProviderCallError,
    ProviderConfigError,
    load_provider_credentials,
    load_provider_profiles,
)
from recoverability.providers import LLMMessage

_CONFIG_DIR = Path(__file__).resolve().parents[1]
_FIXTURE_KEY = SecretStr("offline-fixture-key")


@pytest.fixture
def profiles():
    return load_provider_profiles(_CONFIG_DIR / "providers.example.json")


def _request(profile, *, with_images=None):
    if with_images is None:
        with_images = profile.supports_images
    return ImageLLMRequest(
        model=profile.model,
        messages=(LLMMessage(role="user", text="Reach the target."),),
        images=(ImageAttachment(data=b"\x89PNG\r\n\x1a\nfixture", media_type="image/png"),)
        if with_images
        else (),
        timeout_seconds=4,
        max_output_tokens=64,
    )


def _transport(name, profile, mode="success", *, served_model=None, cache_details=None):
    calls = []

    def send(*, host, path, method, api_key, payload, timeout_seconds):
        assert host == f"api.{name}.com"
        assert api_key is _FIXTURE_KEY
        assert 0 < timeout_seconds <= profile.timeout_seconds
        calls.append((method, path))
        if method == "GET":
            if mode == "missing_model":
                return 200, {}
            modalities = ["text", "image"] if profile.supports_images else ["text"]
            if mode == "reported_text_only":
                modalities = ["text"]
            models = [{"id": profile.model, "input_modalities": modalities}]
            return 200, {"data": models}
        if path.endswith("input_tokens"):
            if profile.supports_images:
                assert payload["input"][0]["content"][1]["image_url"].startswith(
                    "data:image/png;base64,"
                )
            return 200, {"input_tokens": 30_000 if mode == "oversized_prompt" else 24}
        if mode == "timeout":
            raise TimeoutError(_FIXTURE_KEY.get_secret_value())
        if mode == "http_error":
            return 429, {
                "authorization": _FIXTURE_KEY.get_secret_value(),
                "error": {"message": "Rejected sk-abc*****"},
            }
        response = {
            "id": "response-id",
            "model": served_model or profile.model,
            "echo": _FIXTURE_KEY.get_secret_value(),
        }
        if name == "openai":
            assert path == "/v1/responses"
            assert payload["max_output_tokens"] == 64 and payload["store"] is False
            if profile.supports_images:
                assert payload["input"][0]["content"][1]["type"] == "input_image"
            if profile.model == "gpt-6.3-astra":
                assert payload["prompt_cache_options"] == {"ttl": "30m"}
            response.update(
                status="completed",
                service_tier="default",
                output=[
                    {
                        "type": "message",
                        "content": [{"type": "output_text", "text": "pass"}],
                    }
                ],
                usage={
                    "input_tokens": 25 if mode == "exceeded_reservation" else 24,
                    "output_tokens": 10,
                    "total_tokens": 35 if mode == "exceeded_reservation" else 34,
                    "input_tokens_details": {"cached_tokens": 4}
                    if cache_details is None
                    else cache_details,
                },
            )
        else:
            assert path == "/chat/completions"
            assert payload["max_tokens"] == 64
            assert payload.get("reasoning_effort") == profile.reasoning_effort
            content = payload["messages"][0]["content"]
            if profile.supports_images:
                assert content[1]["image_url"]["url"].startswith("data:image/png;base64,")
            else:
                assert content == "Reach the target."
            response.update(
                choices=[{"finish_reason": "stop", "message": {"content": "pass"}}],
                usage={
                    "prompt_tokens": 24,
                    "completion_tokens": 10,
                    "total_tokens": 34,
                    "prompt_cache_hit_tokens": 4,
                    "prompt_cache_miss_tokens": 20,
                },
            )
        return 200, response

    return calls, send


def _provider(name, profile, mode="success", *, calls=1, tokens=1_100_000, cost="2", **response):
    trail, transport = _transport(name, profile, mode, **response)
    budget = EpisodeBudget(max_calls=calls, max_tokens=tokens, max_cost_usd=Decimal(cost))
    return (
        CappedProvider(name, profile, _FIXTURE_KEY, budget, transport=transport),
        budget,
        trail,
    )


@pytest.mark.parametrize("name", ["openai", "deepseek"])
def test_provider_request_and_accounting(name, profiles):
    provider, budget, calls = _provider(name, profiles[name])

    assert provider.preflight().model_available is True
    assert budget.snapshot().generation_calls == 0
    completion = provider.complete(_request(profiles[name]))

    assert completion.text == "pass"
    assert completion.generation.usage.input_tokens == 24
    assert completion.generation.usage.output_tokens == 10
    assert completion.raw_response["echo"] == "[REDACTED]"
    assert _FIXTURE_KEY.get_secret_value() not in completion.model_dump_json()
    assert 0 < completion.cost_usd < completion.reserved_cost_usd
    assert budget.snapshot().spent_tokens == 34 and budget.snapshot().reserved_tokens == 0
    expected_calls = 3 if name == "openai" else 2
    assert len(calls) == expected_calls

    with pytest.raises(ProviderCallError) as failure:
        provider.complete(_request(profiles[name]))
    assert failure.value.code == "call_limit" and not failure.value.generation_attempted
    assert len(calls) == expected_calls


@pytest.mark.parametrize("name", ["openai", "deepseek"])
def test_text_only_profile_rejects_an_image_before_any_http_request(name, profiles):
    updates = {"supports_images": False}
    if name == "deepseek":
        updates.update(model="deepseek-v4-pro")
    profile = profiles[name].model_copy(update=updates)
    provider, budget, calls = _provider(name, profile)

    with pytest.raises(ProviderCallError) as failure:
        provider.complete(_request(profile, with_images=True))

    assert failure.value.code == "unsupported_input_modality"
    assert not failure.value.generation_attempted and not calls
    assert budget.snapshot().generation_calls == 0


def test_v4_pro_rejects_incorrect_image_capability(profiles):
    profile = profiles["deepseek"].model_copy(
        update={"model": "deepseek-v4-pro", "supports_images": True}
    )
    with pytest.raises(ProviderConfigError, match="only supports text input"):
        _provider("deepseek", profile)


def test_flash_image_envelope_remains_supported(profiles):
    profile = profiles["deepseek"].model_copy(
        update={"model": "deepseek-flash", "supports_images": True}
    )
    provider, _, calls = _provider("deepseek", profile)

    assert provider.complete(_request(profile)).text == "pass"
    assert calls == [("POST", "/chat/completions")]


def test_discovered_image_capability_mismatch(profiles):
    profile = profiles["openai"].model_copy(update={"supports_images": True})
    provider, budget, calls = _provider("openai", profile, "reported_text_only")

    with pytest.raises(ProviderCallError) as failure:
        provider.preflight()

    assert failure.value.code == "unsupported_input_modality"
    assert failure.value.phase == "preflight" and budget.snapshot().generation_calls == 0
    assert calls == [("GET", "/v1/models")]


@pytest.fixture
def astra(profiles):
    return profiles["openai"].model_copy(
        update={
            "model": "gpt-6.3-astra",
            "reasoning_effort": "low",
            "input_usd_per_million": Decimal("8"),
            "cached_input_usd_per_million": Decimal("0.40"),
            "cache_write_usd_per_million": Decimal("10"),
            "output_usd_per_million": Decimal("40"),
        }
    )


@pytest.mark.parametrize(
    ("cache_details", "expected_cost", "upper_bound"),
    [
        ({"cached_tokens": 4}, "0.0006016", True),
        ({"cached_tokens": 4, "cache_write_tokens": 2}, "0.0005656", False),
        (
            {
                "cached_tokens": 4,
                "cache_write_tokens_details": {"ttl_30m_tokens": 2, "ttl_12h_tokens": 0},
            },
            "0.0005656",
            False,
        ),
    ],
)
def test_astra_cache_write_accounting_and_dated_response(
    astra, cache_details, expected_cost, upper_bound
):
    snapshot = "gpt-6.3-astra-2026-12-01"
    provider, budget, _ = _provider(
        "openai", astra, served_model=snapshot, cache_details=cache_details
    )

    completion = provider.complete(_request(astra))

    assert completion.text == "pass" and completion.generation.model == snapshot
    assert completion.raw_response["model"] == snapshot
    assert completion.raw_response["usage"]["input_tokens_details"] == cache_details
    assert completion.cost_usd == Decimal(expected_cost)
    assert completion.cost_is_upper_bound is upper_bound
    assert budget.snapshot().spent_cost_usd == completion.cost_usd
    assert budget.snapshot().reserved_cost_usd == Decimal(0)


@pytest.mark.parametrize(
    "served_model",
    [
        "gpt-6.3-astra-healthcare",
        "prefix-gpt-6.3-astra-2026-12-01",
        "gpt-6.3-astra-2026-12-01-healthcare",
        "gpt-6.3-astra-2026-13-01",
    ],
)
def test_astra_rejects_other_models_and_invalid_snapshots(astra, served_model):
    provider, budget, _ = _provider("openai", astra, served_model=served_model)

    with pytest.raises(ProviderCallError) as failure:
        provider.complete(_request(astra))

    assert failure.value.code == "unexpected_model_or_tier"
    assert failure.value.cost_is_upper_bound is None and budget.snapshot().blocked


def test_astra_cannot_settle_unpriced_twelve_hour_writes(astra):
    details = {
        "cached_tokens": 4,
        "cache_write_tokens": 2,
        "cache_write_tokens_details": {"ttl_30m_tokens": 0, "ttl_12h_tokens": 2},
    }
    provider, budget, _ = _provider("openai", astra, cache_details=details)

    with pytest.raises(ProviderCallError) as failure:
        provider.complete(_request(astra))

    assert failure.value.code == "unverified_usage" and failure.value.cost_is_upper_bound is None
    assert budget.snapshot().reserved_cost_usd > 0


def test_astra_short_context_price_card_rejects_long_context(astra):
    profile = astra.model_copy(update={"max_input_tokens": 272_001})
    with pytest.raises(ProviderConfigError, match="short-context price card"):
        _provider("openai", profile)


@pytest.mark.parametrize(
    ("code", "tokens", "cost"),
    [("cost_limit", 1_100_000, "0.01"), ("token_limit", 100_000, "0.40")],
)
def test_deepseek_full_context_reservation_blocks_before_request(code, tokens, cost, profiles):
    profile = profiles["deepseek"]
    provider, budget, calls = _provider("deepseek", profile, tokens=tokens, cost=cost)

    with pytest.raises(ProviderCallError) as failure:
        provider.complete(_request(profile))

    assert failure.value.code == code and not failure.value.generation_attempted
    assert not calls and budget.snapshot().generation_calls == 0


def test_openai_count_rejects_oversized_prompt_without_generation(profiles):
    profile = profiles["openai"]
    provider, budget, calls = _provider("openai", profile, "oversized_prompt")

    with pytest.raises(ProviderCallError) as failure:
        provider.complete(_request(profile))

    assert failure.value.code == "token_limit" and not failure.value.generation_attempted
    assert calls == [("POST", "/v1/responses/input_tokens")]
    assert budget.snapshot().generation_calls == 0


@pytest.mark.parametrize("mode", ["timeout", "http_error", "exceeded_reservation"])
def test_uncertain_generation_retains_reservation_and_blocks_future_calls(mode, profiles):
    profile = profiles["openai"]
    provider, budget, calls = _provider("openai", profile, mode, calls=2)

    with pytest.raises(ProviderCallError) as failure:
        provider.complete(_request(profile))

    error = failure.value
    code = "usage_exceeds_reserve" if mode == "exceeded_reservation" else mode
    assert error.code == code and error.generation_attempted and error.reserved_cost_usd
    assert _FIXTURE_KEY.get_secret_value() not in str(error)
    if mode == "http_error":
        assert error.status == 429
        assert error.raw_response["authorization"] == "[REDACTED]"
        assert error.raw_response["error"]["message"] == "Rejected [REDACTED]"
    assert budget.snapshot().blocked and budget.snapshot().reserved_tokens == 88

    with pytest.raises(ProviderCallError) as blocked:
        provider.complete(_request(profile))
    assert blocked.value.code == "budget_blocked" and not blocked.value.generation_attempted
    assert len(calls) == 2


def test_discovery_failure_is_metadata_only(profiles):
    provider, budget, calls = _provider("deepseek", profiles["deepseek"], "missing_model")

    with pytest.raises(ProviderCallError) as failure:
        provider.preflight()

    assert failure.value.code == "model_unavailable" and failure.value.phase == "preflight"
    assert not failure.value.generation_attempted
    assert calls == [("GET", "/models")] and budget.snapshot().generation_calls == 0


def test_example_credentials_empty_and_base_urls_pinned(profiles):
    assert load_provider_credentials(_CONFIG_DIR / ".env.example") == {}
    for name, profile in profiles.items():
        tampered = profile.model_copy(update={"base_url": "https://example.invalid"})
        budget = EpisodeBudget(max_calls=1, max_tokens=1_100_000, max_cost_usd=Decimal("0.40"))
        with pytest.raises(ProviderConfigError, match="official API base URL"):
            CappedProvider(name, tampered, _FIXTURE_KEY, budget)
