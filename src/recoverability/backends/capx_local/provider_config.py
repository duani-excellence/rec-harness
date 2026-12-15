"""Local-only model, price, and API credential configuration."""

import json
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Annotated, Literal, Self
from urllib.parse import urlsplit

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    ValidationError,
    model_validator,
)

from recoverability.errors import ConfigurationError

type ProviderName = Literal["openai", "deepseek"]
type Price = Annotated[Decimal, Field(gt=0, max_digits=12, decimal_places=8)]
type TokenLimit = Annotated[int, Field(strict=True, gt=0, le=10_000_000)]

ASTRA_MODEL = "gpt-6.3-astra"
_ASTRA_SHORT_CONTEXT_INPUT = 272_000

_API_KEY_NAMES: dict[ProviderName, str] = {
    "openai": "OPENAI_API_KEY",
    "deepseek": "DEEPSEEK_API_KEY",
}
_OFFICIAL_DOC_HOSTS: dict[ProviderName, frozenset[str]] = {
    "openai": frozenset({"openai.com", "developers.openai.com", "platform.openai.com"}),
    "deepseek": frozenset({"api-docs.deepseek.com"}),
}
_OFFICIAL_BASE_URLS: dict[ProviderName, str] = {
    "openai": "https://api.openai.com/v1",
    "deepseek": "https://api.deepseek.com",
}


class ProviderConfigError(ConfigurationError):
    """Provider configuration needs local operator input."""


class ProviderProfile(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    model: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,159}$", strict=True)
    base_url: str
    supports_images: bool = Field(strict=True)
    discover_model: bool = Field(strict=True)
    reasoning_effort: Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"] | None
    image_detail: Literal["low", "high", "auto"] = "low"
    timeout_seconds: float = Field(gt=0, le=3600, strict=True)
    max_retries: int = Field(ge=0, le=0, strict=True)
    context_window_tokens: TokenLimit
    max_input_tokens: TokenLimit
    max_output_tokens: TokenLimit
    max_cost_usd_per_call: Price
    input_usd_per_million: Price
    cached_input_usd_per_million: Price
    cache_write_usd_per_million: Price | None = None
    output_usd_per_million: Price
    price_source: str
    price_verified_at: date

    @model_validator(mode="after")
    def validate_limits(self) -> Self:
        if self.max_input_tokens > self.context_window_tokens:
            raise ValueError("Input limit cannot exceed the verified context window.")
        if self.max_output_tokens > self.context_window_tokens:
            raise ValueError("Output limit cannot exceed the verified context window.")
        if self.price_verified_at > date.today():
            raise ValueError("Price verification date cannot be in the future.")
        return self

    def validate_vendor(self, provider: ProviderName) -> None:
        if self.base_url != _OFFICIAL_BASE_URLS.get(provider):
            raise ProviderConfigError(f"{provider} requires its pinned official API base URL.")
        try:
            source = urlsplit(self.price_source)
            if (
                source.scheme != "https"
                or source.hostname not in _OFFICIAL_DOC_HOSTS[provider]
                or source.username is not None
                or source.password is not None
                or source.port not in (None, 443)
            ):
                raise ValueError
        except (KeyError, ValueError):
            raise ProviderConfigError(
                f"{provider} pricing requires an official HTTPS source."
            ) from None
        if provider == "openai" and self.max_output_tokens < 16:
            raise ProviderConfigError("OpenAI Responses requires at least 16 output tokens.")
        if provider == "openai" and self.model == ASTRA_MODEL:
            if self.max_input_tokens > _ASTRA_SHORT_CONTEXT_INPUT:
                raise ProviderConfigError(
                    "The Astra short-context price card permits 272000 input tokens."
                )
            if self.cache_write_usd_per_million is None:
                raise ProviderConfigError(
                    "The Astra price card needs the 30-minute cache-write rate."
                )
        if provider == "deepseek":
            if self.reasoning_effort not in {None, "none", "low", "high", "max"}:
                raise ProviderConfigError("Unsupported DeepSeek reasoning effort.")
            if self.max_output_tokens > 393_216:
                raise ProviderConfigError("DeepSeek Chat permits at most 393216 output tokens.")
            if self.max_input_tokens != self.context_window_tokens:
                raise ProviderConfigError(
                    "DeepSeek input reservation must equal the verified model context window."
                )
            if self.cache_write_usd_per_million is not None:
                raise ProviderConfigError("DeepSeek Chat has no separate cache-write token rate.")
            if self.model in {
                "deepseek-v4-flash-vision-exp",
                "deepseek-v4-flash",
            }:
                raise ProviderConfigError("Use the active DeepSeek Flash ID deepseek-flash.")
            if self.model == "deepseek-v4-pro" and self.supports_images:
                raise ProviderConfigError("DeepSeek V4 Pro only supports text input.")
            if self.model in {"deepseek-flash", "deepseek-v4-pro"} and (
                self.context_window_tokens < 1_048_576
            ):
                raise ProviderConfigError(
                    "The DeepSeek input reserve must cover the model's 1M context."
                )


def load_provider_profiles(path: Path) -> dict[ProviderName, ProviderProfile]:
    try:
        values = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError):
        raise ProviderConfigError("Cannot read the local provider configuration JSON.") from None
    if not isinstance(values, dict) or not values or values.keys() - _API_KEY_NAMES.keys():
        raise ProviderConfigError(
            "Provider configuration must contain openai or deepseek profiles."
        )
    profiles: dict[ProviderName, ProviderProfile] = {}
    for name in _API_KEY_NAMES:
        if name not in values:
            continue
        try:
            profile = ProviderProfile.model_validate(values[name])
        except ValidationError:
            raise ProviderConfigError(
                f"The {name} profile needs a model, input capability, verified rates and limits."
            ) from None
        profile.validate_vendor(name)
        profiles[name] = profile
    return profiles


def load_provider_credentials(path: Path) -> dict[ProviderName, SecretStr]:
    """Read known assignments from .env without invoking a shell or process environment."""

    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError):
        raise ProviderConfigError("Cannot read the local provider credentials file.") from None
    key_names = {variable: name for name, variable in _API_KEY_NAMES.items()}
    credentials: dict[ProviderName, SecretStr] = {}
    seen: set[str] = set()
    for line in lines:
        name, equals, value = line.strip().removeprefix("export ").partition("=")
        name = name.strip()
        if not equals or name not in key_names:
            continue
        if name in seen:
            raise ProviderConfigError(f"Local credentials contain duplicate {name} assignments.")
        seen.add(name)
        value = value.strip()
        if len(value) > 1 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        if value:
            if (
                not value.isascii()
                or not value.isprintable()
                or any(char.isspace() for char in value)
            ):
                raise ProviderConfigError(f"The {name} assignment is invalid.")
            credentials[key_names[name]] = SecretStr(value)
    return credentials
