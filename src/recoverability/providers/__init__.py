"""Provider-neutral text generation contracts."""

from typing import Literal, Protocol

from pydantic import Field

from recoverability.errors import HarnessError
from recoverability.schemas.program import GenerationMetadata
from recoverability.schemas.robot import Snapshot


class ProviderError(HarnessError):
    """A text completion could not be obtained."""


class LLMMessage(Snapshot):
    role: Literal["system", "user", "assistant"]
    text: str


class LLMRequest(Snapshot):
    model: str = Field(min_length=1)
    messages: tuple[LLMMessage, ...] = Field(min_length=1)
    timeout_seconds: float = Field(gt=0)
    max_output_tokens: int | None = Field(default=None, gt=0)


class LLMResponse(Snapshot):
    text: str
    generation: GenerationMetadata


class LLMProvider(Protocol):
    @property
    def name(self) -> str: ...

    def complete(self, request: LLMRequest) -> LLMResponse:
        """Generate one completion or raise ProviderError."""
        ...


class OpenAIProvider(LLMProvider, Protocol):
    @property
    def name(self) -> Literal["openai"]: ...


class DeepSeekProvider(LLMProvider, Protocol):
    @property
    def name(self) -> Literal["deepseek"]: ...
