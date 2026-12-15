"""Typed provenance and source for generated policies."""

from hashlib import sha256

from pydantic import Field

from recoverability.schemas.robot import Snapshot


class TokenUsage(Snapshot):
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)


class GenerationMetadata(Snapshot):
    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)
    request_id: str | None = None
    usage: TokenUsage | None = None


class ProgramSource(Snapshot):
    source: str = Field(min_length=1)
    generation: GenerationMetadata | None = None

    @property
    def source_sha256(self) -> str:
        return sha256(self.source.encode("utf-8")).hexdigest()


class ValidatedProgram(Snapshot):
    program: ProgramSource
    validator_version: str = Field(min_length=1)
