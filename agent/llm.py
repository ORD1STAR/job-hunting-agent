"""LLM access with structured (Pydantic-validated) outputs.

`AnthropicLLM` calls the Claude API through the official SDK. `FakeLLM` returns
canned objects so the pipeline and the tests run offline.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)

SCORING_MODEL = "claude-sonnet-5-5"  # scoring and writing
EXTRACTION_MODEL = "claude-haiku-5-5"  # cheap extraction


class LLMError(RuntimeError):
    """The model refused or returned no usable output."""


@dataclass
class Usage:
    model: str
    input_tokens: int
    output_tokens: int


@dataclass
class LLMResult:
    parsed: BaseModel
    usage: Usage


class LLM(Protocol):
    def structured(
        self, *, model: str, system: str, user: str, schema: type[T], max_tokens: int = 4000
    ) -> LLMResult: ...


class AnthropicLLM:
    """Claude via `messages.parse`, which validates the reply against the Pydantic schema."""

    def __init__(self, client=None, effort: str = "low"):
        if client is None:
            import anthropic

            client = anthropic.Anthropic()
        self.client = client
        self.effort = effort

    def structured(self, *, model, system, user, schema, max_tokens=4000) -> LLMResult:
        response = self.client.messages.parse(
            model=model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_format=schema,
            output_config={"effort": self.effort},
        )
        if response.stop_reason == "refusal" or response.parsed_output is None:
            raise LLMError(f"no structured output (stop_reason={response.stop_reason})")
        usage = Usage(model, response.usage.input_tokens, response.usage.output_tokens)
        return LLMResult(response.parsed_output, usage)


@dataclass
class FakeLLM:
    """Offline stand-in: `responders[SchemaName](system, user)` builds the reply."""

    responders: dict[str, Callable[[str, str], BaseModel]] = field(default_factory=dict)
    calls: list[dict] = field(default_factory=list)

    def structured(self, *, model, system, user, schema, max_tokens=4000) -> LLMResult:
        self.calls.append(
            {"model": model, "schema": schema.__name__, "system": system, "user": user}
        )
        responder = self.responders.get(schema.__name__)
        if responder is None:
            raise LLMError(f"FakeLLM has no responder for {schema.__name__}")
        parsed = responder(system, user)
        tokens_in = (len(system) + len(user)) // 4
        return LLMResult(schema.model_validate(parsed.model_dump()), Usage(model, tokens_in, 200))
