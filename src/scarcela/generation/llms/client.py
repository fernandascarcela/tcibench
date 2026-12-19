"""Client for OpenAI-compatible LLM endpoints."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from typing import Any, Literal

from openai import OpenAI


# Values shown by LM Studio for the loaded model.
LM_STUDIO_RESOURCES = (
    "quantization",         # e.g. "Q4_K_M"
    "model_size_gb",        # size of the model file
    "context_length",       # context loaded, in tokens
    "estimated_memory_gb",  # LM Studio estimate for the model plus context
    "gpu",                  # GPU of the server
)


@dataclass(frozen=True)
class LLMConfig:
    """
    Configuration for an OpenAI-compatible language model.

    `provider` is "lm_studio" (local server) or "api" (hosted service).
    `resources` records the memory used by the model and is never sent to the
    endpoint: every key of LM_STUDIO_RESOURCES is required for LM Studio, and
    the field is optional for APIs.
    """

    model: str
    base_url: str
    max_tokens: int
    provider: Literal["lm_studio", "api"]
    api_key: str | None = None
    temperature: float = 0.7
    generation_kwargs: dict[str, Any] = field(default_factory=dict)
    resources: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.provider not in ("lm_studio", "api"):
            raise ValueError(f"{self.model}: provider must be 'lm_studio' or 'api'.")

        if self.provider == "lm_studio":
            resources = self.resources or {}
            missing = [key for key in LM_STUDIO_RESOURCES if resources.get(key) in (None, "")]
            if missing:
                raise ValueError(f"{self.model}: LM Studio models need the resources {missing}.")


@dataclass(frozen=True)
class LLMResponse:
    """Records and token usage returned by one generation request."""

    records: list[dict[str, Any]]
    input_tokens: int | None = None
    output_tokens: int | None = None


class LLMClient:
    """Send structured requests to an OpenAI-compatible LLM endpoint."""

    def __init__(self, config: LLMConfig) -> None:
        self.config = config
        self.client = OpenAI(base_url=config.base_url, api_key=config.api_key or "local-api")

    def generate(self, messages: list[dict[str, str]], schema: dict[str, Any], *, seed: int) -> LLMResponse:
        """Generate structured records. The seed is sent but not assumed to make the output deterministic."""
        response = self.client.chat.completions.create(
            model=self.config.model,
            messages=messages,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
            seed=seed,
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "synthetic_records", "strict": True, "schema": schema},
            },
            **self.config.generation_kwargs,
        )
        choice = response.choices[0]
        if choice.finish_reason == "length":
            raise RuntimeError(
                "The LLM response was truncated because the token limit was reached. "
                "Increase max_tokens or request fewer records per generation call."
            )

        records = _parse_records(choice.message.content)
        usage = response.usage
        return LLMResponse(
            records=records,
            input_tokens=usage.prompt_tokens if usage is not None else None,
            output_tokens=usage.completion_tokens if usage is not None else None,
        )


def _parse_records(content: str | None) -> list[Any]:
    """Return the "records" list of a structured response."""
    if not content:
        raise ValueError("The LLM returned an empty response.")
    try:
        payload = json.loads(content)
    except json.JSONDecodeError as exc:
        raise ValueError("The LLM returned invalid JSON.") from exc
    if not isinstance(payload, dict):
        raise ValueError("The LLM response must be a JSON object.")
    records = payload.get("records")
    if not isinstance(records, list):
        raise ValueError("The LLM response must contain a 'records' list.")
    return records
