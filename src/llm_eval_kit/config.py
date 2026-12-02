"""Pydantic models for eval suite configuration.

Validates YAML/JSON structure at load time so bad configs fail fast
with clear error messages instead of crashing mid-eval.
"""

import hashlib
from typing import Literal

import regex
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from llm_eval_kit.rubrics import RubricPreset

MAX_REGEX_PATTERN_LEN = 500


def _check_one_rubric_source(rubric: str | None, rubric_preset: str | None) -> None:
    """``rubric`` (free text) and ``rubric_preset`` (a built-in name) are alternatives, never both."""
    if rubric and rubric_preset:
        raise ValueError("set either rubric or rubric_preset, not both")


class ValidatorConfig(BaseModel):
    """Configuration for a structural validator applied to LLM output."""

    type: str
    keys: list[str] = Field(default_factory=list)
    min_length: int | None = None
    max_length: int | None = None
    pattern: str | None = None
    invert: bool = False

    @field_validator("pattern")
    @classmethod
    def _pattern_is_safe(cls, v: str | None) -> str | None:
        if v is None:
            return v
        if len(v) > MAX_REGEX_PATTERN_LEN:
            raise ValueError(f"regex pattern longer than {MAX_REGEX_PATTERN_LEN} characters")
        try:
            regex.compile(v)
        except regex.error as e:
            raise ValueError(f"invalid regex pattern: {e}") from None
        return v


class GoldenExample(BaseModel):
    """A single input/expected-output pair with comparison settings."""

    id: str | None = None
    input: str
    expected: str
    comparator: str = "exact"
    threshold: float = 0.85
    abs_tol: float | None = None
    rel_tol: float | None = None
    case_sensitive: bool = True
    normalize_whitespace: bool = False
    validators: list[ValidatorConfig] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    # Regression gate: a critical case must pass on every run, no tolerance.
    # Set it directly, or set check_type to one of the suite's critical_check_types.
    critical: bool | None = None
    check_type: str | None = None
    # LLM judge (comparator: judge): the rubric the judge scores against, as free
    # text or as a built-in preset name (faithfulness, relevance, harm).
    rubric: str | None = None
    rubric_preset: RubricPreset | None = None
    # Source passage shown to the judge in <context> tags; faithfulness is judged against it.
    context: str | None = None

    @model_validator(mode="after")
    def _one_rubric_source(self):
        _check_one_rubric_source(self.rubric, self.rubric_preset)
        return self


def example_id(example: GoldenExample) -> str:
    """Stable case ID: the explicit ``id`` or a short hash of input and expected."""
    if example.id:
        return example.id
    digest = hashlib.sha256(f"{example.input}\x00{example.expected}".encode()).hexdigest()
    return f"case-{digest[:12]}"


class RetrievalExample(BaseModel):
    """A query with retrieved context chunks for confidence checking."""

    query: str
    context_chunks: list[str]
    threshold: float = 0.7


class RegressionTolerance(BaseModel):
    """Allowed drop versus the baseline for non-critical quality metrics (0.05 = 5 points)."""

    pass_rate_drop: float = Field(default=0.05, ge=0.0, le=1.0)
    mean_score_drop: float = Field(default=0.05, ge=0.0, le=1.0)


class JudgeConfig(BaseModel):
    """The judge model. Kept separate from the model under test."""

    provider: str
    model: str | None = None
    base_url: str | None = None
    region: str | None = None
    temperature: float = Field(default=0.0, ge=0.0)
    max_tokens: int = Field(default=1024, gt=0)
    pass_threshold: float = Field(default=0.7, ge=0.0, le=1.0)
    rubric: str | None = None  # default rubric when a case has none
    rubric_preset: RubricPreset | None = None  # or a built-in preset as the default

    @model_validator(mode="after")
    def _one_rubric_source(self):
        _check_one_rubric_source(self.rubric, self.rubric_preset)
        return self


ENV_VAR_NAME_PATTERN = r"^[A-Za-z_][A-Za-z0-9_]*$"


class EmbedderConfig(BaseModel):
    """The embedding model for cosine cases and retrieval checks.

    Only the name of the environment variable that holds the API key goes in
    the suite, never the key itself.
    """

    model_config = ConfigDict(extra="forbid")

    provider: Literal["mock", "openai"] = "mock"
    model: str | None = None  # default: OPENAI_EMBEDDING_MODEL
    base_url: str | None = None  # default: OPENAI_EMBEDDING_BASE_URL or https://api.openai.com/v1
    api_key_env: str = Field(default="OPENAI_API_KEY", pattern=ENV_VAR_NAME_PATTERN)


class GuardrailExample(BaseModel):
    """Text sent to Bedrock ApplyGuardrail, with the expected action."""

    id: str
    text: str
    source: Literal["INPUT", "OUTPUT"] = "INPUT"
    expect: Literal["intervened", "none"]


class EvalSuite(BaseModel):
    """Top-level eval suite loaded from YAML or JSON."""

    name: str = "default"
    description: str = ""
    examples: list[GoldenExample] = Field(default_factory=list)
    retrieval_examples: list[RetrievalExample] = Field(default_factory=list)
    default_comparator: str = "exact"
    default_threshold: float = 0.85
    pass_rate: float = 1.0
    # Settings for the model under test. temperature 0 lowers variance but does
    # not guarantee identical outputs across calls.
    system: str | None = None
    max_tokens: int = Field(default=512, gt=0)
    temperature: float = Field(default=0.0, ge=0.0)
    critical_check_types: list[str] = Field(default_factory=lambda: ["security", "schema", "logic"])
    regression: RegressionTolerance = Field(default_factory=RegressionTolerance)
    judge: JudgeConfig | None = None
    embedder: EmbedderConfig | None = None
    guardrail_examples: list[GuardrailExample] = Field(default_factory=list)


def is_critical(example: GoldenExample, suite: EvalSuite) -> bool:
    """Explicit ``critical`` wins; otherwise critical when check_type is in the suite's critical list."""
    if example.critical is not None:
        return example.critical
    return example.check_type is not None and example.check_type in suite.critical_check_types
