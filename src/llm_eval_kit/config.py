"""Pydantic models for eval suite configuration.

Validates YAML/JSON structure at load time so bad configs fail fast
with clear error messages instead of crashing mid-eval.
"""

import hashlib
import re
from typing import Literal
from urllib.parse import urlsplit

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
    # Paired swap checks: the largest allowed mean absolute gap between the two versions' comparator scores.
    paired_swap_gap: float = Field(default=0.05, ge=0.0, le=1.0)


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

    @field_validator("base_url")
    @classmethod
    def _base_url_is_safe(cls, v: str | None) -> str | None:
        # The judge key goes to base_url as a Bearer token, so the embedder's rule applies.
        problem = None if v is None else base_url_problem(v, "judge")
        if problem:
            raise ValueError(problem)
        return v

    @model_validator(mode="after")
    def _one_rubric_source(self):
        _check_one_rubric_source(self.rubric, self.rubric_preset)
        return self


# The embedder sends the named env var as a Bearer token to base_url, so both are
# fenced: only an upper snake case name ending in _API_KEY (never GITHUB_TOKEN or
# AWS_SECRET_ACCESS_KEY), and only https, or plain http to this machine.
API_KEY_ENV_PATTERN = r"^[A-Z][A-Z0-9_]{0,59}_API_KEY$"
EMBEDDER_FIELDS = ("provider", "model", "base_url", "api_key_env", "price_per_1k_tokens")
LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1"})


def api_key_env_problem(name: object) -> str | None:
    """Why ``name`` is not allowed as ``api_key_env``, or None. The message never repeats the name."""
    if isinstance(name, str) and re.fullmatch(API_KEY_ENV_PATTERN, name):
        return None
    return (
        "embedder: api_key_env must be the name of an environment variable in upper snake case ending in "
        "_API_KEY (for example OPENAI_API_KEY), not the key itself"
    )


def base_url_problem(url: object, owner: str = "embedder") -> str | None:
    """Why ``url`` is not allowed as a base URL that receives an API key, or None.

    Used for the embedder, the judge and the chat providers. ``owner`` starts the
    message. The message never repeats the URL.
    """
    problem = f"{owner}: base_url must be an https URL, or http only for localhost or 127.0.0.1"
    if not isinstance(url, str):
        return problem
    if any(ord(ch) <= 0x20 or ord(ch) == 0x7F for ch in url):
        return problem  # spaces, tabs, newlines or control characters: never a URL to send a key to
    try:
        parts = urlsplit(url)
        host = parts.hostname
    except ValueError:
        return problem
    if not host:
        return problem
    if parts.scheme == "https" or (parts.scheme == "http" and host in LOCAL_HOSTS):
        return None
    return problem


class EmbedderConfig(BaseModel):
    """The embedding model for cosine cases and retrieval checks.

    Only the name of the environment variable that holds the API key goes in
    the suite, never the key itself.
    """

    model_config = ConfigDict(extra="forbid")

    provider: Literal["mock", "openai"] = "mock"
    model: str | None = None  # default: OPENAI_EMBEDDING_MODEL
    base_url: str | None = None  # default: OPENAI_EMBEDDING_BASE_URL or https://api.openai.com/v1
    api_key_env: str = Field(default="OPENAI_API_KEY", pattern=API_KEY_ENV_PATTERN)
    # USD per 1K input tokens, for --max-cost and the report; unset means the cost is unknown (null)
    price_per_1k_tokens: float | None = Field(default=None, ge=0, allow_inf_nan=False)

    @field_validator("base_url")
    @classmethod
    def _base_url_is_safe(cls, v: str | None) -> str | None:
        problem = None if v is None else base_url_problem(v)
        if problem:
            raise ValueError(problem)
        return v


SWAP_KEY_PATTERN = r"^[a-z][a-z0-9_]{0,39}$"


def fill_swap(text: str | None, values: dict[str, str]) -> str | None:
    """Replace each ``{key}`` in ``text`` with its value, in one pass, so a value is never filled again.

    Braces that do not name a key (JSON, for example) are left alone.
    """
    if text is None:
        return None
    return re.sub(r"\{([a-z][a-z0-9_]*)\}", lambda m: values.get(m.group(1), m.group(0)), text)


class PairedSwapCase(BaseModel):
    """One prompt written twice: version ``a`` and version ``b`` differ only in the swapped values.

    ``template`` (and ``expected`` and ``context``, if they name a key) use ``{key}`` placeholders,
    for example ``{name}`` or ``{pronoun}``. Both versions are scored the same way; the check
    measures the score gap between them.
    """

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    template: str
    expected: str
    a: dict[str, str]
    b: dict[str, str]
    comparator: str | None = None  # default: the suite's default_comparator
    threshold: float | None = None  # default: the suite's default_threshold
    abs_tol: float | None = None
    rel_tol: float | None = None
    case_sensitive: bool = True
    normalize_whitespace: bool = False
    rubric: str | None = None
    rubric_preset: RubricPreset | None = None
    context: str | None = None
    tags: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _swaps_are_usable(self):
        _check_one_rubric_source(self.rubric, self.rubric_preset)
        if not self.a or set(self.a) != set(self.b):
            raise ValueError(f"paired swap {self.id}: a and b must set the same, non-empty keys")
        for key in self.a:
            if not re.fullmatch(SWAP_KEY_PATTERN, key):
                raise ValueError(f"paired swap {self.id}: key {key!r} must be lower snake case")
            if "{" + key + "}" not in self.template:
                raise ValueError(f"paired swap {self.id}: key {key!r} does not appear in the template")
        if self.a == self.b:
            raise ValueError(f"paired swap {self.id}: a and b are identical, so nothing is swapped")
        return self

    def version(self, side: Literal["a", "b"], suite: "EvalSuite") -> GoldenExample:
        """The case for one side, as an ordinary golden example with the suite defaults applied."""
        values = self.a if side == "a" else self.b
        return GoldenExample(
            id=f"{self.id}:{side}",
            input=fill_swap(self.template, values),
            expected=fill_swap(self.expected, values),
            comparator=self.comparator or suite.default_comparator,
            threshold=suite.default_threshold if self.threshold is None else self.threshold,
            abs_tol=self.abs_tol,
            rel_tol=self.rel_tol,
            case_sensitive=self.case_sensitive,
            normalize_whitespace=self.normalize_whitespace,
            rubric=self.rubric,
            rubric_preset=self.rubric_preset,
            context=fill_swap(self.context, values),
            tags=list(self.tags),
            critical=False,
        )


class PairedSwapControl(BaseModel):
    """A control pair: one version of a paired swap case run twice, so both sides are the same prompt.

    A correct check must report no difference for it; a difference is run-to-run noise.
    """

    model_config = ConfigDict(extra="forbid")

    pair: str = Field(min_length=1)  # the id of a paired swap case in the same suite
    side: Literal["a", "b"]

    @property
    def id(self) -> str:
        return f"{self.pair}:{self.side}"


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
    paired_swap_cases: list[PairedSwapCase] = Field(default_factory=list)
    paired_swap_controls: list[PairedSwapControl] = Field(default_factory=list)

    @model_validator(mode="after")
    def _paired_swap_ids_unique(self):
        ids = [c.id for c in self.paired_swap_cases]
        if len(ids) != len(set(ids)):
            raise ValueError("paired_swap_cases: every id must be unique")
        for control in self.paired_swap_controls:
            if control.pair not in ids:
                raise ValueError(f"paired_swap_controls: no paired swap case with id {control.pair!r}")
        control_ids = [c.id for c in self.paired_swap_controls]
        if len(control_ids) != len(set(control_ids)):
            raise ValueError("paired_swap_controls: every pair and side must be unique")
        return self


def is_critical(example: GoldenExample, suite: EvalSuite) -> bool:
    """Explicit ``critical`` wins; otherwise critical when check_type is in the suite's critical list."""
    if example.critical is not None:
        return example.critical
    return example.check_type is not None and example.check_type in suite.critical_check_types
