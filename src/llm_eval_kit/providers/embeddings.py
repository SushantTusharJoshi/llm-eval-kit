"""OpenAI-compatible embeddings client over httpx.

Works with any server that speaks ``POST {base_url}/embeddings`` (OpenAI and
local servers such as vLLM). Used by the ``cosine`` comparator and the
retrieval checks when a suite has an ``embedder:`` block with
``provider: openai``. The API key comes only from an environment variable.
"""

import json
import os
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import httpx

from llm_eval_kit.cache import EmbeddingCache, make_cache_key
from llm_eval_kit.config import EmbedderConfig, api_key_env_problem, base_url_problem
from llm_eval_kit.providers.base import Completion, Embedder, ProviderError
from llm_eval_kit.providers.mock import MockEmbedder
from llm_eval_kit.providers.openai_compat import _RETRYABLE_STATUS, _retry_after_seconds
from llm_eval_kit.reliability import call_with_retries
from llm_eval_kit.security import redact

if TYPE_CHECKING:
    from llm_eval_kit.calls import ModelCaller

DEFAULT_BASE_URL = "https://api.openai.com/v1"


class OpenAICompatibleEmbedder(Embedder):
    """Embeddings with a timeout, bounded retries, secret masking and an optional cache.

    The key is read from the ``api_key_env`` variable, sent only in the
    Authorization header and masked out of every error message. Cached vectors
    are keyed on provider name, model, base URL and the text, so changing the
    model never serves an old vector.

    With a ``caller``, each request is checked against the run limits first and
    then recorded under the ``embedding`` role: one call, the ``usage.prompt_tokens``
    the server reported, and ``price_per_1k_tokens`` (USD) times those tokens as
    its cost, or a null cost when the price or the token count is unknown.
    """

    def __init__(
        self,
        model: str,
        *,
        base_url: str = DEFAULT_BASE_URL,
        api_key_env: str = "OPENAI_API_KEY",
        name: str = "openai",
        timeout_s: float = 60.0,
        retries: int = 2,
        backoff_s: float = 0.5,
        cache: EmbeddingCache | None = None,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        caller: "ModelCaller | None" = None,
        price_per_1k_tokens: float | None = None,
    ):
        # The key is sent as a Bearer token to base_url, so both are checked first.
        for problem in (api_key_env_problem(api_key_env), base_url_problem(base_url)):
            if problem:
                raise ValueError(problem)
        key = os.environ.get(api_key_env)
        if not key:
            raise ValueError(f"{name} embedder: no API key; set the {api_key_env} environment variable")
        self.name = name
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.cache = cache
        self.caller = caller
        self.price_per_1k_tokens = price_per_1k_tokens
        self._retries = retries
        self._backoff_s = backoff_s
        self._sleep = sleep
        self._key = key
        self._client = httpx.Client(
            base_url=self.base_url,
            timeout=httpx.Timeout(timeout_s),
            transport=transport,
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        )

    def __repr__(self) -> str:
        return f"OpenAICompatibleEmbedder(name={self.name!r}, model={self.model!r}, base_url={self.base_url!r})"

    def cache_key(self, text: str) -> str:
        return make_cache_key(
            provider=f"{self.name}-embeddings",
            model=self.model,
            settings={"base_url": self.base_url},
            prompt=text,
        )

    def request_key(self, texts: list[str]) -> str:
        """Key for one request's texts, in order: its prompt token count is cached under it."""
        return make_cache_key(
            provider=f"{self.name}-embeddings-request",
            model=self.model,
            settings={"base_url": self.base_url},
            prompt=json.dumps(texts, ensure_ascii=False),
        )

    def embed(self, texts: list[str]) -> list[list[float]]:
        """One vector per text, in order. Cache hits are reused; misses go out in one request."""
        vectors: list[list[float] | None] = [None] * len(texts)
        if self.cache is not None:
            for i, text in enumerate(texts):
                vectors[i] = self.cache.get(self.cache_key(text))
        missing = [i for i, v in enumerate(vectors) if v is None]
        if missing:
            # STEP: refuse the request if a run limit is already reached (raises BudgetExceeded)
            if self.caller is not None:
                self.caller.budget.check()
            start = time.perf_counter()
            fresh, tokens = call_with_retries(
                lambda: self._request([texts[i] for i in missing]),
                retries=self._retries, backoff_s=self._backoff_s, sleep=self._sleep,
            )
            self._record(tokens, latency_ms=(time.perf_counter() - start) * 1000)
            for i, vec in zip(missing, fresh, strict=True):
                vectors[i] = vec
                if self.cache is not None:
                    self.cache.put(self.cache_key(texts[i]), vec)
            if self.cache is not None and tokens is not None:
                self.cache.put_tokens(self.request_key([texts[i] for i in missing]), tokens)
        elif texts:
            # every vector came from the cache: no request, no charge; the tokens these texts took when they were
            # sent together go into the cached totals (unknown if they were never sent as one request)
            tokens = self.cache.get_tokens(self.request_key(texts)) if self.cache is not None else None
            self._record(tokens, cached=True)
        result = [v for v in vectors if v is not None]
        # DECISION: a cached vector from another dimension (or a broken server) is an error, never a truncated score
        if len({len(v) for v in result}) > 1:
            raise ProviderError(f"{self.name} embedder: embedding dimensions differ (cached and fresh vectors)")
        return result

    def _record(self, tokens: int | None, *, latency_ms: float | None = None, cached: bool = False) -> None:
        if self.caller is None:
            return
        cost = None
        # DECISION: no price in the config or no token count from the server means the cost is unknown (null).
        # A cached request's cost is reported as cached cost only; ModelCaller.record never charges a cached call.
        if tokens is not None and self.price_per_1k_tokens is not None:
            cost = tokens * self.price_per_1k_tokens / 1000
        completion = Completion(
            text="", model=self.model, provider=self.name,
            input_tokens=tokens, output_tokens=None if cached else 0, latency_ms=latency_ms, cached=cached,
        )
        self.caller.record("embedding", completion, cost)

    def _request(self, texts: list[str]) -> tuple[list[list[float]], int | None]:
        try:
            resp = self._client.post("/embeddings", json={"model": self.model, "input": texts})
        except httpx.TimeoutException as e:
            raise ProviderError(f"{self.name} embedder: request timed out ({type(e).__name__})", retryable=True) from None
        except httpx.TransportError as e:
            raise ProviderError(f"{self.name} embedder: network error ({type(e).__name__})", retryable=True) from None

        if resp.status_code >= 400:
            snippet = redact(resp.text, [self._key])[:300]  # mask first, so a cut never leaves part of a key
            raise ProviderError(
                f"{self.name} embedder: HTTP {resp.status_code}: {snippet}",
                retryable=resp.status_code in _RETRYABLE_STATUS,
                status=resp.status_code,
                retry_after=_retry_after_seconds(resp.headers),
            )
        try:
            data = resp.json()
        except ValueError:
            raise ProviderError(f"{self.name} embedder: response was not JSON") from None
        return self._parse(data, len(texts)), _prompt_tokens(data)

    def _parse(self, data: Any, expected: int) -> list[list[float]]:
        """Vectors ordered by ``index``; any other shape is an error, never a guess."""
        try:
            items = list(data["data"])
            indexes = [d["index"] for d in items]
            vectors = [d["embedding"] for d in items]
        except (KeyError, TypeError) as e:
            raise ProviderError(f"{self.name} embedder: response has no data[].embedding") from e
        if len(vectors) != expected:
            raise ProviderError(f"{self.name} embedder: expected {expected} vectors, got {len(vectors)}")
        if any(not isinstance(i, int) or isinstance(i, bool) for i in indexes) or sorted(indexes) != list(
            range(expected)
        ):
            raise ProviderError(f"{self.name} embedder: indexes must be 0..{expected - 1}, each exactly once")
        vectors = [vec for _, vec in sorted(zip(indexes, vectors, strict=True), key=lambda p: p[0])]
        for vec in vectors:
            if (
                not isinstance(vec, list)
                or not vec
                or not all(isinstance(x, int | float) and not isinstance(x, bool) for x in vec)
            ):
                raise ProviderError(f"{self.name} embedder: an embedding is not a non-empty list of numbers")
        if len({len(v) for v in vectors}) != 1:
            raise ProviderError(f"{self.name} embedder: embeddings have different lengths")
        return [[float(x) for x in vec] for vec in vectors]


def _prompt_tokens(data: Any) -> int | None:
    """``usage.prompt_tokens`` when the server sent a whole number, else None (unknown, never a guess)."""
    usage = data.get("usage") if isinstance(data, dict) else None
    tokens = usage.get("prompt_tokens") if isinstance(usage, dict) else None
    if isinstance(tokens, int) and not isinstance(tokens, bool) and tokens >= 0:
        return tokens
    return None


def build_embedder(
    config: EmbedderConfig,
    *,
    mock_dim: int = 64,
    timeout_s: float = 60.0,
    retries: int = 2,
    cache: EmbeddingCache | None = None,
    caller: "ModelCaller | None" = None,
) -> Embedder:
    """Build the embedder a suite's ``embedder:`` block asks for. Raises ValueError for missing settings."""
    if config.provider == "mock":
        return MockEmbedder(dim=mock_dim)
    model = config.model or os.environ.get("OPENAI_EMBEDDING_MODEL")
    if not model:
        raise ValueError("openai embedder: no model; set embedder.model in the suite or OPENAI_EMBEDDING_MODEL")
    base_url = config.base_url or os.environ.get("OPENAI_EMBEDDING_BASE_URL") or DEFAULT_BASE_URL
    return OpenAICompatibleEmbedder(
        model, base_url=base_url, api_key_env=config.api_key_env,
        timeout_s=timeout_s, retries=retries, cache=cache,
        caller=caller, price_per_1k_tokens=config.price_per_1k_tokens,
    )
