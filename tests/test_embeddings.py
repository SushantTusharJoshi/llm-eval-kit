"""OpenAI-compatible embedder: httpx mock transport and a local stub HTTP server. No live calls."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest
import yaml

from llm_eval_kit import cli
from llm_eval_kit.cache import EmbeddingCache
from llm_eval_kit.calls import ModelCaller
from llm_eval_kit.config import EmbedderConfig, EvalSuite, GoldenExample, RetrievalExample
from llm_eval_kit.loader import load_suite
from llm_eval_kit.providers.base import Embedder, ProviderError
from llm_eval_kit.providers.embeddings import OpenAICompatibleEmbedder, build_embedder
from llm_eval_kit.providers.mock import MockEmbedder, MockProvider
from llm_eval_kit.reliability import Budget, BudgetExceeded, RunLimits
from llm_eval_kit.runner import run_suite
from tests.conftest import StubProvider

FAKE_KEY = "emb_PLANTED_FAKE_KEY_0123456789abcdef"
KEY_ENV = "EMBEDDER_TEST_API_KEY"


def _leaks(text: str, secret: str, n: int = 6) -> bool:
    """True when any n-character piece of the secret appears in the text."""
    return any(secret[i : i + n] in text for i in range(len(secret) - n + 1))


def _vec(text: str) -> list[float]:
    """Deterministic 3-d vector: equal texts give equal vectors."""
    return [float(len(text)), float(sum(map(ord, text)) % 97), 1.0]


def _ok(texts, *, reverse=False):
    data = [{"object": "embedding", "index": i, "embedding": _vec(t)} for i, t in enumerate(texts)]
    if reverse:
        data.reverse()
    return {"object": "list", "data": data, "model": "m", "usage": {"prompt_tokens": 3, "total_tokens": 3}}


@pytest.fixture
def key(monkeypatch):
    monkeypatch.setenv(KEY_ENV, FAKE_KEY)
    return FAKE_KEY


def _embedder(handler, sleeps=None, **kw):
    kw.setdefault("retries", 2)
    return OpenAICompatibleEmbedder(
        kw.pop("model", "embed-small"),
        base_url="https://embeddings.example/v1",
        api_key_env=KEY_ENV,
        transport=httpx.MockTransport(handler),
        sleep=(sleeps.append if sleeps is not None else lambda s: None),
        **kw,
    )


class TestRequestAndParse:
    def test_request_shape_and_index_order(self, key):
        seen = {}

        def handler(request):
            seen["url"] = str(request.url)
            seen["auth"] = request.headers["authorization"]
            seen["body"] = json.loads(request.content)
            return httpx.Response(200, json=_ok(seen["body"]["input"], reverse=True))

        vecs = _embedder(handler).embed(["a", "bbb"])
        assert seen["url"] == "https://embeddings.example/v1/embeddings"
        assert seen["auth"] == f"Bearer {FAKE_KEY}"
        assert seen["body"] == {"model": "embed-small", "input": ["a", "bbb"]}
        assert vecs == [_vec("a"), _vec("bbb")]

    @pytest.mark.parametrize(
        "body",
        [
            {"nope": []},
            {"data": [{"index": 0}]},
            {"data": [{"index": 0, "embedding": [0.1]}]},  # 1 vector for 2 texts
            {"data": [{"index": 0, "embedding": ["x"]}, {"index": 1, "embedding": [0.1]}]},
            {"data": [{"index": 0, "embedding": [True]}, {"index": 1, "embedding": [0.1]}]},
            {"data": [{"index": 0, "embedding": []}, {"index": 1, "embedding": []}]},
            {"data": [{"index": 0, "embedding": [0.1, 0.2]}, {"index": 1, "embedding": [0.1]}]},
            {"data": [{"index": 0, "embedding": [0.1]}, {"index": 0, "embedding": [0.2]}]},  # duplicate index
            {"data": [{"index": 1, "embedding": [0.1]}, {"index": 2, "embedding": [0.2]}]},  # index 0 missing
            {"data": [{"index": False, "embedding": [0.1]}, {"index": True, "embedding": [0.2]}]},  # bool index
            {"data": [{"index": "0", "embedding": [0.1]}, {"index": "1", "embedding": [0.2]}]},  # string index
        ],
    )
    def test_malformed_response_is_error(self, key, body):
        with pytest.raises(ProviderError):
            _embedder(lambda r: httpx.Response(200, json=body)).embed(["a", "b"])

    def test_non_json_is_error(self, key):
        with pytest.raises(ProviderError, match="not JSON"):
            _embedder(lambda r: httpx.Response(200, text="<html>")).embed(["a"])

    def test_no_key_names_the_variable(self, monkeypatch):
        monkeypatch.delenv(KEY_ENV, raising=False)
        with pytest.raises(ValueError, match=KEY_ENV):
            _embedder(lambda r: httpx.Response(200, json=_ok(["a"])))


class TestReliability:
    def test_429_then_ok_retries_with_backoff(self, key):
        calls, sleeps = [], []

        def handler(request):
            calls.append(1)
            if len(calls) == 1:
                return httpx.Response(429, text="slow down")
            return httpx.Response(200, json=_ok(["a"]))

        assert _embedder(handler, sleeps).embed(["a"]) == [_vec("a")]
        assert len(calls) == 2 and sleeps == [0.5]

    def test_retry_after_is_honoured(self, key):
        calls, sleeps = [], []

        def handler(request):
            calls.append(1)
            if len(calls) == 1:
                return httpx.Response(503, headers={"retry-after": "7"})
            return httpx.Response(200, json=_ok(["a"]))

        _embedder(handler, sleeps).embed(["a"])
        assert sleeps == [7.0]

    def test_400_is_not_retried(self, key):
        calls = []

        def handler(request):
            calls.append(1)
            return httpx.Response(400, text="bad model")

        with pytest.raises(ProviderError, match="HTTP 400") as err:
            _embedder(handler).embed(["a"])
        assert err.value.retryable is False and len(calls) == 1

    def test_timeout_retried_then_raised(self, key):
        calls = []

        def handler(request):
            calls.append(1)
            raise httpx.ReadTimeout("slow", request=request)

        with pytest.raises(ProviderError, match="timed out"):
            _embedder(handler, retries=2).embed(["a"])
        assert len(calls) == 3

    def test_network_error_is_retryable(self, key):
        def handler(request):
            raise httpx.ConnectError("refused", request=request)

        with pytest.raises(ProviderError, match="network error") as err:
            _embedder(handler, retries=0).embed(["a"])
        assert err.value.retryable


class TestSecrets:
    def test_key_masked_in_error_and_repr(self, key, monkeypatch):
        # Turn off env-based masking so only the embedder's own explicit masking can hide the key.
        monkeypatch.setattr("llm_eval_kit.security.secret_values", lambda environ=None: [])
        emb = _embedder(lambda r: httpx.Response(401, text=f"invalid key {FAKE_KEY}"), retries=0)
        with pytest.raises(ProviderError) as err:
            emb.embed(["a"])
        assert FAKE_KEY not in str(err.value) and "***" in str(err.value)
        assert FAKE_KEY not in repr(emb)

    def test_key_cut_by_the_300_char_limit_is_still_masked(self, key):
        body = "x" * 295 + FAKE_KEY  # old code truncated first, leaving the key's first 5 characters
        emb = _embedder(lambda r: httpx.Response(401, text=body), retries=0)
        with pytest.raises(ProviderError) as err:
            emb.embed(["a"])
        assert not _leaks(str(err.value), FAKE_KEY, n=4)

    def test_key_not_in_cache_files(self, key, tmp_path):
        emb = _embedder(lambda r: httpx.Response(200, json=_ok(["a"])), cache=EmbeddingCache(tmp_path))
        emb.embed(["a"])
        files = list(tmp_path.rglob("*.json"))
        assert files and all(FAKE_KEY not in f.read_text() for f in files)

    def test_suite_with_api_key_rejected_without_echo(self, tmp_path):
        path = tmp_path / "s.yaml"
        path.write_text(yaml.dump({"embedder": {"provider": "openai", "api_key": FAKE_KEY}}))
        with pytest.raises(ValueError, match="api_key is not allowed") as err:
            load_suite(path)
        assert FAKE_KEY not in str(err.value)

    @pytest.mark.parametrize("value", ["sk-" + FAKE_KEY, "gsk_ABC123def456GHI789jkl012", "ABCDEF123456XYZ789"])
    def test_key_pasted_into_api_key_env_rejected_without_echo(self, tmp_path, value):
        path = tmp_path / "s.yaml"
        path.write_text(yaml.dump({"embedder": {"provider": "openai", "api_key_env": value}}))
        with pytest.raises(ValueError, match="api_key_env must") as err:
            load_suite(path)
        assert not _leaks(str(err.value), value)

    def test_key_shaped_api_key_env_refused_by_client_without_echo(self, monkeypatch):
        value = "gsk_ABC123def456GHI789jkl012"
        with pytest.raises(ValueError, match="api_key_env must") as err:
            OpenAICompatibleEmbedder("m", api_key_env=value)
        assert not _leaks(str(err.value), value)

    @pytest.mark.parametrize("field", ["key", "token", "sk-proj-" + FAKE_KEY])
    def test_unknown_embedder_field_rejected_without_echo(self, tmp_path, capsys, field):
        secret = "sk-proj-" + FAKE_KEY
        path = tmp_path / "s.yaml"
        path.write_text(yaml.dump({"embedder": {"provider": "openai", field: secret}}))
        with pytest.raises(ValueError, match="unknown field") as err:
            load_suite(path)
        assert not _leaks(str(err.value), secret)
        assert cli.main(["--mock", str(path)]) == 1
        captured = capsys.readouterr()
        assert not _leaks(captured.out + captured.err, secret)

    @pytest.mark.parametrize("field,value", [("provider", "sk-proj-" + FAKE_KEY), ("model", ["sk-proj-" + FAKE_KEY])])
    def test_bad_known_field_rejected_without_echo(self, tmp_path, field, value):
        path = tmp_path / "s.yaml"
        path.write_text(yaml.dump({"embedder": {"provider": "openai", field: value}}))
        with pytest.raises(ValueError) as err:
            load_suite(path)
        assert not _leaks(str(err.value), "sk-proj-" + FAKE_KEY)


class TestWhereTheKeyMayGo:
    @pytest.mark.parametrize("name", ["GITHUB_TOKEN", "AWS_SECRET_ACCESS_KEY", "GROQ_KEY", "openai_api_key", "_API_KEY"])
    def test_only_api_key_env_names_allowed(self, tmp_path, name):
        path = tmp_path / "s.yaml"
        path.write_text(yaml.dump({"embedder": {"provider": "openai", "api_key_env": name}}))
        with pytest.raises(ValueError, match="api_key_env must"):
            load_suite(path)
        with pytest.raises(ValueError):
            EmbedderConfig(provider="openai", api_key_env=name)
        with pytest.raises(ValueError, match="api_key_env must"):
            OpenAICompatibleEmbedder("m", api_key_env=name)

    @pytest.mark.parametrize("name", ["OPENAI_API_KEY", "GROQ_API_KEY", "MY_EMBEDDINGS_API_KEY"])
    def test_api_key_names_accepted(self, name):
        assert EmbedderConfig(provider="openai", api_key_env=name).api_key_env == name

    @pytest.mark.parametrize(
        "url", ["http://evil.example/v1", "http://10.0.0.5:8000/v1", "ftp://host/v1", "file:///etc/passwd", "https:///v1",
                "http://localhost.evil.example/v1"]
    )
    def test_non_https_remote_base_url_refused(self, tmp_path, key, monkeypatch, url):
        path = tmp_path / "s.yaml"
        path.write_text(yaml.dump({"embedder": {"provider": "openai", "base_url": url, "api_key_env": KEY_ENV}}))
        with pytest.raises(ValueError, match="base_url must"):
            load_suite(path)
        with pytest.raises(ValueError):
            EmbedderConfig(provider="openai", base_url=url)
        with pytest.raises(ValueError, match="base_url must"):
            OpenAICompatibleEmbedder("m", base_url=url, api_key_env=KEY_ENV)
        monkeypatch.setenv("OPENAI_EMBEDDING_BASE_URL", url)  # the env fallback is checked too
        with pytest.raises(ValueError, match="base_url must"):
            build_embedder(EmbedderConfig(provider="openai", model="m", api_key_env=KEY_ENV))

    @pytest.mark.parametrize(
        "url", ["https://api.openai.com/v1", "http://localhost:8080/v1", "http://127.0.0.1:9000/v1", "https://10.0.0.5/v1"]
    )
    def test_https_or_local_base_url_accepted(self, key, url):
        assert OpenAICompatibleEmbedder("m", base_url=url, api_key_env=KEY_ENV).base_url == url.rstrip("/")
        assert EmbedderConfig(provider="openai", base_url=url).base_url == url


class TestCache:
    def test_hit_skips_http_and_model_is_in_key(self, key, tmp_path):
        calls = []

        def handler(request):
            body = json.loads(request.content)
            calls.append(body)
            return httpx.Response(200, json=_ok(body["input"]))

        cache = EmbeddingCache(tmp_path)
        assert _embedder(handler, cache=cache).embed(["a", "b"]) == [_vec("a"), _vec("b")]
        assert _embedder(handler, cache=cache).embed(["a", "b"]) == [_vec("a"), _vec("b")]
        assert len(calls) == 1
        _embedder(handler, cache=cache, model="embed-large").embed(["a"])
        assert len(calls) == 2 and calls[1]["model"] == "embed-large"

    def test_only_misses_are_requested_in_order(self, key, tmp_path):
        calls = []

        def handler(request):
            body = json.loads(request.content)
            calls.append(body["input"])
            return httpx.Response(200, json=_ok(body["input"]))

        cache = EmbeddingCache(tmp_path)
        _embedder(handler, cache=cache).embed(["b"])
        assert _embedder(handler, cache=cache).embed(["a", "b", "c"]) == [_vec("a"), _vec("b"), _vec("c")]
        assert calls == [["b"], ["a", "c"]]

    def test_cached_and_fresh_dimension_mismatch_is_error(self, key, tmp_path):
        cache = EmbeddingCache(tmp_path)
        emb = _embedder(lambda r: httpx.Response(200, json=_ok(json.loads(r.content)["input"])), cache=cache)
        cache.put(emb.cache_key("a"), [1.0, 0.0])  # 2-d vector cached earlier; the server returns 3-d
        with pytest.raises(ProviderError, match="dimension"):
            emb.embed(["a", "b"])

    def test_key_changes_with_model_and_base_url(self, key):
        def h(r):
            return httpx.Response(200, json=_ok(["a"]))

        base = _embedder(h).cache_key("a")
        assert base == _embedder(h).cache_key("a")
        assert base != _embedder(h, model="embed-large").cache_key("a")
        assert base != _embedder(h).cache_key("b")
        other_url = OpenAICompatibleEmbedder("embed-small", base_url="http://localhost:9/v1", api_key_env=KEY_ENV)
        assert base != other_url.cache_key("a")

    @pytest.mark.parametrize("content", ["not json", '{"vector": "x"}', '{"vector": []}', '{"vector": [true]}', "[]"])
    def test_corrupt_entry_is_a_miss(self, tmp_path, content):
        cache = EmbeddingCache(tmp_path)
        cache.put("ab" + "0" * 62, [0.1])
        path = next(tmp_path.rglob("*.json"))
        path.write_text(content)
        assert cache.get("ab" + "0" * 62) is None

    @pytest.mark.parametrize("content", ["not json", "{}", '{"prompt_tokens": "3"}', '{"prompt_tokens": true}',
                                         '{"prompt_tokens": -1}'])
    def test_corrupt_token_entry_is_unknown(self, tmp_path, content):
        cache = EmbeddingCache(tmp_path)
        cache.put_tokens("cd" + "0" * 62, 3)
        assert cache.get_tokens("cd" + "0" * 62) == 3
        path = next(tmp_path.rglob("*.json"))
        path.write_text(content)
        assert cache.get_tokens("cd" + "0" * 62) is None


class TestBuildEmbedder:
    def test_default_config_is_mock(self):
        assert EmbedderConfig().provider == "mock"
        assert isinstance(build_embedder(EmbedderConfig(), mock_dim=8), MockEmbedder)

    def test_openai_needs_model(self, key, monkeypatch):
        monkeypatch.delenv("OPENAI_EMBEDDING_MODEL", raising=False)
        with pytest.raises(ValueError, match="no model"):
            build_embedder(EmbedderConfig(provider="openai", api_key_env=KEY_ENV))

    def test_env_fallbacks(self, key, monkeypatch):
        monkeypatch.setenv("OPENAI_EMBEDDING_MODEL", "env-model")
        monkeypatch.setenv("OPENAI_EMBEDDING_BASE_URL", "http://localhost:1/v1/")
        emb = build_embedder(EmbedderConfig(provider="openai", api_key_env=KEY_ENV))
        assert (emb.model, emb.base_url) == ("env-model", "http://localhost:1/v1")

    def test_config_wins_over_env(self, key, monkeypatch):
        monkeypatch.setenv("OPENAI_EMBEDDING_MODEL", "env-model")
        cfg = EmbedderConfig(provider="openai", model="cfg-model", base_url="http://localhost:2/v1", api_key_env=KEY_ENV)
        emb = build_embedder(cfg)
        assert (emb.model, emb.base_url) == ("cfg-model", "http://localhost:2/v1")

    def test_unknown_field_rejected(self):
        with pytest.raises(ValueError):
            EmbedderConfig(provider="openai", dims=3)


class FailingEmbedder(Embedder):
    def embed(self, texts):
        raise ProviderError("openai embedder: HTTP 500: boom", retryable=True, status=500)


class TwoDimsEmbedder(Embedder):
    """Returns vectors of different lengths, the way a broken custom embedder might."""

    def embed(self, texts):
        return [[1.0, 0.0] if i == 0 else [1.0, 0.0, 0.0] for i in range(len(texts))]


class TestRunnerErrors:
    def test_dimension_mismatch_fails_cosine_and_retrieval(self):
        suite = EvalSuite(
            examples=[GoldenExample(input="q", expected="x", comparator="cosine", threshold=0.0)],
            retrieval_examples=[RetrievalExample(query="q", context_chunks=["c"], threshold=0.0)],
        )
        report = run_suite(suite, MockProvider(), TwoDimsEmbedder())
        r = report.results[0]
        assert not r.passed and r.error == "comparator_error" and "dimension" in r.detail
        assert not report.gate_passed
        ret = report.retrieval_results[0]
        assert not ret.passed and "dimension" in ret.detail

    def test_embedder_error_fails_cosine_and_retrieval(self):
        suite = EvalSuite(
            examples=[GoldenExample(input="q", expected="Mock response to: q", comparator="cosine", threshold=0.0)],
            retrieval_examples=[RetrievalExample(query="q", context_chunks=["c"], threshold=0.0)],
        )
        report = run_suite(suite, MockProvider(), FailingEmbedder())
        r = report.results[0]
        assert not r.passed and r.error == "embedder_error" and "HTTP 500" in r.detail
        assert not report.gate_passed
        ret = report.retrieval_results[0]
        assert not ret.passed and "Embedder error" in ret.detail


# --- end to end through the CLI against a stub HTTP server on localhost ---


class _StubHandler(BaseHTTPRequestHandler):
    def do_POST(self):  # noqa: N802 (http.server API)
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.seen.append({"path": self.path, "auth": self.headers.get("Authorization"), "body": body})
        out = json.dumps(_ok(body["input"])).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *args):
        pass


@pytest.fixture
def stub_server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _StubHandler)
    server.seen = []
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


def _cli_suite(tmp_path, port, **extra):
    data = {
        "name": "embed-e2e",
        "embedder": {"provider": "openai", "model": "embed-small", "base_url": f"http://127.0.0.1:{port}/v1",
                     "api_key_env": KEY_ENV},
        "examples": [{"input": "hello", "expected": "stub: hello", "comparator": "cosine", "threshold": 0.99}],
        "retrieval_examples": [{"query": "hello", "context_chunks": ["hello"], "threshold": 0.99}],
        **extra,
    }
    path = tmp_path / "suite.yaml"
    path.write_text(yaml.dump(data))
    return str(path)


class TestCLI:
    def test_live_provider_uses_configured_embedder_and_cache(self, key, tmp_path, monkeypatch, stub_server):
        monkeypatch.setattr(cli, "build_provider", lambda *a, **k: StubProvider())
        suite = _cli_suite(tmp_path, stub_server.server_port)
        out = tmp_path / "r.json"
        args = ["--provider", "groq", suite, "--report", str(out), "--cache-dir", str(tmp_path / "c")]
        assert cli.main(args) == 0
        report = json.loads(out.read_text())
        assert report["results"][0]["passed"] and report["results"][0]["score"] == pytest.approx(1.0)
        assert report["retrieval_results"][0]["passed"]
        assert stub_server.seen[0]["path"] == "/v1/embeddings"
        assert stub_server.seen[0]["auth"] == f"Bearer {FAKE_KEY}"
        assert stub_server.seen[0]["body"]["model"] == "embed-small"
        assert FAKE_KEY not in out.read_text()
        n = len(stub_server.seen)
        assert cli.main(args) == 0  # same texts, same model: served from the embedding cache
        assert len(stub_server.seen) == n
        assert cli.main([*args, "--no-cache"]) == 0
        assert len(stub_server.seen) > n

    def test_warm_run_reports_the_cold_run_tokens_as_cached(self, key, tmp_path, monkeypatch, stub_server):
        """Same suite twice with one cache dir: the cached token totals equal the cold run's live totals,
        embedding tokens included (they were left out before)."""
        monkeypatch.setattr(cli, "build_provider", lambda *a, **k: StubProvider())
        suite = _cli_suite(tmp_path, stub_server.server_port)
        cold, warm = tmp_path / "cold.json", tmp_path / "warm.json"
        base = ["--provider", "groq", suite, "--cache-dir", str(tmp_path / "c")]
        assert cli.main([*base, "--report", str(cold)]) == 0
        n = len(stub_server.seen)
        assert cli.main([*base, "--report", str(warm)]) == 0
        assert len(stub_server.seen) == n  # nothing went out on the warm run
        c, w = json.loads(cold.read_text())["usage"], json.loads(warm.read_text())["usage"]
        assert c["live_input_tokens"] > 0 and c["cached_calls"] == 0
        assert w["live_calls"] == 0
        assert w["cached_calls"] == c["live_calls"]
        assert w["cached_input_tokens"] == c["live_input_tokens"]
        assert w["cached_output_tokens"] == c["live_output_tokens"]

    def test_warm_run_reports_the_cold_run_embedding_cost_as_cached(self, key, tmp_path, monkeypatch, stub_server):
        """With a priced embedder (the stub chat provider has no price), the warm run's cached cost equals the
        cold run's live cost; it was null before because cached embedding requests carried no cost."""
        monkeypatch.setattr(cli, "build_provider", lambda *a, **k: StubProvider())
        suite = _cli_suite(tmp_path, stub_server.server_port)
        data = yaml.safe_load(Path(suite).read_text())
        data["embedder"]["price_per_1k_tokens"] = 0.5
        Path(suite).write_text(yaml.dump(data))
        cold, warm = tmp_path / "cold.json", tmp_path / "warm.json"
        base = ["--provider", "groq", suite, "--cache-dir", str(tmp_path / "c")]
        assert cli.main([*base, "--report", str(cold)]) == 0
        assert cli.main([*base, "--report", str(warm)]) == 0
        c, w = json.loads(cold.read_text())["usage"], json.loads(warm.read_text())["usage"]
        assert c["live_cost_usd"] > 0
        assert w["live_calls"] == 0 and w["live_cost_usd"] is None
        assert w["cached_cost_usd"] == pytest.approx(c["live_cost_usd"])

    def test_mock_provider_keeps_mock_embedder_offline(self, key, tmp_path, stub_server, capsys):
        suite = _cli_suite(tmp_path, stub_server.server_port)
        cli.main(["--mock", suite])
        assert stub_server.seen == []
        assert "embedder: block is ignored" in capsys.readouterr().err

    def test_missing_key_exits_1(self, tmp_path, monkeypatch, stub_server, capsys):
        monkeypatch.delenv(KEY_ENV, raising=False)
        monkeypatch.setattr(cli, "build_provider", lambda *a, **k: StubProvider())
        assert cli.main(["--provider", "groq", _cli_suite(tmp_path, stub_server.server_port)]) == 1
        assert KEY_ENV in capsys.readouterr().err

    def test_embedder_not_built_when_no_case_needs_it(self, tmp_path, monkeypatch, stub_server):
        monkeypatch.delenv(KEY_ENV, raising=False)  # no key, yet no error: nothing needs embeddings
        monkeypatch.setattr(cli, "build_provider", lambda *a, **k: StubProvider())
        suite = _cli_suite(tmp_path, stub_server.server_port, retrieval_examples=[],
                           examples=[{"input": "hello", "expected": "stub: hello"}])
        assert cli.main(["--provider", "groq", suite, "--no-cache"]) == 0
        assert stub_server.seen == []

    def test_suite_default_comparator_cosine_counts(self, key, tmp_path, monkeypatch, stub_server):
        monkeypatch.setattr(cli, "build_provider", lambda *a, **k: StubProvider())
        suite = _cli_suite(tmp_path, stub_server.server_port, retrieval_examples=[], default_comparator="cosine",
                           default_threshold=0.99, examples=[{"input": "hello", "expected": "stub: hello"}])
        assert cli.main(["--provider", "groq", suite, "--no-cache"]) == 0
        assert len(stub_server.seen) == 1

    def test_no_embedder_block_keeps_old_behaviour(self, tmp_path, monkeypatch):
        monkeypatch.setattr(cli, "build_provider", lambda *a, **k: StubProvider())
        path = tmp_path / "s.yaml"
        path.write_text(yaml.dump({"examples": [{"input": "hello", "expected": "stub: hello", "comparator": "cosine"}]}))
        out = tmp_path / "r.json"
        assert cli.main(["--provider", "groq", str(path), "--report", str(out), "--no-cache"]) == 1
        assert json.loads(out.read_text())["results"][0]["error"] == "comparator_error"


# --- embedding calls count toward the run limits and the report (mock transport and stub server only) ---


def _counting_handler(calls, usage=True):
    def handler(request):
        body = json.loads(request.content)
        calls.append(body["input"])
        data = _ok(body["input"])
        if not usage:
            del data["usage"]
        return httpx.Response(200, json=data)

    return handler


class TestRunLimits:
    def test_embedding_call_counts_toward_max_calls(self, key):
        calls = []
        caller = ModelCaller(budget=Budget(RunLimits(max_calls=1)))
        emb = _embedder(_counting_handler(calls), caller=caller)
        emb.embed(["a", "b"])
        with pytest.raises(BudgetExceeded, match="max calls"):
            emb.embed(["c"])
        assert calls == [["a", "b"]]  # the refused request never went out
        assert caller.budget.calls == 1

    def test_model_and_embedding_calls_share_max_calls(self, key):
        calls = []
        caller = ModelCaller(budget=Budget(RunLimits(max_calls=2)))
        caller.call(StubProvider(), "q")
        emb = _embedder(_counting_handler(calls), caller=caller)
        emb.embed(["a"])
        with pytest.raises(BudgetExceeded):
            emb.embed(["b"])
        with pytest.raises(BudgetExceeded):
            caller.call(StubProvider(), "q2")
        assert len(calls) == 1

    def test_embedding_tokens_count_toward_max_run_tokens(self, key):
        calls = []
        caller = ModelCaller(budget=Budget(RunLimits(max_tokens=3)))  # the stub reports prompt_tokens 3
        emb = _embedder(_counting_handler(calls), caller=caller)
        emb.embed(["a"])
        assert caller.budget.tokens == 3
        with pytest.raises(BudgetExceeded, match="max run tokens"):
            emb.embed(["b"])
        assert len(calls) == 1

    def test_configured_price_counts_toward_max_cost(self, key):
        calls = []
        caller = ModelCaller(budget=Budget(RunLimits(max_cost_usd=0.002)))
        emb = _embedder(_counting_handler(calls), caller=caller, price_per_1k_tokens=1.0)
        emb.embed(["a"])  # 3 tokens at $1 per 1K = $0.003
        assert caller.budget.cost_usd == pytest.approx(0.003)
        with pytest.raises(BudgetExceeded, match="spend cap"):
            emb.embed(["b"])
        assert len(calls) == 1
        usage = caller.totals()
        assert usage.by_role["embedding"] == {"live_calls": 1, "cached_calls": 0, "cost_usd": pytest.approx(0.003)}
        assert usage.live_cost_usd == pytest.approx(0.003)
        assert usage.live_input_tokens == 3 and usage.live_output_tokens == 0

    def test_unknown_price_stays_null(self, key):
        caller = ModelCaller(budget=Budget(RunLimits(max_cost_usd=0.000001)))
        emb = _embedder(_counting_handler([]), caller=caller)
        emb.embed(["a"])
        emb.embed(["b"])  # no price, so the USD cap cannot see these calls; nothing is guessed
        usage = caller.totals()
        assert usage.by_role["embedding"]["cost_usd"] is None
        assert usage.live_cost_usd is None and usage.live_unpriced_calls == 2
        assert caller.budget.cost_usd == 0.0

    def test_missing_usage_means_unknown_tokens_and_cost(self, key):
        caller = ModelCaller()
        emb = _embedder(_counting_handler([], usage=False), caller=caller, price_per_1k_tokens=1.0)
        emb.embed(["a"])
        rec = caller.ledger[0]
        assert rec.role == "embedding" and rec.completion.input_tokens is None and rec.cost_usd is None
        assert caller.budget.calls == 1 and caller.budget.tokens == 0

    @pytest.mark.parametrize("usage", [{"prompt_tokens": "3"}, {"prompt_tokens": True}, {"prompt_tokens": -1}, "x"])
    def test_malformed_usage_is_unknown_not_a_guess(self, key, usage):
        def handler(request):
            data = _ok(json.loads(request.content)["input"])
            data["usage"] = usage
            return httpx.Response(200, json=data)

        caller = ModelCaller()
        _embedder(handler, caller=caller, price_per_1k_tokens=1.0).embed(["a"])
        assert caller.ledger[0].completion.input_tokens is None and caller.ledger[0].cost_usd is None

    def test_cache_hit_is_not_charged(self, key, tmp_path):
        calls = []
        cache = EmbeddingCache(tmp_path)
        _embedder(_counting_handler(calls), cache=cache).embed(["a"])
        caller = ModelCaller(budget=Budget(RunLimits(max_calls=0)))  # any live request would be refused
        emb = _embedder(_counting_handler(calls), cache=cache, caller=caller, price_per_1k_tokens=1.0)
        assert emb.embed(["a"]) == [_vec("a")]
        assert len(calls) == 1 and caller.budget.calls == 0
        assert caller.totals().by_role["embedding"] == {"live_calls": 0, "cached_calls": 1, "cost_usd": None}

    def test_cache_hit_counts_its_tokens_in_cached_totals(self, key, tmp_path):
        """A fully cached request reports the prompt tokens the same texts used when they first ran."""
        cache = EmbeddingCache(tmp_path)
        cold = ModelCaller()
        _embedder(_counting_handler([]), cache=cache, caller=cold).embed(["a", "b"])
        assert cold.totals().live_input_tokens == 3
        warm = ModelCaller()
        calls = []
        _embedder(_counting_handler(calls), cache=cache, caller=warm).embed(["a", "b"])
        usage = warm.totals()
        assert calls == []
        assert usage.cached_calls == 1 and usage.cached_input_tokens == 3
        assert usage.live_calls == 0 and usage.live_input_tokens == 0
        assert warm.budget.calls == 0 and warm.budget.tokens == 0  # still not charged
        assert usage.by_role["embedding"] == {"live_calls": 0, "cached_calls": 1, "cost_usd": None}

    def test_cache_hit_records_what_the_request_cost(self, key, tmp_path):
        """With a price, a fully cached request reports its tokens times the price as cached cost, never charged."""
        cache = EmbeddingCache(tmp_path)
        cold = ModelCaller()
        _embedder(_counting_handler([]), cache=cache, caller=cold, price_per_1k_tokens=1.0).embed(["a", "b"])
        warm = ModelCaller(budget=Budget(RunLimits(max_cost_usd=0.000001)))  # a charge would show in the budget
        _embedder(_counting_handler([]), cache=cache, caller=warm, price_per_1k_tokens=1.0).embed(["a", "b"])
        usage = warm.totals()
        assert usage.cached_cost_usd == pytest.approx(0.003) == cold.totals().live_cost_usd
        assert warm.ledger[0].cost_usd == pytest.approx(0.003)
        assert usage.live_cost_usd is None and warm.budget.cost_usd == 0.0 and warm.budget.calls == 0
        assert usage.by_role["embedding"]["cost_usd"] is None  # by_role cost stays the live cost

    @pytest.mark.parametrize("cold_usage, price", [(False, 1.0), (True, None)])
    def test_cached_cost_unknown_without_tokens_or_price(self, key, tmp_path, cold_usage, price):
        cache = EmbeddingCache(tmp_path)
        _embedder(_counting_handler([], usage=cold_usage), cache=cache, price_per_1k_tokens=1.0).embed(["a"])
        caller = ModelCaller()
        _embedder(_counting_handler([]), cache=cache, caller=caller, price_per_1k_tokens=price).embed(["a"])
        assert caller.ledger[0].cost_usd is None and caller.totals().cached_cost_usd is None

    def test_cached_tokens_unknown_when_the_texts_were_never_sent_together(self, key, tmp_path):
        """Tokens are known per request only; a different set of cached texts is unknown, never a guess."""
        cache = EmbeddingCache(tmp_path)
        first = _embedder(_counting_handler([]), cache=cache)
        first.embed(["a"])
        first.embed(["b"])
        caller = ModelCaller()
        _embedder(_counting_handler([]), cache=cache, caller=caller).embed(["a", "b"])
        assert caller.ledger[0].completion.cached and caller.ledger[0].completion.input_tokens is None

    def test_cached_tokens_unknown_when_the_server_sent_none(self, key, tmp_path):
        cache = EmbeddingCache(tmp_path)
        _embedder(_counting_handler([], usage=False), cache=cache).embed(["a"])
        caller = ModelCaller()
        _embedder(_counting_handler([]), cache=cache, caller=caller).embed(["a"])
        assert caller.ledger[0].completion.input_tokens is None

    def test_failed_request_is_not_charged(self, key):
        caller = ModelCaller()
        emb = _embedder(lambda r: httpx.Response(400, json={"error": "bad"}), caller=caller)
        with pytest.raises(ProviderError):
            emb.embed(["a"])
        assert caller.budget.calls == 0 and caller.ledger == []

    def test_build_embedder_passes_price_and_caller(self, key):
        caller = ModelCaller()
        cfg = EmbedderConfig(provider="openai", model="m", base_url="http://localhost:2/v1", api_key_env=KEY_ENV,
                             price_per_1k_tokens=0.02)
        emb = build_embedder(cfg, caller=caller)
        assert emb.price_per_1k_tokens == 0.02 and emb.caller is caller


class TestRunnerStopsOnEmbeddingLimit:
    def _suite(self):
        return EvalSuite(
            examples=[
                GoldenExample(id="a", input="q1", expected="stub: q1", comparator="cosine", threshold=0.0),
                GoldenExample(id="b", input="q2", expected="stub: q2", comparator="cosine", threshold=0.0),
            ],
            retrieval_examples=[RetrievalExample(query="q", context_chunks=["c"], threshold=0.0)],
        )

    def test_cosine_and_retrieval_stop_cleanly(self, key):
        calls = []
        # case a: model + embedding call; case b: model call allowed, its embedding call refused
        caller = ModelCaller(budget=Budget(RunLimits(max_calls=3)))
        emb = _embedder(_counting_handler(calls), caller=caller)
        report = run_suite(self._suite(), StubProvider(), emb, caller=caller)
        assert report.results[0].passed
        b = report.results[1]
        assert not b.passed and b.error == "not_run" and b.detail.startswith("Not scored: max calls")
        ret = report.retrieval_results[0]
        assert not ret.passed and ret.detail.startswith("Not run: max calls")
        assert report.stopped_reason and "max calls" in report.stopped_reason
        assert not report.gate_passed
        assert len(calls) == 1
        assert report.to_dict()["usage"]["by_role"]["embedding"]["live_calls"] == 1

    def test_retrieval_stop_alone_sets_stopped_reason(self, key):
        suite = EvalSuite(retrieval_examples=[RetrievalExample(query="q", context_chunks=["c"], threshold=0.0)])
        caller = ModelCaller(budget=Budget(RunLimits(max_calls=0)))
        report = run_suite(suite, StubProvider(), _embedder(_counting_handler([]), caller=caller), caller=caller)
        assert report.stopped_reason and not report.gate_passed
        assert report.retrieval_results[0].detail.startswith("Not run:")


class TestPriceConfig:
    def test_price_loads_from_suite(self, tmp_path):
        path = tmp_path / "s.yaml"
        path.write_text(yaml.dump({"embedder": {"provider": "openai", "model": "m", "price_per_1k_tokens": 0.00002}}))
        assert load_suite(path).embedder.price_per_1k_tokens == pytest.approx(0.00002)

    @pytest.mark.parametrize("value", ["sk-proj-" + FAKE_KEY, -0.01, True, [1], float("inf"), float("nan"), pytest.param(10**400, id="huge-int")])
    def test_bad_price_rejected_without_echo(self, tmp_path, value):
        path = tmp_path / "s.yaml"
        path.write_text(yaml.dump({"embedder": {"provider": "openai", "price_per_1k_tokens": value}}))
        with pytest.raises(ValueError, match="price_per_1k_tokens must be") as err:
            load_suite(path)
        assert not _leaks(str(err.value), "sk-proj-" + FAKE_KEY)

    def test_negative_price_rejected_by_model(self):
        with pytest.raises(ValueError):
            EmbedderConfig(provider="openai", price_per_1k_tokens=-1)


class TestCLIRunLimits:
    def _args(self, tmp_path, port, *extra, **suite_extra):
        out = tmp_path / "r.json"
        suite = _cli_suite(tmp_path, port, **suite_extra)
        return ["--provider", "groq", suite, "--no-cache", "--report", str(out), *extra], out

    def test_max_calls_counts_embedding_calls_and_exits_3(self, key, tmp_path, monkeypatch, stub_server):
        monkeypatch.setattr(cli, "build_provider", lambda *a, **k: StubProvider())
        args, out = self._args(tmp_path, stub_server.server_port, "--max-calls", "2")
        assert cli.main(args) == 3  # model call + cosine embedding call, then the retrieval check is refused
        report = json.loads(out.read_text())
        assert len(stub_server.seen) == 1
        assert report["retrieval_results"][0]["detail"].startswith("Not run: max calls")
        assert report["usage"]["by_role"]["embedding"]["live_calls"] == 1
        assert report["usage"]["live_calls"] == 2

    def test_price_from_suite_is_in_report_per_role(self, key, tmp_path, monkeypatch, stub_server, capsys):
        monkeypatch.setattr(cli, "build_provider", lambda *a, **k: StubProvider())
        embedder = {"provider": "openai", "model": "embed-small", "api_key_env": KEY_ENV,
                    "base_url": f"http://127.0.0.1:{stub_server.server_port}/v1", "price_per_1k_tokens": 0.5}
        args, out = self._args(tmp_path, stub_server.server_port, "--max-cost", "1", embedder=embedder)
        assert cli.main(args) == 0
        by_role = json.loads(out.read_text())["usage"]["by_role"]
        assert by_role["embedding"]["live_calls"] == 2
        assert by_role["embedding"]["cost_usd"] == pytest.approx(2 * 3 * 0.5 / 1000)
        assert by_role["model"]["cost_usd"] == pytest.approx(0.00045)
        assert "no embedding price" not in capsys.readouterr().err

    def test_max_cost_warns_when_embedding_price_unknown(self, key, tmp_path, monkeypatch, stub_server, capsys):
        monkeypatch.setattr(cli, "build_provider", lambda *a, **k: StubProvider())
        args, out = self._args(tmp_path, stub_server.server_port, "--max-cost", "1")
        assert cli.main(args) == 0
        assert "no embedding price" in capsys.readouterr().err
        assert json.loads(out.read_text())["usage"]["by_role"]["embedding"]["cost_usd"] is None

    def test_max_cost_warns_after_run_when_embedding_tokens_unknown(self, key, tmp_path, monkeypatch, capsys):
        monkeypatch.setattr(cli, "build_provider", lambda *a, **k: StubProvider())

        class NoUsageHandler(_StubHandler):
            def do_POST(self):  # noqa: N802 (http.server API)
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                data = _ok(body["input"])
                del data["usage"]
                out = json.dumps(data).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

        server = ThreadingHTTPServer(("127.0.0.1", 0), NoUsageHandler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            port = server.server_port
            embedder = {"provider": "openai", "model": "embed-small", "api_key_env": KEY_ENV,
                        "base_url": f"http://127.0.0.1:{port}/v1", "price_per_1k_tokens": 0.5}
            args, out = self._args(tmp_path, port, "--max-cost", "1", embedder=embedder)
            assert cli.main(args) == 0
            err = capsys.readouterr().err
            assert "2 embedding call(s) reported no token count" in err
            assert "no embedding price" not in err  # the price is set; only the token count is missing
            assert json.loads(out.read_text())["usage"]["by_role"]["embedding"]["cost_usd"] is None
            # without --max-cost there is no cap to warn about
            args, _ = self._args(tmp_path, port, embedder=embedder)
            assert cli.main(args) == 0
            assert "reported no token count" not in capsys.readouterr().err
        finally:
            server.shutdown()
            server.server_close()

    def test_max_calls_help_mentions_embedding_requests(self):
        action = next(a for a in cli.build_parser()._actions if "--max-calls" in a.option_strings)
        assert "embedding" in action.help
