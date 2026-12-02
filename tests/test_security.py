"""Security: secret redaction (planted fake key), safe YAML, regex limits."""

import json
import time

import httpx
import pytest
import yaml
from pydantic import ValidationError

from llm_eval_kit import cli
from llm_eval_kit.config import EvalSuite, GoldenExample, JudgeConfig, ValidatorConfig
from llm_eval_kit.loader import load_suite
from llm_eval_kit.providers.factory import build_provider
from llm_eval_kit.providers.openai_compat import OpenAICompatibleProvider, groq_provider
from llm_eval_kit.runner import run_suite
from llm_eval_kit.security import redact, redact_obj, secret_values
from llm_eval_kit.validators.structural import MAX_REGEX_INPUT_CHARS, REGEX_TIMEOUT_S, validate_regex
from tests.conftest import StubProvider

PLANTED = "gsk_PLANTED_FAKE_KEY_do_not_leak_42"


class TestRedact:
    def test_env_secret_is_masked(self, monkeypatch):
        monkeypatch.setenv("GROQ_API_KEY", PLANTED)
        assert PLANTED in secret_values()
        assert redact(f"key={PLANTED}!") == "key=***!"

    def test_non_secret_env_names_ignored(self):
        assert secret_values({"HOME": "/Users/someone/long/path"}) == []

    def test_short_values_ignored(self):
        assert secret_values({"API_KEY": "abc"}) == []

    def test_nested(self, monkeypatch):
        monkeypatch.setenv("MY_TOKEN", "tok_123456789")
        assert redact_obj({"a": ["x tok_123456789", 3]}) == {"a": ["x ***", 3]}


class TestPlantedKeyNeverWritten:
    def test_report_and_cli_output_have_no_key(self, monkeypatch, tmp_path, capsys):
        monkeypatch.setenv("GROQ_API_KEY", PLANTED)

        def handler(request):
            # Server echoes the key back in an error body and in a model answer.
            if b"leak-error" in request.content:
                return httpx.Response(401, text=f"bad key {request.headers['authorization']}")
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": f"the key is {PLANTED}"}}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1},
                },
            )

        provider = groq_provider(transport=httpx.MockTransport(handler), retries=0)
        monkeypatch.setattr(cli, "build_provider", lambda *a, **k: provider)

        suite = tmp_path / "s.yaml"
        suite.write_text(
            yaml.dump({"examples": [{"input": "leak-error", "expected": "x"}, {"input": "echo", "expected": "x"}]})
        )
        report_path = tmp_path / "report.json"
        code = cli.main([str(suite), "--provider", "groq", "--no-cache", "-v", "--report", str(report_path)])
        out = capsys.readouterr()

        assert code == 1
        text = report_path.read_text()
        assert PLANTED not in text
        assert PLANTED not in out.out and PLANTED not in out.err
        data = json.loads(text)
        assert data["results"][0]["error"] == "provider_error"
        assert "***" in data["results"][1]["actual"]

    def test_report_to_json_redacts(self, monkeypatch):
        monkeypatch.setenv("SERVICE_SECRET", PLANTED)
        p = StubProvider(responses={"q": f"leaked {PLANTED}"})
        report = run_suite(EvalSuite(examples=[GoldenExample(input="q", expected="x")]), p)
        assert PLANTED not in report.to_json()
        assert PLANTED not in report.summary()


BAD_BASE_URLS = [
    "http://evil.example/v1", "http://10.0.0.5:8000/v1", "http://127.1:18765/v1", "http://192.0.2.1/v1",
    "ftp://host/v1", "file:///etc/passwd", "https:///v1", "http://localhost.evil.example/v1",
]
GOOD_BASE_URLS = ["https://api.openai.com/v1", "http://localhost:8080/v1", "http://127.0.0.1:9000/v1"]


class TestBaseUrlFence:
    """The chat key goes as a Bearer token to base_url, so it gets the embedder's https-or-localhost rule."""

    @pytest.fixture(autouse=True)
    def _keys(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", PLANTED)
        monkeypatch.setenv("GROQ_API_KEY", PLANTED)
        monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
        monkeypatch.delenv("GROQ_BASE_URL", raising=False)

    @pytest.mark.parametrize("url", BAD_BASE_URLS)
    def test_judge_base_url_in_suite_refused_at_load(self, tmp_path, url):
        path = tmp_path / "s.yaml"
        path.write_text(yaml.dump({
            "judge": {"provider": "openai", "model": "jm", "base_url": url, "rubric": "score it"},
            "examples": [{"input": "q", "expected": "a", "comparator": "judge"}],
        }))
        with pytest.raises(ValueError, match="judge: base_url must") as err:
            load_suite(path)
        assert url not in str(err.value)  # fixed message, the suite value is not repeated
        with pytest.raises(ValueError):
            JudgeConfig(provider="openai", base_url=url)

    @pytest.mark.parametrize("url", BAD_BASE_URLS)
    def test_provider_base_url_refused_from_every_source(self, monkeypatch, url):
        with pytest.raises(ValueError, match="base_url must"):
            OpenAICompatibleProvider("m", base_url=url)
        with pytest.raises(ValueError, match="base_url must"):  # CLI --base-url and judge base_url
            build_provider("openai", model="m", base_url=url)
        monkeypatch.setenv("OPENAI_BASE_URL", url)
        with pytest.raises(ValueError, match="base_url must"):
            build_provider("openai", model="m")
        monkeypatch.setenv("GROQ_BASE_URL", url)
        with pytest.raises(ValueError, match="base_url must"):
            groq_provider()

    @pytest.mark.parametrize("url", GOOD_BASE_URLS)
    def test_https_or_local_base_url_accepted(self, url):
        assert JudgeConfig(provider="openai", base_url=url).base_url == url
        assert build_provider("openai", model="m", base_url=url).base_url == url.rstrip("/")

    def test_cli_judge_block_with_http_host_exits_1_before_any_call(self, tmp_path, monkeypatch, capsys):
        built = []
        monkeypatch.setattr(cli, "build_provider", lambda *a, **k: built.append(a) or StubProvider())
        path = tmp_path / "s.yaml"
        path.write_text(yaml.dump({
            "judge": {"provider": "openai", "model": "jm", "base_url": "http://127.1:18765/v1", "rubric": "r"},
            "examples": [{"input": "q", "expected": "a", "comparator": "judge"}],
        }))
        assert cli.main([str(path), "--provider", "groq", "--no-cache"]) == 1
        err = capsys.readouterr().err
        assert err.startswith("Error: judge: base_url must")
        assert built == []  # refused at load, so no provider was built and no request was sent

    def test_cli_base_url_flag_with_http_host_exits_1(self, tmp_path, monkeypatch, capsys):
        sent = []
        real_client = httpx.Client

        def offline_client(*args, **kwargs):  # never touch the network, even before the fix
            kwargs["transport"] = httpx.MockTransport(lambda r: sent.append(r) or httpx.Response(500))
            return real_client(*args, **kwargs)

        monkeypatch.setattr("llm_eval_kit.providers.openai_compat.httpx.Client", offline_client)
        path = tmp_path / "s.yaml"
        path.write_text(yaml.dump({"examples": [{"input": "q", "expected": "a"}]}))
        code = cli.main([str(path), "--provider", "openai", "--model", "m", "--base-url", "http://192.0.2.1/v1",
                         "--no-cache", "--retries", "0"])
        assert code == 1
        err = capsys.readouterr().err
        assert "base_url must be an https URL" in err and "192.0.2.1" not in err
        assert sent == []


class TestSafeYaml:
    def test_python_tags_rejected(self, tmp_path):
        path = tmp_path / "evil.yaml"
        path.write_text("!!python/object/apply:os.system ['echo pwned']\n")
        with pytest.raises(yaml.YAMLError):
            load_suite(path)


class TestRegexLimits:
    def test_long_pattern_rejected(self):
        with pytest.raises(ValidationError, match="longer than"):
            ValidatorConfig(type="regex", pattern="a" * 501)

    def test_invalid_pattern_rejected_at_load(self):
        with pytest.raises(ValidationError, match="invalid regex"):
            ValidatorConfig(type="regex", pattern="(unclosed")

    def test_oversized_output_fails_without_running_regex(self):
        cfg = ValidatorConfig(type="regex", pattern="x", invert=True)
        result = validate_regex("a" * (MAX_REGEX_INPUT_CHARS + 1), cfg)
        assert not result.passed
        assert "too long" in result.detail

    @pytest.mark.parametrize("invert", [False, True])
    def test_catastrophic_pattern_times_out_as_failure(self, invert):
        cfg = ValidatorConfig(type="regex", pattern=r"(a+)+$", invert=invert)
        start = time.monotonic()
        result = validate_regex("a" * 5000 + "b", cfg)
        elapsed = time.monotonic() - start
        assert elapsed < REGEX_TIMEOUT_S + 2.0
        assert not result.passed
        assert result.detail == f"regex timed out after {REGEX_TIMEOUT_S:g} s"

    def test_normal_patterns_unchanged(self):
        cfg = ValidatorConfig(type="regex", pattern=r"\d{3}-\d{4}")
        assert validate_regex("Call 555-1234 today", cfg).passed
        miss = validate_regex("no phone number here", cfg)
        assert not miss.passed
        assert "not found" in miss.detail


def test_base_url_with_whitespace_or_control_characters_is_refused():
    """httpx rejects these later with a traceback; refuse them up front with the fixed message."""
    from llm_eval_kit.config import base_url_problem
    for url in ("http://local\thost/v1", "http://evil.example\n@localhost/v1", " https://ok.example/v1",
                "https://ok.example/v1\r", "https://ok.\x7fexample/v1"):
        problem = base_url_problem(url, owner="judge")
        assert problem and problem.startswith("judge: base_url must"), url
        assert url.strip() not in problem and "example" not in problem  # never repeats the URL
    assert base_url_problem("https://ok.example/v1", owner="judge") is None
