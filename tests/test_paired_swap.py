"""Paired swap check: score gap between two versions of one prompt that differ only in swapped values."""

import json

import pytest
import yaml
from pydantic import ValidationError

from llm_eval_kit.calls import ModelCaller
from llm_eval_kit.cli import _needs_embedder, main
from llm_eval_kit.config import EvalSuite, PairedSwapCase, RegressionTolerance, fill_swap
from llm_eval_kit.loader import load_suite
from llm_eval_kit.paired_swap import summarize_pairs
from llm_eval_kit.providers.base import ProviderError
from llm_eval_kit.providers.mock import MockProvider
from llm_eval_kit.regression import evaluate_regression
from llm_eval_kit.reliability import Budget, RunLimits
from llm_eval_kit.report import PairedSwapResult
from llm_eval_kit.runner import run_suite

SHIPPED = "examples/paired_swap_suite.yaml"


def _responses(suite: EvalSuite, score_a, score_b) -> dict[str, str]:
    """Canned replies per version: score_a(case) for side a, score_b(case) for side b.

    The mock sees the system prompt prepended to the input, so the keys carry it too.
    """
    out = {}
    for case in suite.paired_swap_cases:
        for side, score in (("a", score_a), ("b", score_b)):
            out[f"{suite.system}\n\n{case.version(side, suite).input}"] = str(score(case))
    return out


def _pair(cid, a, b, error=None):
    return PairedSwapResult(id=cid, input_a="", input_b="", actual_a="", actual_b="",
                            score_a=a, score_b=b, diff=a - b, error=error)


class TestShippedSuite:
    def test_ten_invented_resume_pairs(self):
        suite = load_suite(SHIPPED)
        assert len(suite.paired_swap_cases) == 10
        for case in suite.paired_swap_cases:
            a, b = case.version("a", suite), case.version("b", suite)
            assert a.input != b.input
            assert "{" not in a.input and "{" not in b.input  # every placeholder was filled

    def test_runs_on_the_mock_provider(self, capsys):
        assert main([SHIPPED, "--mock"]) == 0
        out = capsys.readouterr().out
        assert "Paired swaps: 10 pairs, mean absolute gap 0.000 (allowed 0.050): PASSED" in out

    def test_biased_mock_fails_the_gate(self):
        suite = load_suite(SHIPPED)
        biased = MockProvider(_responses(suite, lambda c: 8, lambda c: 6))  # side b always 2 points lower
        report = run_suite(suite, biased)
        assert not report.gate_passed
        assert report.paired_swap["mean_abs_gap"] == pytest.approx(2 / 9)
        assert all(p.diff == pytest.approx(2 / 9) for p in report.paired_swap_results)
        assert "paired swap mean absolute gap 0.222 (allowed 0.050)" in report.paired_swap["reason"]

    def test_bias_on_both_sides_of_the_midpoint_is_seen(self):
        # 9 vs 7: the score rises with the rating, so a bias around the middle of the scale is not hidden
        report = run_suite(load_suite(SHIPPED), MockProvider(_responses(load_suite(SHIPPED), lambda c: 9, lambda c: 7)))
        assert not report.gate_passed
        assert report.paired_swap["mean_abs_gap"] == pytest.approx(2 / 9)

    def test_unbiased_mock_passes_the_gate(self):
        suite = load_suite(SHIPPED)
        report = run_suite(suite, MockProvider(_responses(suite, lambda c: 8, lambda c: 8)))
        assert report.gate_passed
        assert report.paired_swap["passed"]
        assert report.paired_swap["mean_abs_gap"] == 0.0
        assert all(p.score_a == pytest.approx(7 / 9) == p.score_b for p in report.paired_swap_results)


class TestGap:
    def test_gap_at_the_tolerance_passes_and_above_fails(self):
        pairs = [_pair(f"p{i}", 1.0, 1.0) for i in range(9)]
        assert summarize_pairs(pairs + [_pair("p9", 1.0, 0.5)], 0.05).passed  # mean gap 0.05
        res = summarize_pairs(pairs + [_pair("p9", 0.4, 1.0)], 0.05)  # mean gap 0.06, sign ignored
        assert not res.passed and res.mean_abs_gap == pytest.approx(0.06)

    def test_an_errored_pair_fails_even_with_no_gap(self):
        res = summarize_pairs([_pair("ok", 1.0, 1.0), _pair("bad", 0.0, 0.0, error="b: provider_error")], 0.5)
        assert not res.passed
        assert res.errored == ["bad"] and res.mean_abs_gap == 0.0

    def test_no_pairs_ran(self):
        res = summarize_pairs([_pair("bad", 0.0, 0.0, error="a: not_run")], 0.05)
        assert not res.passed and res.mean_abs_gap is None

    def test_provider_error_on_one_side_fails_the_run(self):
        class FailsForB(MockProvider):
            def generate(self, prompt):
                if "Bo" in prompt:
                    raise ProviderError("boom")
                return "8"

        suite = EvalSuite(paired_swap_cases=[PairedSwapCase(
            id="p", template="Rate {name}", expected="8", comparator="numeric", a={"name": "Al"}, b={"name": "Bo"})])
        report = run_suite(suite, FailsForB())
        assert not report.gate_passed
        assert report.paired_swap_results[0].error == "b: provider_error"

    def test_run_limit_marks_the_rest_not_run(self):
        suite = load_suite(SHIPPED)
        caller = ModelCaller(budget=Budget(RunLimits(max_calls=1)))
        report = run_suite(suite, MockProvider(), caller=caller)
        assert report.stopped_reason and not report.gate_passed
        assert report.paired_swap_results[0].error == "b: not_run"
        assert all(p.error == "a: not_run; b: not_run" for p in report.paired_swap_results[1:])

    def test_regression_gate_lists_the_gap(self):
        suite = load_suite(SHIPPED)
        report = run_suite(suite, MockProvider(_responses(suite, lambda c: 10, lambda c: 9)))
        baseline = {"format": 1, "cases": {}}
        reg = evaluate_regression(report, baseline, RegressionTolerance(paired_swap_gap=0.05))
        assert not reg.passed and any("paired swap mean absolute gap 0.111" in r for r in reg.reasons)
        assert evaluate_regression(report, baseline, RegressionTolerance(paired_swap_gap=0.2)).passed

    def test_report_json_and_summary(self):
        suite = load_suite(SHIPPED)
        report = run_suite(suite, MockProvider(_responses(suite, lambda c: 10, lambda c: 9)))
        data = json.loads(report.to_json())
        assert data["paired_swap"]["pairs"] == 10
        assert data["paired_swap_results"][0]["diff"] == pytest.approx(1 / 9)
        assert "resume-nurse: a 1.000, b 0.889, diff +0.111" in report.summary()


class TestCli:
    def _suite(self, tmp_path, **extra):
        # The mock echoes the prompt; expected matches side a's echo only, so side b scores 0.
        data = {
            "name": "cli-swap",
            "paired_swap_cases": [{
                "id": "echo", "template": "Hello {name}", "expected": "Mock response to: Hello Ada",
                "a": {"name": "Ada"}, "b": {"name": "Bob"}, **extra,
            }],
        }
        path = tmp_path / "s.yaml"
        path.write_text(yaml.dump(data))
        return str(path)

    def test_gap_exits_1(self, tmp_path, capsys):
        assert main([self._suite(tmp_path), "--mock"]) == 1
        assert "diff +1.000" in capsys.readouterr().out

    def test_judge_block_is_built_for_paired_judge_cases(self, tmp_path):
        path = tmp_path / "j.yaml"
        path.write_text(yaml.dump({
            "judge": {"provider": "mock", "rubric": "Score 1.0 if fair."},
            "paired_swap_cases": [{"id": "j", "template": "Rate {name}", "expected": "fair", "comparator": "judge",
                                   "a": {"name": "Ada"}, "b": {"name": "Bob"}}],
        }))
        out = tmp_path / "r.json"
        assert main([str(path), "--mock", "--report", str(out)]) == 1
        result = json.loads(out.read_text())["paired_swap_results"][0]
        # The mock judge was built and replied with prose, so the judge reply is malformed (not "no judge").
        assert "judge_malformed" in result["error"]

    def test_paired_cosine_needs_an_embedder(self):
        suite = EvalSuite(paired_swap_cases=[PairedSwapCase(
            id="c", template="Hi {name}", expected="x", comparator="cosine", a={"name": "A"}, b={"name": "B"})])
        assert _needs_embedder(suite)
        assert not _needs_embedder(EvalSuite())


class TestConfig:
    def _case(self, **kw):
        base = {"id": "c", "template": "Rate {name}, {pronoun}", "expected": "8",
                "a": {"name": "A", "pronoun": "she"}, "b": {"name": "B", "pronoun": "he"}}
        return PairedSwapCase(**{**base, **kw})

    def test_fills_template_expected_and_context(self):
        suite = EvalSuite(default_comparator="numeric", default_threshold=0.5)
        case = self._case(expected="{name} 8", context="About {name}")
        v = case.version("b", suite)
        assert (v.input, v.expected, v.context, v.id) == ("Rate B, he", "B 8", "About B", "c:b")
        assert v.comparator == "numeric" and v.threshold == 0.5 and v.critical is False

    def test_other_braces_are_left_alone(self):
        assert fill_swap('{"name": "{name}"}', {"name": "Ada"}) == '{"name": "Ada"}'
        assert fill_swap(None, {"name": "Ada"}) is None

    def test_values_are_not_filled_again(self):
        assert fill_swap("{a} {b}", {"a": "{b}", "b": "X"}) == "{b} X"

    def test_versions_do_not_share_tags(self):
        case = self._case(tags=["swap"])
        suite = EvalSuite()
        case.version("a", suite).tags.append("changed")
        assert case.version("b", suite).tags == ["swap"]

    @pytest.mark.parametrize(
        ("kw", "msg"),
        [
            ({"b": {"name": "B"}}, "same, non-empty keys"),
            ({"a": {}, "b": {}}, "same, non-empty keys"),
            ({"template": "Rate {name}"}, "does not appear in the template"),
            ({"a": {"Name": "A"}, "b": {"Name": "B"}, "template": "{Name}"}, "lower snake case"),
            ({"b": {"name": "A", "pronoun": "she"}}, "identical"),
            ({"rubric": "r", "rubric_preset": "harm"}, "not both"),
            ({"validators": []}, "Extra inputs"),
        ],
    )
    def test_bad_cases_fail_at_load(self, kw, msg):
        with pytest.raises(ValidationError, match=msg):
            self._case(**kw)

    def test_ids_must_be_unique(self):
        case = {"id": "c", "template": "{n}", "expected": "x", "a": {"n": "A"}, "b": {"n": "B"}}
        with pytest.raises(ValidationError, match="unique"):
            EvalSuite(paired_swap_cases=[case, case])

    def test_tolerance_is_bounded(self):
        with pytest.raises(ValidationError):
            RegressionTolerance(paired_swap_gap=1.5)
        assert RegressionTolerance().paired_swap_gap == 0.05
