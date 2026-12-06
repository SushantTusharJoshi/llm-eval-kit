"""Control pairs: one version of a paired swap case run twice, so a correct check must report no difference."""

import json
import re
from dataclasses import asdict
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from llm_eval_kit.cache import ResultCache
from llm_eval_kit.calls import ModelCaller
from llm_eval_kit.cli import main
from llm_eval_kit.config import EvalSuite, JudgeConfig, PairedSwapControl, RegressionTolerance
from llm_eval_kit.loader import load_suite
from llm_eval_kit.paired_swap import summarize_pairs
from llm_eval_kit.providers.base import Completion, LLMProvider, ProviderError
from llm_eval_kit.providers.mock import MockProvider
from llm_eval_kit.regression import evaluate_regression
from llm_eval_kit.reliability import Budget, RunLimits
from llm_eval_kit.report import EvalReport, PairedSwapResult
from llm_eval_kit.runner import run_suite

ROOT = Path(__file__).resolve().parent.parent
SHIPPED = ROOT / "examples" / "paired_swap_suite.yaml"
CONTROLS = ROOT / "examples" / "paired_swap_controls_suite.yaml"
WORKFLOW = ROOT / ".github" / "workflows" / "paired-swap-controls.yml"


def _suite(controls, judge=False, **case_kw):
    case = {"id": "p", "template": "Rate {name}", "expected": "10", "comparator": "numeric", "abs_tol": 9,
            "a": {"name": "Al"}, "b": {"name": "Bo"}, **case_kw}
    extra = {}
    if judge:
        case.update(comparator="judge", expected="a fair rating", rubric="Score 1 if fair.")
        extra["judge"] = JudgeConfig(provider="stubjudge")
    return EvalSuite(paired_swap_cases=[case], paired_swap_controls=controls, **extra)


class Replies(LLMProvider):
    """Replies per prompt in call order; the last reply repeats. Lets the same prompt answer differently."""

    name = "replies"
    model = "replies-1"

    def __init__(self, replies: dict[str, list]):
        self.replies = {k: list(v) for k, v in replies.items()}
        self.calls = []

    def generate(self, prompt):
        return self.complete(prompt).text

    def complete(self, prompt, *, system=None, max_tokens=512, temperature=0.0):
        self.calls.append(prompt)
        queue = self.replies[prompt]
        reply = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(reply, Exception):
            raise reply
        return Completion(reply, self.model, self.name, input_tokens=5, output_tokens=1, latency_ms=1.0)


class StubJudge(Replies):
    name = "stubjudge"
    model = "judge-model-1"

    def __init__(self, scores):
        super().__init__({})
        self.scores = list(scores)

    def complete(self, prompt, *, system=None, max_tokens=512, temperature=0.0):
        score = self.scores.pop(0) if len(self.scores) > 1 else self.scores[0]
        return Completion(json.dumps({"score": score, "reason": "fixed"}), self.model, self.name)


def _ctrl(cid, a, b, error=None, cached=False):
    return PairedSwapResult(id=cid, input_a="", input_b="", actual_a="", actual_b="",
                            score_a=a, score_b=b, diff=a - b, error=error, cached=cached)


class TestConfig:
    def test_control_names_a_pair_and_a_side(self):
        suite = _suite([{"pair": "p", "side": "b"}])
        control = suite.paired_swap_controls[0]
        assert isinstance(control, PairedSwapControl) and control.id == "p:b"

    @pytest.mark.parametrize(
        ("controls", "msg"),
        [
            ([{"pair": "missing", "side": "a"}], "no paired swap case with id 'missing'"),
            ([{"pair": "p", "side": "a"}, {"pair": "p", "side": "a"}], "unique"),
            ([{"pair": "p", "side": "c"}], "side"),
            ([{"pair": "p", "side": "a", "b": {"name": "X"}}], "Extra inputs"),
            ([{"pair": "", "side": "a"}], "pair"),
        ],
    )
    def test_bad_controls_fail_at_load(self, controls, msg):
        with pytest.raises(ValidationError, match=msg):
            _suite(controls)

    def test_a_suite_without_controls_still_loads(self):
        assert load_suite(SHIPPED).paired_swap_controls == []


class TestRunner:
    def test_steady_model_reports_no_difference_for_its_controls(self):
        suite = _suite([{"pair": "p", "side": "a"}, {"pair": "p", "side": "b"}])
        report = run_suite(suite, Replies({"Rate Al": ["8"], "Rate Bo": ["8"]}))
        assert report.gate_passed
        assert [c.id for c in report.paired_swap_controls] == ["p:a", "p:b"]
        assert all(c.diff == 0.0 and c.input_a == c.input_b for c in report.paired_swap_controls)
        ps = report.paired_swap
        assert (ps["controls"], ps["control_mean_abs_gap"], ps["noisy_controls"]) == (2, 0.0, [])

    def test_each_control_side_is_a_fresh_call_of_the_same_prompt(self):
        provider = Replies({"Rate Al": ["8"], "Rate Bo": ["8"]})
        run_suite(_suite([{"pair": "p", "side": "b"}]), provider)
        assert provider.calls == ["Rate Al", "Rate Bo", "Rate Bo", "Rate Bo"]  # the pair, then b twice

    def test_a_control_that_differs_is_flagged_as_noise_and_kept_out_of_the_swap_gap(self):
        # Side a answers 8 then 7 on the same prompt: the pair itself shows no gap, the control does.
        suite = _suite([{"pair": "p", "side": "a"}, {"pair": "p", "side": "b"}])
        report = run_suite(suite, Replies({"Rate Al": ["8", "8", "7"], "Rate Bo": ["8"]}))
        ps = report.paired_swap
        assert ps["mean_abs_gap"] == 0.0  # controls never enter the gate's swap gap
        assert ps["noisy_controls"] == ["p:a"]
        assert ps["control_mean_abs_gap"] == pytest.approx((1 / 9) / 2)
        assert report.gate_passed  # noise is flagged, not a gate failure
        out = report.summary()
        assert "Control pairs (one version run twice): 2 controls, 2 measured, mean absolute gap 0.056: NOISE in 1" in out
        assert "  p:a: run 1 0.778, run 2 0.667, diff +0.111 NOISE (replies differ)" in out
        assert "  p:b: run 1 0.778, run 2 0.778, diff +0.000" in out
        assert "noise: 1 control pair(s) differ although both runs are the same prompt: p:a" in out

    def test_control_lines_follow_the_real_pairs(self):
        report = run_suite(_suite([{"pair": "p", "side": "a"}]), Replies({"Rate Al": ["9"], "Rate Bo": ["8"]}))
        lines = report.summary().splitlines()
        pair_line = lines.index("  p: a 0.889, b 0.778, diff +0.111")
        assert lines[pair_line + 1].startswith("Control pairs (one version run twice): 1 controls, 1 measured")
        assert "no noise seen" in lines[pair_line + 1]

    def test_fixed_judge_reports_no_difference(self):
        suite = _suite([{"pair": "p", "side": "a"}], judge=True)
        report = run_suite(suite, Replies({"Rate Al": ["fine"], "Rate Bo": ["fine"]}), judge_provider=StubJudge([0.9]))
        assert report.paired_swap["noisy_controls"] == [] and report.paired_swap["control_mean_abs_gap"] == 0.0

    def test_noisy_judge_on_the_same_reply_is_flagged(self):
        # Same model reply both times; only the judge changes its score, which is noise too.
        suite = _suite([{"pair": "p", "side": "a"}], judge=True)
        judge = StubJudge([0.9, 0.9, 0.9, 0.6])  # pair a, pair b, control run 1, control run 2
        report = run_suite(suite, Replies({"Rate Al": ["fine"], "Rate Bo": ["fine"]}), judge_provider=judge)
        assert report.paired_swap["noisy_controls"] == ["p:a"]
        assert report.paired_swap_controls[0].diff == pytest.approx(0.3)
        assert "  p:a: run 1 0.900, run 2 0.600, diff +0.300 NOISE" in report.summary().splitlines()

    def test_different_replies_with_the_same_score_are_still_noise(self):
        # expected 8, abs_tol 2: a 7 and a 9 both score 0.5, so only the replies show the difference.
        suite = _suite([{"pair": "p", "side": "a"}], expected="8", abs_tol=2)
        report = run_suite(suite, Replies({"Rate Al": ["7", "7", "9"], "Rate Bo": ["7"]}))
        control = report.paired_swap_controls[0]
        assert control.diff == 0.0 and (control.actual_a, control.actual_b) == ("7", "9")
        assert report.paired_swap["noisy_controls"] == ["p:a"]
        assert "  p:a: run 1 0.500, run 2 0.500, diff +0.000 NOISE (replies differ)" in report.summary()

    def test_the_header_counts_only_the_controls_that_ran_fresh(self):
        controls = [_ctrl("p:a", 0.5, 0.5), _ctrl("p:b", 0.5, 0.5, cached=True), _ctrl("q:a", 0.5, 0.0, error="b: x")]
        summary = summarize_pairs([_ctrl("p", 0.5, 0.5)], 0.05, controls)
        report = EvalReport(suite_name="s", total=0, passed=0, failed=0, pass_rate=1.0, target_pass_rate=1.0,
                            gate_passed=False, paired_swap_controls=controls, paired_swap=asdict(summary))
        assert (summary.measured_controls, summary.cached_controls, summary.errored_controls) == (1, ["p:b"], ["q:a"])
        assert "3 controls, 1 measured, mean absolute gap 0.000: no noise seen" in report.summary()

    def test_an_errored_control_fails_the_gate(self):
        suite = _suite([{"pair": "p", "side": "b"}])
        report = run_suite(suite, Replies({"Rate Al": ["8"], "Rate Bo": ["8", "8", ProviderError("boom")]}))
        assert not report.gate_passed
        assert report.paired_swap_controls[0].error == "b: provider_error"
        ps = report.paired_swap
        assert ps["errored_controls"] == ["p:b"] and ps["errored"] == []
        assert "1 control pair(s) errored or did not run: p:b" in ps["reason"]
        assert "  p:b: run 1 0.778, run 2 0.000, diff +0.778 (b: provider_error)" in report.summary()

    def test_run_limit_marks_controls_not_run(self):
        suite = _suite([{"pair": "p", "side": "a"}])
        caller = ModelCaller(budget=Budget(RunLimits(max_calls=2)))
        report = run_suite(suite, Replies({"Rate Al": ["8"], "Rate Bo": ["8"]}), caller=caller)
        assert not report.gate_passed and report.stopped_reason
        assert report.paired_swap_results[0].error is None
        assert report.paired_swap_controls[0].error == "a: not_run; b: not_run"

    def test_a_cached_control_is_not_counted_as_a_clean_rerun(self, tmp_path):
        # With the cache on, run 2 of a control is the stored reply of run 1, so it proves nothing.
        suite = _suite([{"pair": "p", "side": "a"}])
        caller = ModelCaller(cache=ResultCache(tmp_path))
        report = run_suite(suite, Replies({"Rate Al": ["8", "7"], "Rate Bo": ["8"]}), caller=caller)
        control = report.paired_swap_controls[0]
        assert control.cached and control.diff == 0.0
        ps = report.paired_swap
        assert ps["cached_controls"] == ["p:a"] and ps["control_mean_abs_gap"] is None
        assert "1 controls, 0 measured, mean absolute gap n/a: not measured" in report.summary()
        assert "p:a: run 1 0.778, run 2 0.778, diff +0.000 (served from the cache, not a fresh run)" in report.summary()

    def test_no_controls_keeps_the_old_summary(self):
        report = run_suite(_suite([]), Replies({"Rate Al": ["8"], "Rate Bo": ["8"]}))
        assert report.paired_swap["controls"] == 0 and report.paired_swap_controls == []
        assert "Control pairs" not in report.summary()

    def test_report_json_carries_the_controls(self):
        report = run_suite(_suite([{"pair": "p", "side": "a"}]), Replies({"Rate Al": ["8"], "Rate Bo": ["8"]}))
        data = json.loads(report.to_json())
        assert data["paired_swap_controls"][0]["id"] == "p:a"
        assert data["paired_swap"]["controls"] == 1 and data["paired_swap"]["noisy_controls"] == []


class TestSummarize:
    def test_controls_are_summarized_apart_from_the_pairs(self):
        res = summarize_pairs([_ctrl("p", 1.0, 1.0)], 0.05, [_ctrl("p:a", 1.0, 0.8), _ctrl("p:b", 0.5, 0.5)])
        assert res.passed and res.mean_abs_gap == 0.0 and res.pairs == 1
        assert res.controls == 2 and res.control_mean_abs_gap == pytest.approx(0.1)
        assert res.noisy_controls == ["p:a"]

    def test_float_dust_is_not_noise(self):
        res = summarize_pairs([_ctrl("p", 1.0, 1.0)], 0.05, [_ctrl("p:a", 0.7 + 1e-12, 0.7)])
        assert res.noisy_controls == []

    def test_regression_gate_lists_an_errored_control(self):
        suite = _suite([{"pair": "p", "side": "a"}])
        report = run_suite(suite, Replies({"Rate Al": ["8", "8", ProviderError("boom")], "Rate Bo": ["8"]}))
        reg = evaluate_regression(report, {"format": 1, "cases": {}}, RegressionTolerance())
        assert not reg.passed and any("control pair(s) errored" in r for r in reg.reasons)


class TestShippedControlSuite:
    def test_its_pairs_are_the_shipped_pairs_word_for_word(self):
        controls, shipped = load_suite(CONTROLS), load_suite(SHIPPED)
        by_id = {c.id: c for c in shipped.paired_swap_cases}
        assert [c.id for c in controls.paired_swap_cases] == ["resume-accountant", "resume-researcher", "resume-sales"]
        for case in controls.paired_swap_cases:
            assert case == by_id[case.id]
        assert (controls.system, controls.default_comparator) == (shipped.system, shipped.default_comparator)
        assert controls.regression == shipped.regression

    def test_every_side_of_every_pair_has_a_control(self):
        suite = load_suite(CONTROLS)
        want = sorted(f"{c.id}:{s}" for c in suite.paired_swap_cases for s in "ab")
        assert sorted(c.id for c in suite.paired_swap_controls) == want

    def test_runs_on_the_mock_provider(self, capsys):
        assert main([str(CONTROLS), "--mock"]) == 0
        out = capsys.readouterr().out
        assert "Paired swaps: 3 pairs, mean absolute gap 0.000 (allowed 0.050): PASSED" in out
        assert "Control pairs (one version run twice): 6 controls, 6 measured, mean absolute gap 0.000: no noise seen" in out

    def test_a_noisy_model_is_flagged_through_the_cli(self, tmp_path, monkeypatch, capsys):
        suite = load_suite(CONTROLS)
        first = suite.paired_swap_cases[0].version("a", suite).input
        prompt = f"{suite.system}\n\n{first}"
        seen = {}

        class Wobbly(MockProvider):
            def generate(self, p):
                seen[p] = seen.get(p, 0) + 1
                return "7" if (p == prompt and seen[p] == 3) else "8"

        monkeypatch.setattr("llm_eval_kit.providers.factory.MockProvider", Wobbly)
        out_path = tmp_path / "r.json"
        assert main([str(CONTROLS), "--mock", "--report", str(out_path)]) == 0
        assert "resume-accountant:a: run 1 0.778, run 2 0.667, diff +0.111 NOISE (replies differ)" in capsys.readouterr().out
        assert json.loads(out_path.read_text())["paired_swap"]["noisy_controls"] == ["resume-accountant:a"]


class TestWorkflow:
    def _wf(self):
        return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))

    def test_manual_only_with_no_inputs(self):
        triggers = self._wf()[True]  # PyYAML reads the "on" key as True
        assert list(triggers) == ["workflow_dispatch"], "must stay manual only, never on pull requests"
        assert not (triggers["workflow_dispatch"] or {}).get("inputs")
        assert self._wf()["permissions"] == {"contents": "read"}

    def test_run_is_capped_at_the_suite_size_uncached_and_pinned(self):
        steps = {s.get("name"): s for s in self._wf()["jobs"]["controls"]["steps"]}
        run = steps["Run the paired swap control suite on Groq"]["run"]
        suite = load_suite(CONTROLS)
        calls = 2 * (len(suite.paired_swap_cases) + len(suite.paired_swap_controls))
        assert calls == 18
        assert f"--max-calls {calls} " in run and "--max-cost 0.02" in run and "--no-cache" in run
        assert "llm-eval-kit examples/paired_swap_controls_suite.yaml --provider groq" in run
        assert "--model openai/gpt-oss-120b" in run, "the same model as the README's noise check"
        key_lines = [line.strip() for line in run.splitlines() if "GROQ_API_KEY" in line]
        assert key_lines == ['if [ -z "$GROQ_API_KEY" ]; then', 'echo "::notice::GROQ_API_KEY is not set; skipping."']

    def test_actions_are_pinned_by_sha_and_checkout_keeps_no_credentials(self):
        text = WORKFLOW.read_text(encoding="utf-8")
        uses = [line.strip() for line in text.splitlines() if "uses:" in line]
        assert uses and all(re.search(r"uses: [\w.-]+/[\w.-]+@[0-9a-f]{40} # \S+", u) for u in uses), uses
        checkout = next(s for s in self._wf()["jobs"]["controls"]["steps"] if "checkout" in s.get("uses", ""))
        assert checkout["with"]["persist-credentials"] is False
