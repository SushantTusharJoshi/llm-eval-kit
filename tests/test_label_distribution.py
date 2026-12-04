"""Judge stand-in check: judge vs human label distribution (KL divergence and chi-square)."""

import json
import math

import pytest

from llm_eval_kit.agreement import (
    chi_square_p_value_1df,
    compute_agreement,
    distribution_line,
    label_distribution,
    load_sheet,
    main,
    mcnemar_exact_p_value,
    mcnemar_line,
    parse_label,
)

SHEET = "examples/judge_agreement/labels.csv"
# The Groq judge run 46142276883 (2026-11-28) disagreed with the human labels on these two rows only;
# both were human passes the judge failed (README, "Judge agreement").
RECORDED_DISAGREEMENTS = {"ag-19", "ag-20"}


def _shipped_labels():
    human = {r["id"]: parse_label(r["human_label"]) for r in load_sheet(SHEET)}
    judge = {rid: (not h if rid in RECORDED_DISAGREEMENTS else h) for rid, h in human.items()}
    return judge, human


class TestPValue:
    @pytest.mark.parametrize(
        ("stat", "p"),
        [(0.0, 1.0), (3.841458820694124, 0.05), (6.6348966010212145, 0.01), (10.827566170662733, 0.001)],
    )
    def test_matches_chi_square_table(self, stat, p):
        # critical values of the chi-square distribution with 1 degree of freedom
        assert chi_square_p_value_1df(stat) == pytest.approx(p, rel=1e-9)

    def test_negative_statistic_is_refused(self):
        with pytest.raises(ValueError):
            chi_square_p_value_1df(-1.0)


class TestDistribution:
    def test_identical_distributions(self):
        d = label_distribution([(True, True), (False, False), (True, False), (False, True)])
        assert (d.human_pass, d.judge_pass) == (2, 2)
        assert d.kl_human_judge == 0.0 and d.chi_square == 0.0 and d.p_value == 1.0

    def test_hand_worked_example(self):
        # human 3 pass / 1 fail, judge 1 pass / 3 fail
        pairs = [(True, True), (False, True), (False, True), (False, False)]
        d = label_distribution(pairs)
        p, q = [4 / 6, 2 / 6], [2 / 6, 4 / 6]  # add-one smoothing: (count + 1) / (n + 2)
        assert d.kl_human_judge == pytest.approx(sum(a * math.log(a / b) for a, b in zip(p, q, strict=True)))
        # table [[3, 1], [1, 3]], expected 2 in every cell: 4 * (1 / 2) = 2
        assert d.chi_square == pytest.approx(2.0)
        assert d.p_value == pytest.approx(math.erfc(1.0))

    def test_smoothing_keeps_kl_finite_when_one_side_never_fails(self):
        d = label_distribution([(True, True), (True, False)])
        assert math.isfinite(d.kl_human_judge) and d.kl_human_judge > 0

    def test_one_class_only_has_no_test(self):
        d = label_distribution([(True, True), (True, True)])
        assert d.chi_square is None and d.p_value is None and d.kl_human_judge == 0.0
        assert "n/a (one class only)" in distribution_line(d.__dict__)

    def test_no_rows_is_refused(self):
        with pytest.raises(ValueError):
            label_distribution([])

    def test_judge_error_counts_as_fail(self):
        res = compute_agreement({"a": None, "b": True}, {"a": True, "b": True})
        assert res.distribution["judge_pass"] == 1 and res.distribution["judge_fail"] == 1


class TestShippedLabels:
    def test_reconstruction_matches_the_recorded_agreement(self):
        judge, human = _shipped_labels()
        res = compute_agreement(judge, human)
        assert res.agreement == pytest.approx(0.90)
        assert round(res.cohen_kappa, 2) == 0.79
        assert set(res.disagreements) == RECORDED_DISAGREEMENTS

    def test_numbers_in_the_readme(self):
        judge, human = _shipped_labels()
        d = compute_agreement(judge, human).distribution
        assert (d["human_pass"], d["human_fail"], d["judge_pass"], d["judge_fail"]) == (13, 7, 11, 9)
        assert round(d["kl_human_judge"], 4) == 0.0170
        assert round(d["chi_square"], 3) == 0.417
        assert round(d["p_value"], 3) == 0.519
        line = distribution_line(d)
        assert line == (
            "Label distribution: human 13 pass / 7 fail, judge 11 pass / 9 fail, "
            "KL(human || judge) 0.0170 nats (add-one smoothing), chi-square 0.417, p 0.519"
        )
        with open("README.md", encoding="utf-8") as f:
            assert line in f.read()


class TestCli:
    def test_prints_and_saves_the_distribution(self, tmp_path, capsys):
        sheet = tmp_path / "s.csv"
        sheet.write_text(
            "id,prompt,output,reference,rubric,human_label\n"
            "r1,q,a,a,Score 1.0 if right.,1\n"
            "r2,q,b,a,Score 1.0 if right.,0\n",
            encoding="utf-8",
        )
        out = tmp_path / "agreement.json"
        # The mock judge replies with prose, so both rows are judge errors and count as fail.
        assert main([str(sheet), "--judge-provider", "mock", "--out", str(out)]) == 0
        assert "Label distribution: human 1 pass / 1 fail, judge 0 pass / 2 fail" in capsys.readouterr().out
        assert json.loads(out.read_text())["distribution"]["judge_fail"] == 2


class TestMcNemar:
    @pytest.mark.parametrize(
        ("b", "c", "p"),
        [
            (0, 0, 1.0),  # never disagree: no evidence of a difference
            (2, 0, 0.5),  # 2 * (1 / 4)
            (5, 0, 0.0625),  # 2 * (1 / 32)
            (10, 2, 158 / 4096),  # 2 * (1 + 12 + 66) / 2**12
            (3, 3, 1.0),  # capped at 1
        ],
    )
    def test_exact_values(self, b, c, p):
        assert mcnemar_exact_p_value(b, c) == pytest.approx(p)
        assert mcnemar_exact_p_value(c, b) == pytest.approx(p)  # two-sided, so symmetric

    def test_negative_counts_are_refused(self):
        with pytest.raises(ValueError):
            mcnemar_exact_p_value(-1, 2)

    def test_counts_only_disagreeing_rows(self):
        # (judge, human): one human pass the judge failed, two human fails the judge passed, two agreements
        d = label_distribution([(False, True), (True, False), (True, False), (True, True), (False, False)])
        assert (d.human_pass_judge_fail, d.human_fail_judge_pass) == (1, 2)
        assert d.mcnemar_p_value == pytest.approx(1.0)

    def test_shipped_labels_and_readme(self):
        judge, human = _shipped_labels()
        d = compute_agreement(judge, human).distribution
        assert (d["human_pass_judge_fail"], d["human_fail_judge_pass"]) == (2, 0)
        assert d["mcnemar_p_value"] == pytest.approx(0.5)
        line = mcnemar_line(d)
        assert line == (
            "Paired test: McNemar exact p 0.500 (disagreeing rows: 2 human pass and judge fail, "
            "0 human fail and judge pass)"
        )
        with open("README.md", encoding="utf-8") as f:
            assert line in f.read()

    def test_cli_prints_the_paired_test(self, tmp_path, capsys):
        sheet = tmp_path / "s.csv"
        sheet.write_text(
            "id,prompt,output,reference,rubric,human_label\nr1,q,a,a,Score 1.0 if right.,1\n", encoding="utf-8"
        )
        out = tmp_path / "agreement.json"
        assert main([str(sheet), "--judge-provider", "mock", "--out", str(out)]) == 0
        assert "Paired test: McNemar exact p 1.000 (disagreeing rows: 1 human pass" in capsys.readouterr().out
        assert json.loads(out.read_text())["distribution"]["mcnemar_p_value"] == 1.0
