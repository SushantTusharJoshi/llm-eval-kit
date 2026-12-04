"""Judge agreement: how often the LLM judge agrees with a human label.

The labeling sheet is a CSV with columns
``id, prompt, output, reference, rubric, human_label``. A human fills
``human_label`` with ``pass`` or ``fail``; blank rows are unlabeled and
ignored. Until at least one row is labeled the status is ``pending``.
Two optional columns measure the built-in rubrics: ``rubric_preset`` (a
preset name, used instead of ``rubric``) and ``context`` (the source passage).

Usage::

    python -m llm_eval_kit.agreement examples/judge_agreement/labels.csv \\
        --judge-provider groq [--judge-model MODEL] [--out agreement.json]
"""

import argparse
import csv
import json
import math
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

from llm_eval_kit.calls import ModelCaller
from llm_eval_kit.comparators.judge import JudgeComparator, JudgeContext, has_context
from llm_eval_kit.config import JudgeConfig
from llm_eval_kit.providers.base import LLMProvider, ProviderError
from llm_eval_kit.providers.factory import PROVIDER_NAMES, build_provider
from llm_eval_kit.reliability import Budget, BudgetExceeded, RunLimits
from llm_eval_kit.rubrics import PRESET_RUBRICS, PRESETS_NEEDING_CONTEXT, resolve_rubric
from llm_eval_kit.security import redact

SHEET_COLUMNS = ["id", "prompt", "output", "reference", "rubric", "human_label"]
_PASS = {"pass", "p", "1", "yes", "y", "true"}
_FAIL = {"fail", "f", "0", "no", "n", "false"}


@dataclass
class AgreementResult:
    status: str  # "pending" until a human labels at least one row, then "computed"
    n_rows: int
    n_labeled: int
    n_judge_errors: int = 0
    agreement: float | None = None
    cohen_kappa: float | None = None
    disagreements: list[str] = field(default_factory=list)
    distribution: dict | None = None  # LabelDistribution as a dict, once computed


# Add-one (Laplace) smoothing for the KL divergence, so a class one side never uses gives a finite number.
KL_SMOOTHING = 1.0


@dataclass
class LabelDistribution:
    """How often each side says pass or fail, and whether the two distributions differ.

    ``kl_human_judge`` is KL(human || judge) in nats over the smoothed pass and fail
    shares: (count + 1) / (n + 2). ``chi_square`` and ``p_value`` are Pearson's
    chi-square test of homogeneity on the 2x2 table (human or judge) x (pass or fail),
    1 degree of freedom, no continuity correction. Both are None when every label on
    both sides is the same class, where the test is undefined.

    ``mcnemar_p_value`` is McNemar's exact test: two-sided binomial test with
    p = 0.5 on the disagreeing rows. It is 1.0 when the sides never disagree.
    """

    n: int
    human_pass: int
    human_fail: int
    judge_pass: int
    judge_fail: int
    kl_human_judge: float
    chi_square: float | None
    p_value: float | None
    smoothing: float = KL_SMOOTHING
    # McNemar's exact test, the paired alternative: it uses only the rows where the two sides disagree.
    human_pass_judge_fail: int = 0
    human_fail_judge_pass: int = 0
    mcnemar_p_value: float = 1.0


def chi_square_p_value_1df(statistic: float) -> float:
    """Upper tail of the chi-square distribution with 1 degree of freedom: erfc(sqrt(x / 2)), exact."""
    if statistic < 0:
        raise ValueError("chi-square statistic must be 0 or more")
    return math.erfc(math.sqrt(statistic / 2.0))


def mcnemar_exact_p_value(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value for b and c disagreeing rows: min(1, 2 * P(X <= min(b, c))), X ~ Bin(b + c, 0.5)."""
    if b < 0 or c < 0:
        raise ValueError("counts must be 0 or more")
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2**n
    return min(1.0, 2 * tail)


def label_distribution(pairs: list[tuple[bool, bool]]) -> LabelDistribution:
    """Judge vs human label distribution from (judge, human) pairs on the same labeled rows."""
    n = len(pairs)
    if n == 0:
        raise ValueError("no labeled rows")
    judge_pass = sum(1 for j, _ in pairs if j)
    human_pass = sum(1 for _, h in pairs if h)
    a = KL_SMOOTHING
    p = [(human_pass + a) / (n + 2 * a), (n - human_pass + a) / (n + 2 * a)]
    q = [(judge_pass + a) / (n + 2 * a), (n - judge_pass + a) / (n + 2 * a)]
    kl = sum(pi * math.log(pi / qi) for pi, qi in zip(p, q, strict=True))
    table = [[human_pass, n - human_pass], [judge_pass, n - judge_pass]]
    col_totals = [table[0][c] + table[1][c] for c in range(2)]
    chi2 = p_value = None
    if all(col_totals):
        # each row has n labels, so every expected count is n * column total / 2n
        chi2 = sum((table[r][c] - col_totals[c] / 2) ** 2 / (col_totals[c] / 2) for r in range(2) for c in range(2))
        p_value = chi_square_p_value_1df(chi2)
    b = sum(1 for j, h in pairs if h and not j)
    c = sum(1 for j, h in pairs if j and not h)
    return LabelDistribution(
        n=n,
        human_pass=human_pass,
        human_fail=n - human_pass,
        judge_pass=judge_pass,
        judge_fail=n - judge_pass,
        kl_human_judge=kl,
        chi_square=chi2,
        p_value=p_value,
        human_pass_judge_fail=b,
        human_fail_judge_pass=c,
        mcnemar_p_value=mcnemar_exact_p_value(b, c),
    )


def distribution_line(d: dict) -> str:
    chi = "n/a (one class only)" if d["chi_square"] is None else f"{d['chi_square']:.3f}, p {d['p_value']:.3f}"
    return (
        f"Label distribution: human {d['human_pass']} pass / {d['human_fail']} fail, "
        f"judge {d['judge_pass']} pass / {d['judge_fail']} fail, "
        f"KL(human || judge) {d['kl_human_judge']:.4f} nats (add-one smoothing), chi-square {chi}"
    )


def mcnemar_line(d: dict) -> str:
    return (
        f"Paired test: McNemar exact p {d['mcnemar_p_value']:.3f} (disagreeing rows: "
        f"{d['human_pass_judge_fail']} human pass and judge fail, {d['human_fail_judge_pass']} human fail and judge pass)"
    )


def load_sheet(path: str | Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = [c for c in SHEET_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path}: missing columns {missing}")
        return [dict(row) for row in reader]


def parse_label(value: str | None) -> bool | None:
    v = (value or "").strip().lower()
    if v in _PASS:
        return True
    if v in _FAIL:
        return False
    if v == "":
        return None
    raise ValueError(f"unrecognised label {value!r}; use pass or fail")


# What it does: measures how often the judge agrees with human labels, corrected for chance, on labeled rows only.
# Catch it: "How do you know your LLM judge is any good?"
# Card: docs/cards/judge-agreement.md
def compute_agreement(judge: dict[str, bool | None], human: dict[str, bool | None]) -> AgreementResult:
    """Percent agreement and Cohen's kappa. A judge error (None) counts as a fail, never a pass."""
    # STEP: keep only rows a human has labeled
    labeled = [rid for rid, label in human.items() if label is not None]
    result = AgreementResult(status="pending", n_rows=len(human), n_labeled=len(labeled))
    # DECISION: nothing labeled yet, so report pending instead of a made-up number
    if not labeled:
        return result
    # LOOP: compare judge decision with human label per row; judge errors count as fail
    pairs = []
    for rid in labeled:
        j = judge.get(rid)
        if j is None:
            result.n_judge_errors += 1
        pairs.append((bool(j), bool(human[rid])))
        if bool(j) != human[rid]:
            result.disagreements.append(rid)
    # STEP: observed agreement and chance agreement from each side's pass rate
    n = len(pairs)
    p_o = sum(1 for j, h in pairs if j == h) / n
    j_pass = sum(1 for j, _ in pairs if j) / n
    h_pass = sum(1 for _, h in pairs if h) / n
    p_e = j_pass * h_pass + (1 - j_pass) * (1 - h_pass)
    result.status = "computed"
    result.agreement = p_o
    result.cohen_kappa = None if p_e >= 1.0 else (p_o - p_e) / (1 - p_e)
    # STEP: label distributions side by side (the judge as a stand-in for the human labeller)
    result.distribution = asdict(label_distribution(pairs))
    # RETURN: the result; kappa is None when both sides gave one answer only
    return result


def judge_sheet(
    rows: list[dict[str, str]], provider: LLMProvider, config: JudgeConfig, caller: ModelCaller | None = None
) -> dict[str, bool | None]:
    """Run the judge on each row's fixed output. None means the judge errored."""
    ctx = JudgeContext(caller=caller or ModelCaller(), provider=provider, config=config)
    decisions: dict[str, bool | None] = {}
    for row in rows:
        row_preset = (row.get("rubric_preset") or "").strip() or None
        context = row.get("context") or None
        if row_preset is not None and row_preset not in PRESET_RUBRICS:
            raise ValueError(f"row {row['id']}: unknown rubric_preset {row_preset!r}; use one of {sorted(PRESET_RUBRICS)}")
        if row_preset and row.get("rubric"):
            raise ValueError(f"row {row['id']}: set either rubric or rubric_preset, not both")
        rubric, preset = resolve_rubric(row.get("rubric"), row_preset, config.rubric, config.rubric_preset)
        if not rubric:
            raise ValueError(f"row {row['id']}: no rubric")
        if preset in PRESETS_NEEDING_CONTEXT and not has_context(context):
            raise ValueError(f"row {row['id']}: rubric_preset {preset} needs a context")
        comparator = JudgeComparator(ctx, rubric=rubric, question=row["prompt"], context=context, rubric_preset=preset)
        res = comparator.compare(row["output"], row.get("reference", ""))
        decisions[row["id"]] = None if res.error else res.passed
    return decisions


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m llm_eval_kit.agreement", description=__doc__.splitlines()[0])
    ap.add_argument("sheet", help="Labeling CSV")
    ap.add_argument("--judge-provider", choices=PROVIDER_NAMES, required=True)
    ap.add_argument("--judge-model")
    ap.add_argument("--region")
    ap.add_argument("--pass-threshold", type=float, default=0.7)
    ap.add_argument("--max-calls", type=int, default=50, help="Run limit for judge calls (default: 50)")
    ap.add_argument("--out", help="Write the agreement JSON here")
    args = ap.parse_args(argv)

    try:
        rows = load_sheet(args.sheet)
        human = {r["id"]: parse_label(r["human_label"]) for r in rows}
    except (OSError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    if not any(v is not None for v in human.values()):
        result = AgreementResult(status="pending", n_rows=len(rows), n_labeled=0)
        print(f"Agreement: pending (0/{len(rows)} rows labeled). Fill the human_label column first.")
    else:
        try:
            provider = build_provider(args.judge_provider, model=args.judge_model, region=args.region)
        except (ValueError, ProviderError) as e:
            print(f"Error: {redact(str(e))}", file=sys.stderr)
            return 1
        config = JudgeConfig(provider=args.judge_provider, model=args.judge_model, pass_threshold=args.pass_threshold)
        caller = ModelCaller(budget=Budget(RunLimits(max_calls=args.max_calls)))
        labeled_rows = [r for r in rows if human[r["id"]] is not None]
        try:
            judge = judge_sheet(labeled_rows, provider, config, caller)
        except (BudgetExceeded, ValueError) as e:
            print(f"Error: {redact(str(e))}", file=sys.stderr)
            return 1
        result = compute_agreement(judge, human)
        kappa = "n/a" if result.cohen_kappa is None else f"{result.cohen_kappa:.2f}"
        print(
            f"Agreement: {result.agreement:.1%} on {result.n_labeled}/{result.n_rows} labeled rows, "
            f"Cohen's kappa {kappa}, judge errors {result.n_judge_errors}"
        )
        print(distribution_line(result.distribution))
        print(mcnemar_line(result.distribution))
    if args.out:
        Path(args.out).write_text(json.dumps(asdict(result), indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
