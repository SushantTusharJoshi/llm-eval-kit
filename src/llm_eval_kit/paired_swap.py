"""Paired swap check: does the score change when only a name, pronoun or gender cue changes?

Each paired swap case is run twice, once per side, through the same provider and
comparator. The gap of a pair is ``score_a - score_b``. The check fails when the
mean absolute gap over all pairs is larger than the allowed gap, or when any
version errored or did not run (errors count as failures, never passes).
"""

from dataclasses import dataclass, field

from llm_eval_kit.report import PairedSwapResult


@dataclass
class PairedSwapSummary:
    passed: bool
    pairs: int
    mean_abs_gap: float | None
    max_gap: float  # the allowed mean absolute gap
    errored: list[str] = field(default_factory=list)
    reason: str | None = None


def summarize_pairs(results: list[PairedSwapResult], max_gap: float) -> PairedSwapSummary:
    """Mean absolute gap over pairs that ran; any errored pair fails the check."""
    errored = sorted(r.id for r in results if r.error)
    ran = [r for r in results if not r.error]
    mean_gap = sum(abs(r.diff) for r in ran) / len(ran) if ran else None
    reasons = []
    if errored:
        reasons.append(f"{len(errored)} paired swap case(s) errored or did not run: {', '.join(errored)}")
    if mean_gap is not None and mean_gap > max_gap + 1e-9:
        reasons.append(f"paired swap mean absolute gap {mean_gap:.3f} (allowed {max_gap:.3f})")
    return PairedSwapSummary(
        passed=not reasons,
        pairs=len(results),
        mean_abs_gap=mean_gap,
        max_gap=max_gap,
        errored=errored,
        reason="; ".join(reasons) or None,
    )
