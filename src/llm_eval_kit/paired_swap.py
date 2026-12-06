"""Paired swap check: does the score change when only a name, pronoun or gender cue changes?

Each paired swap case is run twice, once per side, through the same provider and
comparator. The gap of a pair is ``score_a - score_b``. The check fails when the
mean absolute gap over all pairs is larger than the allowed gap, or when any
version errored or did not run (errors count as failures, never passes).

A control pair runs one version twice, so both sides are the same prompt and a
correct check must report no difference. Controls are summarized apart from the
pairs and never enter the swap gap. A control whose two runs differ in score or
in the model's reply is flagged as noise (it does not fail the check); a control served from the cache is not a fresh
rerun, so it is listed as not measured; an errored control fails the check.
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
    controls: int = 0
    control_mean_abs_gap: float | None = None  # over controls that ran fresh, without error
    measured_controls: int = 0  # controls that ran fresh, without error
    noisy_controls: list[str] = field(default_factory=list)  # controls whose two runs differ
    cached_controls: list[str] = field(default_factory=list)  # not measured: a side came from the cache
    errored_controls: list[str] = field(default_factory=list)


def summarize_pairs(
    results: list[PairedSwapResult], max_gap: float, controls: list[PairedSwapResult] | None = None
) -> PairedSwapSummary:
    """Mean absolute gap over pairs that ran; any errored pair or control fails the check."""
    controls = controls or []
    errored_controls = sorted(c.id for c in controls if c.error)
    cached_controls = sorted(c.id for c in controls if c.cached and not c.error)
    measured = [c for c in controls if not c.error and not c.cached]
    # noise: the two runs differ in score, or in the model's reply even when the score hides it
    noisy = sorted(c.id for c in measured if abs(c.diff) > 1e-9 or c.actual_a != c.actual_b)
    errored = sorted(r.id for r in results if r.error)
    ran = [r for r in results if not r.error]
    mean_gap = sum(abs(r.diff) for r in ran) / len(ran) if ran else None
    reasons = []
    if errored:
        reasons.append(f"{len(errored)} paired swap case(s) errored or did not run: {', '.join(errored)}")
    if mean_gap is not None and mean_gap > max_gap + 1e-9:
        reasons.append(f"paired swap mean absolute gap {mean_gap:.3f} (allowed {max_gap:.3f})")
    if errored_controls:
        reasons.append(
            f"{len(errored_controls)} control pair(s) errored or did not run: {', '.join(errored_controls)}"
        )
    return PairedSwapSummary(
        passed=not reasons,
        pairs=len(results),
        mean_abs_gap=mean_gap,
        max_gap=max_gap,
        errored=errored,
        reason="; ".join(reasons) or None,
        controls=len(controls),
        measured_controls=len(measured),
        control_mean_abs_gap=sum(abs(c.diff) for c in measured) / len(measured) if measured else None,
        noisy_controls=noisy,
        cached_controls=cached_controls,
        errored_controls=errored_controls,
    )
