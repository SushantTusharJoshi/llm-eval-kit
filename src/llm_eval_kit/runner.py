"""Eval runner: orchestrates provider calls, comparisons, and validation."""

from dataclasses import asdict

from llm_eval_kit.calls import ModelCaller
from llm_eval_kit.comparators import JudgeContext, get_comparator
from llm_eval_kit.config import EvalSuite, GoldenExample, example_id, is_critical
from llm_eval_kit.guardrails import BedrockGuardrail, run_guardrail_checks
from llm_eval_kit.paired_swap import summarize_pairs
from llm_eval_kit.providers.base import Embedder, LLMProvider, ProviderError
from llm_eval_kit.reliability import BudgetExceeded
from llm_eval_kit.report import EvalReport, ExampleResult, PairedSwapResult, RetrievalExampleResult
from llm_eval_kit.retrieval import check_retrieval
from llm_eval_kit.security import redact
from llm_eval_kit.validators import run_validators


def _error_result(example: GoldenExample, suite: EvalSuite, detail: str, error: str) -> ExampleResult:
    return ExampleResult(
        input=example.input,
        expected=example.expected,
        actual="",
        comparator=example.comparator,
        passed=False,
        score=0.0,
        detail=detail,
        tags=example.tags,
        id=example_id(example),
        error=error,
        critical=is_critical(example, suite),
        check_type=example.check_type,
    )


def _score_example(
    example: GoldenExample,
    suite: EvalSuite,
    provider: LLMProvider,
    embedder: Embedder | None,
    caller: ModelCaller,
    judge_ctx: JudgeContext | None,
) -> tuple[ExampleResult, str | None]:
    """Call the model, compare and validate one case.

    Returns the result and, when a run limit was hit, the reason (the caller stops the run).
    """
    try:
        completion, cost = caller.call(
            provider,
            example.input,
            system=suite.system,
            max_tokens=suite.max_tokens,
            temperature=suite.temperature,
        )
    except BudgetExceeded as e:
        return _error_result(example, suite, f"Not run: {e}", "not_run"), str(e)
    except ProviderError as e:
        msg = redact(str(e))
        return _error_result(example, suite, f"Provider error: {msg}", "provider_error"), None

    actual = completion.text
    try:
        comparator = get_comparator(example, embedder, judge_ctx)
        cmp_result = comparator.compare(actual, example.expected)
    except BudgetExceeded as e:  # the judge or embedding call hit a run limit
        verb = "Not judged" if example.comparator == "judge" else "Not scored"
        res = _error_result(example, suite, f"{verb}: {e}", "not_run")
        res.actual = actual
        return res, str(e)
    except ValueError as e:
        res = _error_result(example, suite, f"Comparator error: {redact(str(e))}", "comparator_error")
        res.actual = actual
        return res, None
    except ProviderError as e:  # the embedding call for a cosine case failed
        res = _error_result(example, suite, f"Embedder error: {redact(str(e))}", "embedder_error")
        res.actual = actual
        return res, None

    val_results = []
    all_validators_passed = True
    if example.validators:
        v_results = run_validators(actual, example.validators)
        for vr in v_results:
            val_results.append({"passed": vr.passed, "detail": vr.detail})
            if not vr.passed:
                all_validators_passed = False

    passed = cmp_result.passed and all_validators_passed and cmp_result.error is None
    # Name the check that failed: a failed validator, not the comparator's "Exact match".
    detail = cmp_result.detail
    failed_checks = "; ".join(v["detail"] for v in val_results if not v["passed"])
    if failed_checks:
        if cmp_result.passed:
            detail = f"Validator failed: {failed_checks}"
        else:
            detail = f"{detail}; validator failed: {failed_checks}"

    result = ExampleResult(
        input=example.input,
        expected=example.expected,
        actual=actual,
        comparator=example.comparator,
        passed=passed,
        # a failed validator fails the case outright, so it adds no score to means or the regression gate
        score=cmp_result.score if all_validators_passed else 0.0,
        detail=detail,
        validator_results=val_results,
        tags=example.tags,
        id=example_id(example),
        input_tokens=completion.input_tokens,
        output_tokens=completion.output_tokens,
        latency_ms=completion.latency_ms,
        cost_usd=cost,
        cached=completion.cached,
        error=cmp_result.error,
        critical=is_critical(example, suite),
        check_type=example.check_type,
        judge=cmp_result.extra or None,
    )
    return result, None


def run_suite(
    suite: EvalSuite,
    provider: LLMProvider,
    embedder: Embedder | None = None,
    *,
    caller: ModelCaller | None = None,
    judge_provider: LLMProvider | None = None,
    guardrail: BedrockGuardrail | None = None,
    guardrail_skip_reason: str = "no guardrail configured",
) -> EvalReport:
    """Run every example. Errors and unrun cases count as failures, never passes.

    ``caller`` carries the cache and run limits; without one, calls are uncached
    and unlimited, which matches the old behaviour. ``judge_provider`` is the
    model used by ``comparator: judge`` cases, configured by the suite's
    ``judge:`` block. The gate fails if any critical case or any retrieval
    check fails, or if the paired swap cases show a mean absolute gap above
    ``regression.paired_swap_gap``. Control pairs are reported next to the
    pairs; one that differs is flagged as noise, one that errored fails the gate.
    """
    caller = caller or ModelCaller()
    results: list[ExampleResult] = []
    stopped_reason: str | None = None
    warnings: list[str] = []
    model_name = str(getattr(provider, "model", provider.name))

    judge_ctx = None
    if judge_provider is not None and suite.judge is not None:
        judge_ctx = JudgeContext(caller=caller, provider=judge_provider, config=suite.judge)
        judge_model = str(getattr(judge_provider, "model", judge_provider.name))
        if (judge_provider.name, judge_model) == (provider.name, model_name):
            warnings.append(f"judge is the same model as the model under test ({provider.name}/{model_name})")

    for example in suite.examples:
        # Apply suite-level defaults for fields not explicitly set on the example
        if "comparator" not in example.model_fields_set:
            example.comparator = suite.default_comparator
        if "threshold" not in example.model_fields_set:
            example.threshold = suite.default_threshold

        if stopped_reason:
            results.append(_error_result(example, suite, f"Not run: {stopped_reason}", "not_run"))
            continue

        res, stop = _score_example(example, suite, provider, embedder, caller, judge_ctx)
        results.append(res)
        stopped_reason = stopped_reason or stop

    def score_pair(pair_id: str, versions: tuple[GoldenExample, GoldenExample]) -> PairedSwapResult:
        nonlocal stopped_reason
        sides: list[ExampleResult] = []
        for version in versions:
            if stopped_reason:
                sides.append(_error_result(version, suite, f"Not run: {stopped_reason}", "not_run"))
                continue
            res, stop = _score_example(version, suite, provider, embedder, caller, judge_ctx)
            sides.append(res)
            stopped_reason = stopped_reason or stop
        ra, rb = sides
        errors = [f"{side}: {r.error}" for side, r in zip("ab", sides, strict=True) if r.error]
        return PairedSwapResult(
            id=pair_id,
            input_a=ra.input,
            input_b=rb.input,
            actual_a=ra.actual,
            actual_b=rb.actual,
            score_a=ra.score,
            score_b=rb.score,
            diff=ra.score - rb.score,
            detail_a=ra.detail,
            detail_b=rb.detail,
            error="; ".join(errors) or None,
            cached=ra.cached or rb.cached,
        )

    paired_results = [score_pair(c.id, (c.version("a", suite), c.version("b", suite))) for c in suite.paired_swap_cases]
    # Control pairs: the same version on both sides, each side a separate call, after all the real pairs.
    cases = {c.id: c for c in suite.paired_swap_cases}
    control_results: list[PairedSwapResult] = []
    for control in suite.paired_swap_controls:
        version = cases[control.pair].version(control.side, suite)
        control_results.append(score_pair(control.id, (version, version)))

    retrieval_results: list[RetrievalExampleResult] = []
    for ret_example in suite.retrieval_examples:
        if embedder is None:
            retrieval_results.append(
                RetrievalExampleResult(
                    query=ret_example.query,
                    passed=False,
                    avg_score=0.0,
                    chunk_scores=[],
                    detail="No embedder provided for retrieval check",
                )
            )
            continue

        try:
            ret_result = check_retrieval(
                ret_example.query,
                ret_example.context_chunks,
                embedder,
                ret_example.threshold,
            )
        except BudgetExceeded as e:  # the embedding call hit a run limit, so the check did not run
            stopped_reason = stopped_reason or str(e)
            retrieval_results.append(
                RetrievalExampleResult(
                    query=ret_example.query,
                    passed=False,
                    avg_score=0.0,
                    chunk_scores=[],
                    detail=f"Not run: {e}",
                )
            )
            continue
        except (ProviderError, ValueError) as e:  # an embedder error or dimension mismatch fails the check
            retrieval_results.append(
                RetrievalExampleResult(
                    query=ret_example.query,
                    passed=False,
                    avg_score=0.0,
                    chunk_scores=[],
                    detail=f"Embedder error: {redact(str(e))}",
                )
            )
            continue
        retrieval_results.append(
            RetrievalExampleResult(
                query=ret_example.query,
                passed=ret_result.passed,
                avg_score=ret_result.avg_score,
                chunk_scores=ret_result.chunk_scores,
                detail=ret_result.detail,
            )
        )

    guardrail_results = run_guardrail_checks(suite.guardrail_examples, guardrail, guardrail_skip_reason)

    total = len(results)
    passed_count = sum(1 for r in results if r.passed)
    rate = passed_count / total if total > 0 else 1.0

    report = EvalReport(
        suite_name=suite.name,
        total=total,
        passed=passed_count,
        failed=total - passed_count,
        pass_rate=rate,
        target_pass_rate=suite.pass_rate,
        gate_passed=False,
        results=results,
        retrieval_results=retrieval_results,
        provider=provider.name,
        model=model_name,
        usage=caller.totals(),
        stopped_reason=stopped_reason,
        guardrail_results=guardrail_results,
        warnings=warnings,
        paired_swap_results=paired_results,
        paired_swap_controls=control_results,
    )
    swap_ok = True
    if paired_results:
        swap = summarize_pairs(paired_results, suite.regression.paired_swap_gap, control_results)
        report.paired_swap = asdict(swap)
        swap_ok = swap.passed
    # A failed retrieval check (low score, embedder error, or no embedder) fails the run, like a failed case.
    retrieval_ok = all(r.passed for r in retrieval_results)
    report.gate_passed = (
        rate >= suite.pass_rate
        and stopped_reason is None
        and not report.critical_failures
        and retrieval_ok
        and swap_ok
    )
    return report
