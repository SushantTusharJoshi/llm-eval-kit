"""CI keeps its coverage floor: the test step fails when total coverage drops under 90%."""

from pathlib import Path

import yaml

CI = Path(__file__).resolve().parent.parent / ".github" / "workflows" / "ci.yml"


def test_ci_test_step_has_coverage_floor():
    steps = yaml.safe_load(CI.read_text(encoding="utf-8"))["jobs"]["test"]["steps"]
    pytest_runs = [s["run"] for s in steps if "pytest" in str(s.get("run", ""))]
    assert pytest_runs, "ci.yml test job has no pytest step"
    assert all("--cov=llm_eval_kit" in r and "--cov-fail-under=90" in r for r in pytest_runs)
