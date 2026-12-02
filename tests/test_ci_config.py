"""CI keeps its coverage floor: the test step fails when total coverage drops under 90%."""

from pathlib import Path

import yaml

CI = Path(__file__).resolve().parent.parent / ".github" / "workflows" / "ci.yml"


def test_ci_test_step_has_coverage_floor():
    steps = yaml.safe_load(CI.read_text(encoding="utf-8"))["jobs"]["test"]["steps"]
    pytest_runs = [s["run"] for s in steps if "pytest" in str(s.get("run", ""))]
    assert pytest_runs, "ci.yml test job has no pytest step"
    assert all("--cov=llm_eval_kit" in r and "--cov-fail-under=90" in r for r in pytest_runs)


EXAMPLE = Path(__file__).resolve().parent.parent / "examples" / "github-workflow.yml"


def test_example_workflow_pins_every_action_by_sha_with_version_comment():
    import re

    uses = [line.strip() for line in EXAMPLE.read_text(encoding="utf-8").splitlines()
            if line.strip().startswith(("uses:", "- uses:"))]
    assert uses, "example workflow has no uses: lines"
    for line in uses:
        assert re.search(r"uses: [\w.-]+/[\w.-]+@[0-9a-f]{40} # \S+", line), line
