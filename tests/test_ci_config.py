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


AGREEMENT = Path(__file__).resolve().parent.parent / ".github" / "workflows" / "agreement.yml"


def test_agreement_workflow_paired_swap_choice_is_manual_capped_and_off_by_default():
    wf = yaml.safe_load(AGREEMENT.read_text(encoding="utf-8"))
    triggers = wf[True]  # PyYAML reads the "on" key as True
    assert list(triggers) == ["workflow_dispatch"], "must stay manual only, never on pull requests"
    check = triggers["workflow_dispatch"]["inputs"]["check"]
    assert check["default"] == "agreement" and check["options"] == ["agreement", "paired-swap"]
    steps = {s.get("name"): s for s in wf["jobs"]["agreement"]["steps"]}
    assert steps["Score labelled cases with the Groq judge"]["if"] == "inputs.check != 'paired-swap'"
    swap = steps["Run the paired swap suite on Groq"]
    assert swap["if"] == "inputs.check == 'paired-swap'"
    assert "--max-calls 20" in swap["run"] and "--max-cost 0.05" in swap["run"] and "--no-cache" in swap["run"]
    assert "--model openai/gpt-oss-120b" in swap["run"], "pin the model so a rerun measures the same one"
    # The key is only ever tested for being empty; no other line of the step may touch it.
    key_lines = [line.strip() for line in swap["run"].splitlines() if "GROQ_API_KEY" in line]
    assert key_lines == ['if [ -z "$GROQ_API_KEY" ]; then', 'echo "::notice::GROQ_API_KEY is not set; skipping."']
