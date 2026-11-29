# Claims audit, 2026-11-29

Scope: README.md, docs/architecture.md, docs/cloudwatch.md, docs/cards/*.md and infra/aws/README.md, read against `main` at
`d126d36` (this repo has no SECURITY.md). Verdicts: true means the evidence column shows the file:line, test name or CI
run that backs it; false means the code says otherwise; outdated means it was true once and the code or data has moved
on; unverifiable means nothing in the repo or its CI can prove it. Run locally on Python 3.13 in a fresh venv:
`pip install -e ".[dev,bedrock]"`, `pytest` (231 passed, 2 live tests deselected), `ruff check src/ tests/` (clean),
both Quick start commands (exit 0 and exit 1 as documented), the Python API snippet, `python -m llm_eval_kit.agreement
--help`, and every suite in `examples/` with `--mock`. No live model calls were made; live claims are checked against
the CI run logs and the agreement run artifact.

Claims checked: 122. True: 106. Fixed (false or outdated): 12. Removed or softened (unverifiable): 2. Unverifiable but
kept as written, because they are owner-stated or a cited external source: 2.

| # | Where | Claim | Verdict | Evidence | Action |
|---|---|---|---|---|---|
| 1 | README intro | Strict gate for critical cases, tolerance for quality | true | regression.py:84-117 | none |
| 2 | README intro | Providers: mock, Groq and OpenAI-compatible over httpx, Bedrock Converse via optional boto3 | true | providers/factory.py:9-44, pyproject.toml `bedrock` extra | none |
| 3 | README intro | LLM judge with its own model, rubric, schema-validated JSON | true | comparators/judge.py:30-76, config.py:85-95 | none |
| 4 | README intro | File cache, per-case tokens, latency, cost, spend cap | true | cache.py:56-81, report.py:24-28, reliability.py:58-84 | none |
| 5 | README intro | Composite action that can assume an AWS role with OIDC | true | action.yml:54-65 | none |
| 6 | README status | Unit tests, lint, action smoke pass on main (CI run 46031868449) | outdated | run was green but predates later merges; latest main CI run 46215858748 is green | fixed: cites 46215858748 |
| 7 | README status | Groq live smoke test passes (run 46037535775) | outdated | still green, but newer main run 46215858735 also covers the drift suite (4/4) | fixed: cites 46215858735 |
| 8 | README status | Bedrock Converse provider is stub-tested only | true | tests/test_providers.py:162-230; `bedrock` job skipped in run 46215858735 | none |
| 9 | README status | Bedrock Guardrails suite is stub-tested only | true | tests/test_agreement_guardrails.py; guardrails run 46160295999 skipped | none |
| 10 | README status | Judge agreement 90%, kappa 0.79 on 20 labelled cases, run 46142276883 | true | run log line "Agreement: 90.0% on 20/20 labeled rows, Cohen's kappa 0.79, judge errors 0" | none |
| 11 | README diagram | CLI exit codes 0 / 1 / 3 | true | cli.py:29, 216-226 | none |
| 12 | README diagram | Loader uses yaml.safe_load or JSON | true | loader.py:25-30 | none |
| 13 | README diagram | Suite schema has a regex length cap | true | config.py:13, 31-32 | none |
| 14 | README diagram | Model call order: cache, budget, call, price | true | calls.py:74-97 | none |
| 15 | README diagram | Run limits --max-cost, --max-calls, --max-run-tokens | true | cli.py:82-85 | none |
| 16 | README and architecture diagrams | Retry box: timeout and capped exponential backoff | outdated | Retry-After support added: reliability.py:16, 38-42 | fixed: box names Retry-After up to 60 s |
| 17 | README diagram | Regex validator has a 1 s timeout | true | validators/structural.py:15, 99-102 | none (also added to the architecture.md box) |
| 18 | README diagram | Guardrail checks skipped without BEDROCK_GUARDRAIL_ID / _VERSION | true | guardrails.py:59-64 | none |
| 19 | README diagram | --upload-s3 never changes the exit code | true | cli.py:207-214 | none |
| 20 | README diagram | ci.yml: push to main and PRs, ruff and pytest with coverage on 3.10, 3.11, 3.12, action-smoke | true | ci.yml:3-53 | none |
| 21 | README and architecture diagrams | live.yml runs on push to main and manual only | outdated | live.yml:15-16 adds a nightly 06:30 UTC schedule and a drift-report job | fixed: box lists nightly, drift suite and drift-report |
| 22 | README diagram | guardrails.yml nightly and manual, only if AWS_ROLE_ARN and BEDROCK_GUARDRAIL_ID are set | true | guardrails.yml:5-15 | none |
| 23 | README quick start | Install from GitHub with pip, Bedrock extra available | true | pyproject.toml build and extras; `pip install -e` ran locally; action.yml:71 installs the same package | none (remote fetch not run) |
| 24 | README quick start | Not on PyPI yet | true | no publish workflow in .github/workflows/ | none |
| 25 | README quick start | `--mock examples/regression_suite.yaml --baseline ...` exits 0 | true | run locally: exit 0 | none |
| 26 | README quick start | `--mock examples/basic_suite.yaml -v` exits 1, "Paris" never matches | true | run locally: exit 1, Paris case fails | none |
| 27 | README quick start | Exit code meanings 0, 1, 3 | true | cli.py:3-4; `test_tiny_max_cost_exits_3` | none |
| 28 | README quick start | Python API snippet works and to_json is redacted | true | ran locally; report.py:69-76 | none |
| 29 | README providers | Groq: GROQ_API_KEY, base URL, GROQ_MODEL or openai/gpt-oss-120b, reasoning_effort low only for gpt-oss | true | openai_compat.py:18-19, 82-83, 115-117, 162-172 | none |
| 30 | README providers | OpenAI-compatible: OPENAI_API_KEY, --base-url or OPENAI_BASE_URL, --model or OPENAI_MODEL | true | providers/factory.py:29-40, openai_compat.py:50, 60-62 | none |
| 31 | README providers | Bedrock: [bedrock] extra, --model or BEDROCK_MODEL_ID, --region or AWS_REGION | true | providers/bedrock.py:18-19, 51-55 | none |
| 32 | README providers | Both return a Completion with API token counts | true | openai_compat.py:130-138, bedrock.py:93-101 | none |
| 33 | README providers | Tests use httpx mock transport, a fake Bedrock client and botocore Stubber | true | tests/test_providers.py:1, 47, 162, 222-227 | none |
| 34 | README providers | Groq live smoke: one completion with token counts, then a priced one-case suite | true | tests/live/test_live_providers.py:28-41 | none |
| 35 | README providers | bedrock live job skipped because the AWS account cannot call Bedrock | true | job skipped (live.yml:92, run 46215858735); account reason is owner-stated | none |
| 36 | README providers | Kit does not assert any Bedrock model ID is available | true | pricing.py:7-11, bedrock.py:51-53 | none |
| 37 | README providers | --timeout default 60 s | true | cli.py:86 | none |
| 38 | README providers | Retryable: 429, 408, 409, 500, 502, 503, 504, timeouts, network errors | true | openai_compat.py:20, 143-155 | none |
| 39 | README providers | --retries default 2 | false | cli.py:87 default is 4 (2 is only the library default, reliability.py:22) | fixed: says default 4 from the CLI, backoff 0.5 s doubling capped at 8 s |
| 40 | README providers | (missing) Retry-After honoured | outdated | openai_compat.py:23-29, 154; reliability.py:16, 40-42; tests/test_retry_after.py | fixed: sentence added |
| 41 | README providers | Bedrock uses botocore standard retry mode | true | providers/bedrock.py:29-33 | none |
| 42 | README providers | Temperature 0 lowers variance but is not a guarantee | true | general caveat, config.py:117-118 | none |
| 43 | README providers | Completion and LLMProvider interface as shown | true | providers/base.py:20-77 | none |
| 44 | README providers | Old generate-only providers still work through default complete() | true | providers/base.py:54-77 | none |
| 45 | README monitoring | live.yml runs nightly at 06:30 UTC | true | live.yml:16 | none |
| 46 | README monitoring | groq job runs the smoke test and a four-case suite against its baseline with zero tolerance | true | live.yml:43-59; examples/drift/groq_drift.yaml (4 cases, drops 0.0); run 46215858735 4/4 | none |
| 47 | README monitoring | drift-report opens one "drift" issue titled "Provider drift detected" or comments on the open one | true | live.yml:133, 149-168 | none |
| 48 | README monitoring | A later clean run comments; closing left to a person | true | live.yml:169-179 | none |
| 49 | README monitoring | drift-report is the only job with issues: write | true | live.yml:122-123; no other workflow grants it | none |
| 50 | README monitoring | Both jobs write a run summary | true | live.yml:60-79, 180-194 | none |
| 51 | README monitoring | bedrock job skipped with a notice while AWS_ROLE_ARN is unset | true | live.yml:92, 146-148 | none |
| 52 | README monitoring | GitHub runs schedules from main only and pauses them after 60 days | unverifiable | GitHub platform behaviour, not provable from the repo | softened: default branch, may start late, may disable in a public repo after 60 days |
| 53 | README gates | YAML excerpt of examples/regression_suite.yaml | outdated | file's regex also has `BEGIN PRIVATE KEY` | fixed: excerpt matches the file |
| 54 | README gates | --update-baseline, --tolerance-pass-rate, --tolerance-score flags | true | cli.py:65-69, 126-133 | none |
| 55 | README gates | A failing critical case exits 1 whatever the baseline says | true | regression.py:85, 101-102; `TestCLIExitCodes` | none |
| 56 | README gates | Removing a critical baseline case fails | true | regression.py:87, 103-104 | none |
| 57 | README gates | Non-critical pass rate and mean score on shared cases may drop by the tolerance; inside it exits 0 | true | regression.py:92-113; `TestCLIExitCodes` | none |
| 58 | README gates | Errors count as failures, never passes | true | runner.py:15-29, 81-104, 115 | none |
| 59 | README gates | Baseline is a small sorted JSON | true | regression.py:40-58 | none |
| 60 | README gates | --update-baseline refuses while a critical case fails | true | cli.py:219-222 | none |
| 61 | README gates | guardrail_examples: source INPUT or OUTPUT, expect intervened or none | true | config.py:98-104 | none |
| 62 | README gates | Guardrail checks always critical, skipped without both env vars | true | guardrails.py:28, 63-64; report.py:66 | none |
| 63 | README gates | Guardrails unverified, stub-tested only | true | tests/test_agreement_guardrails.py; run 46160295999 skipped | none |
| 64 | README judge | judge: block fields and defaults (temperature 0, max_tokens 1024, pass_threshold 0.7) | true | config.py:85-95 | none |
| 65 | README judge | Strict schema rejects string score, bool, out of range, missing or empty reason, extra keys, prose | true | comparators/judge.py:30-36, 55-76; `test_malformed_raises` (12 cases) | none |
| 66 | README judge | Candidate wrapped in <candidate> tags and declared data | true | comparators/judge.py:22-49 | none |
| 67 | README judge | Report warns when judge is the model under test | true | runner.py:58-60; tests/test_judge.py:160 | none |
| 68 | README judge | Judge calls share the cache (rubric in key) and run limits | true | comparators/judge.py:97-106 | none |
| 69 | README judge | labels.csv has 20 cases with an empty human_label column | outdated | all 20 rows labelled 1 or 0 | fixed: says each row has a label, 1/0 or pass/fail accepted |
| 70 | README judge | agreement command prints percent agreement and Cohen's kappa | true | agreement.py:149-153; `--help` ran | none |
| 71 | README judge | 90.0% on 20 of 20, kappa 0.79, no judge errors | true | run 46142276883 artifact agreement.json | none |
| 72 | README judge | Disagreements are ag-19 and ag-20, both JSON cases | true | agreement.json `disagreements`; labels.csv rows 20-21 | none |
| 73 | README cache | Cache key is SHA-256 of provider, model, settings, prompt, system, rubric, context | true | cache.py:37-51; calls.py:76; openai_compat.py:85-92; bedrock.py:61-62 | none |
| 74 | README cache | Changing any part misses | true | `test_changing_any_part_misses` | none |
| 75 | README cache | One JSON file per key under --cache-dir, default .llm-eval-cache or LLM_EVAL_CACHE_DIR; --no-cache | true | cli.py:74-80; cache.py:20, 60-61 | none |
| 76 | README cache | All-mock runs are never cached | true | cli.py:164-166 | none |
| 77 | README cache | Per-case tokens, latency, cost, cached plus totals; cached kept out of live totals | true | report.py:24-28; calls.py:101-131 | none |
| 78 | README cache | Price table values, checked 2026-11-27 | true | pricing.py:17, 27-32 (vendor prices themselves are dated external data) | none |
| 79 | README cache | Other models or regions report null | true | pricing.py:42-51, 71-72; `test_unknown_is_none` | none |
| 80 | README cache | --max-cost stops, marks not_run, exits 3 | true | runner.py:81-83; cli.py:216-217; `test_tiny_max_cost_exits_3` | none |
| 81 | README cache | Check runs before each call, overshoot at most one call | true | reliability.py:58-78; calls.py:87 | none |
| 82 | README cache | No price means a warning that the cap cannot be enforced | true | cli.py:168-175 | none |
| 83 | README action | Workflow example uses real action inputs | true | action.yml:7-46 | none |
| 84 | README action | Inputs list | true | action.yml:7-46 | none |
| 85 | README action | aws-role-arn runs configure-aws-credentials with OIDC | true | action.yml:60-65 | none |
| 86 | README action | examples/github-workflow.yml has Groq and Bedrock jobs | true | examples/github-workflow.yml:13, 36 | none |
| 87 | README action | CI runs the action from its own checkout with mock on every PR | true | ci.yml:38-53 | none |
| 88 | README action | infra/aws: nothing is created for you | true | only JSON templates and a README in infra/aws/ | none |
| 89 | README security | yaml.safe_load only; !!python/object rejected | true | loader.py:27; tests/test_security.py:86 | none |
| 90 | README security | Regex 500 chars, compiled at load, 100,000 char output cap, regex module 1 s timeout, (a+)+$ fails with "regex timed out after 1 s", inverted or not | true | config.py:13-37; validators/structural.py:14-15, 92-102; tests/test_security.py:108-114 | none |
| 91 | README security | Redaction masks env vars named like KEY, TOKEN, SECRET, PASSWORD | outdated | security.py:14-15 also matches PASSWD, CREDENTIAL, SESSION and skips values under 8 chars | fixed: full list and length rule |
| 92 | README security | Reports, summaries, cache files, S3 uploads, error messages are redacted | true | report.py:73, 130; cache.py:76; s3upload.py:55; cli.py:104, 123 | none |
| 93 | README security | Fake-key test `test_report_and_cli_output_have_no_key` | true | tests/test_security.py:41 | none |
| 94 | README security | Provider repr never includes the key | true | tests/test_providers.py:147 | none |
| 95 | README security | Actions pinned by SHA, contents: read default, id-token only on the role job | true | all four workflows; action.yml:56, 62 | none |
| 96 | README security | Live tests never run on pull requests | true | live.yml:11-17 | none |
| 97 | README security | Judge prompt injection still possible; measure agreement | true | caveat; agreement measured (row 71) | none |
| 98 | README security | --upload-s3 key prefix/<suite>/<timestamp>-<sha>.json, skipped without boto3 or credentials | true | s3upload.py:24-50 | none |
| 99 | README reference | Comparator table (exact, numeric, cosine with mock embedder only from CLI, judge) | true | comparators/__init__.py:18-41; cli.py:162 | none |
| 100 | README reference | Validator table (json, json_keys, length, regex) | true | validators/__init__.py:13-16; config.py:16-24 | none |
| 101 | README reference | Dev commands; pytest deselects live tests | true | pyproject.toml:61-66; ran: 231 passed, 2 deselected; ruff clean | none |
| 102 | README code map | Each mapped function has What it does / Catch it / Card header and STEP markers | true | 8 `# Card:` headers in src/ | none |
| 103 | README code map | Function names in the table exist | true | regression.py:75, judge.py:55, agreement.py:68, calls.py:58, cache.py:26, reliability.py:19, pricing.py:57, security.py:29 | none |
| 104 | README about | Certifications, SHAP merged fix, open PRs to SHAP and the Claude Agent SDK | true | owner records; GitHub PR search (shap/shap merged 2026-09-01, open PRs in shap/shap and anthropics/claude-agent-sdk-python) | none |
| 105 | README about | MS, part-time role, portfolio link | unverifiable | owner-stated, not provable from the repo | none (personal facts kept) |
| 106 | README about | Every claim in this README links to code, a test, a benchmark, a CI run or a deployment | unverifiable | personal lines have no such link | softened: "Every technical claim" |
| 107 | architecture.md notes | Runner and judge share ModelCaller; budget before each live call; hits skip it | true | calls.py:74-93; judge.py:97 | none |
| 108 | architecture.md notes | Embedder passed only for mock, so cosine and retrieval need mock | true | cli.py:162; comparators/__init__.py:30-33; runner.py:143-153 | none |
| 109 | architecture.md notes | Bedrock uses botocore standard retries, not call_with_retries | true | providers/bedrock.py:29-33, 84-87 | none |
| 110 | architecture.md notes | id-token: write only on bedrock and guardrails jobs; else contents: read | true | live.yml:95-97; guardrails.yml:18-20 | none (added the drift-report issues: write grant for completeness) |
| 111 | cloudwatch.md | Kit writes no custom metrics | true | no CloudWatch calls in src/ | none |
| 112 | cloudwatch.md | AWS/Bedrock metric names, units and ModelId note | unverifiable | external AWS doc, cited and dated 2026-11-27 | none (kept as cited external fact) |
| 113 | infra/aws/README | Policy: InvokeModel on listed ARNs, ApplyGuardrail on one guardrail, PutObject under one prefix | true | infra/aws/permissions-policy.json | none |
| 114 | infra/aws/README | Trust policy: audience sts.amazonaws.com, sub main branch only | true | infra/aws/github-oidc-trust-policy.json | none |
| 115 | infra/aws/README | Jobs skip when variables are unset | true | live.yml:92; guardrails.yml:15; agreement.yml:30-33 | none |
| 116 | cards/cache-key | Tests and slips (provider settings in key, rubric in key, sorted keys, redacted cache text, version bump, corrupt is a miss) | true | `TestCacheKey`; cache.py:19, 49, 63-70, 76; `test_settings_dict_order_does_not_matter` | none |
| 117 | cards/cost-estimate | Tests, us-east-1 only, prefix strip, PRICES_CHECKED_ON in every report | true | `TestPricing`, `TestReportUsage`; pricing.py:34-39; report.py:72 | none |
| 118 | cards/judge-agreement | Sheet has empty human_label; status pending, no number claimed | outdated | labels filled; measured in run 46142276883 | fixed: sheet and status lines |
| 119 | cards/llm-judge | 12 malformed replies all rejected; judge settings do not leak | true | `test_malformed_raises` (12 params); `test_judge_uses_its_own_settings_and_sees_rubric` | none |
| 120 | cards/model-call | Tests named, cache hits skip budget, not_run and exit 3 | true | `TestModelCaller`, `test_tiny_spend_cap_stops_run_cleanly`, `test_tiny_max_cost_exits_3`; calls.py:75-85 | none |
| 121 | cards/redact-secrets | Env names KEY, TOKEN, SECRET, PASSWORD; 8-char minimum; _post masks its key | outdated (name list) | security.py:14-15; openai_compat.py:149 | fixed: full name list in the flowchart |
| 122 | cards/retry-backoff | Flowchart wait rule; twist "Honour Retry-After" still to do | outdated | Retry-After is implemented: reliability.py:38-42; tests/test_retry_after.py | fixed: flowchart, slip and twist updated; regression-gate card checked true (`TestCLIExitCodes`, regression.py:105 epsilon) |
