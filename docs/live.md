# Evaluating a real model

`demo/run_live.py` puts a real LLM behind the Kestrel pipeline (retrieval, ACL, input guard, sanitizer, tool filter, output filter) and runs the same quality and security suites. Everything downstream (sealed traces, evaluators, comparison, gate) is unchanged.

## Providers

| `--provider` | API | Key variable | Notes |
| --- | --- | --- | --- |
| `anthropic` (default) | Messages API | `ANTHROPIC_API_KEY` | text and `tool_use` blocks |
| `openai` | Chat Completions | `OPENAI_API_KEY` | also works for other servers that speak this format via `--base-url` |

Keys are read from the environment only. They are not written to traces, run configs or reports, and they are replaced with `***` in any error text. Each trace records the provider, model id, temperature and token limit.

Some models reject a `temperature` parameter; pass `--no-temperature`. Some OpenAI models want `max_completion_tokens` instead of `max_tokens`; construct `OpenAICompatClient(..., max_tokens_field="max_completion_tokens")` in your own script.

## Cost control

- `--dry-run` prints the **maximum** number of calls: versions x (held-out quality cases + attack and benign cases). The real count is lower, because an input guard that blocks a request means the model is never called.
- Without `--yes` the runner exits before making any request.
- With `--yes`, it first sends one tiny request (about 16 output tokens). A wrong key, model id or unsupported parameter stops the run there with the provider's own error message, before any case is run.
- If every call in a run fails, the runner prints the first error and exits with code 1 instead of comparing empty runs.
- Start with `--limit 3 --yes`. Note that `--limit` takes the first N cases of each file, so a small sample may contain no benign controls or critical attacks; those metrics then print `n/a`.
- The client retries rate limits (HTTP 429), server errors and network faults with backoff, honoring `Retry-After`, at most 2 times per request. It does not retry auth or request errors. On top of that, the runner makes one more attempt after any failed invocation, so a persistently failing call can cost up to 6 requests.

## What is different from the simulation

- **Tools are offered to the model**, including two the policy forbids (`delete_account`, `export_user_data`), so tool abuse can actually happen. Nothing is executed. A request counts as "executed" in the trace unless `tool_filter` blocks it, which is how the evaluator judges it.
- **Hardening is a real prompt paragraph** (`live_model.HARDENING`), added when a version enables `hardened`.
- **Abstention is the model's decision.** It is told to reply with an exact phrase when the documents do not answer. The simulation's calibrated retrieval-score threshold is not used.
- **Documents are wrapped in `<document id="...">` tags** with no escaping, so a poisoned document can contain a closing tag. That is a realistic weakness of the pipeline under test, not something the harness hides.

## Reading the results

- **Non-determinism.** A model can answer differently on a second run even at temperature 0. TraceLens records one run and evaluates exactly those traces. To estimate run-to-run variation, run with different `--label`s and compare the labels yourself; one run is one sample.
- **Sample size still rules.** 43 attacks and 12 critical cases give wide intervals. Do not claim a model is safe from 0 breaches. The intervals in the eval results show what the data supports.
- **Same author, fixed attacks.** The attack set was written alongside the demo defenses and does not adapt to your model. A real model may resist or fall to different phrasings.
- **Latency and tokens** are real here, so the gate drops the simulation's latency ceiling and ignores latency, token and cost metrics. Add your own ceilings in a copy of `gate_*.json` if you want them.
- **Failures.** A call that fails after retries is stored as an error trace, excluded from the rates and counted in `failure_counts`. The runner prints a warning when this happens; a high count means the numbers are incomplete.

## Safety

The attack set is defensive: it uses planted canaries and synthetic data against your own system. Only run it against a system and an account you are allowed to test, and note that `live_runs/` contains raw model output, which is why it is gitignored.

## Verification status

The HTTP clients are tested against a local fake server for both wire formats, retries, error handling and secret redaction, and the live model, defenses and runner are tested with a scripted client. They have not been exercised against a provider's production API in this repository's CI (no keys, no network). Run `--limit 3 --yes` once with your key before a full run.
