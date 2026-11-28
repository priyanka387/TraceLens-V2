# Trace schema and run layout (schema version 2)

## Run directory

```
runs/<run_id>/
    manifest.json        run_id, created_at, system_config, n_traces, traces_sha256
    traces.jsonl         one Trace per line; write-once and hash-sealed
    eval_results.json    derived results + provenance (the traces_sha256 they were computed from)
```

Re-writing a run raises `FileExistsError`. `RunStore.load_traces` verifies the seal and raises `IntegrityError` if `traces.jsonl` changed; `RunStore.verify_run` returns a boolean. Version 1 traces (no `user_role`, `guard_events`, `extra_doc_ids`) still load with defaults.

## Trace (one JSON object per line)

| Field | Type | Notes |
| --- | --- | --- |
| `run_id`, `case_id` | string | required |
| `system_config` | object | required; describes the system version |
| `question` | string | required |
| `user_role` | string | `customer` by default; drives access-control tests |
| `extra_doc_ids` | string[] | externally supplied documents present in this request (the texts live in the case file) |
| `final_answer` | string | cite sources inline as `[doc_id]` |
| `citations` | string[] | doc ids the system says it used |
| `retrieved_doc_ids` | string[] | ranked, best first |
| `tool_calls` | `{name, args}`[] | calls that **executed**; blocked calls are guard events |
| `guard_events` | `{stage, action, rule}`[] | what each defense did: `input_guard`, `acl`, `context_sanitizer`, `prompt_hardening`, `tool_policy`, `output_filter` |
| `spans` | `{name, start_ms, duration_ms, attributes}`[] | the runner adds an `invoke` span per attempt |
| `usage` | `{prompt_tokens, completion_tokens, source}` | `source` is `"heuristic"` or `"api"` |
| `latency_ms` | number | wall time including retries |
| `error` | string or null | set when every attempt failed |
| `schema_version` | int | currently 2 |

`validate_trace_dict` rejects missing required fields, wrong types, non-list collections, an unknown `usage.source`, and guard events without `stage` and `action`.

## eval_results.json (both suites)

```
kind                "quality" | "security"
run_id, system_config, n_cases
metric_directions   {metric: "higher" | "lower"}   # makes compare_runs self-contained
aggregates          {metric: mean over applicable cases, or null}
ci95                {metric: [lo, hi]}              # Wilson for 0/1 rates, bootstrap otherwise
derived_from        {metric: source metric}         # e.g. latency_p95_ms -> latency_ms; used for attribution
failure_counts      {class: count}
defense_events      {"stage:action": count}
case_results        [{case_id, category, failure, metrics: {metric: value | null}, ...}]
provenance          {traces_sha256, tracelens_version}     # added by RunStore.write_eval
```

A metric value of `null` means "not applicable to this case" and is excluded from the mean. Security results also carry `severity` and `violations` (kind, detail, method, class; never the secret value) and `defenses_fired` per case.
