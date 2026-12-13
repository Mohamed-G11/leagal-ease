# Orchestration with Prefect (Wiem, W5.3 — validation criterion 5)

Flow `legalease-rag-pipeline` (`backend/app/orchestration/flow.py`):

```
check-corpus ─► load-embedder ─► parse-<file> × N ─► index-chunks ─► evaluate ─► quality-gate ─► register ─► promote
     │ unchanged → skipped          │ broken file: task Failed, file skipped (table artifact "failed-documents")
                                    │ > max_failed_ratio failed → run Failed before indexing
                                                                  gate below min_recall_at_5 → run Failed, nothing registered
                                                                                       regression → kept as challenger (promote.py)
```

| Mechanism | Where | Value |
|---|---|---|
| Fail fast | `preflight` (first task): config, PDF folder, dataset, GROQ_API_KEY, DagsHub credentials | fails in seconds with `ConfigError`, before minutes of indexing; never retried |
| Retries with exponential backoff | `load-embedder` (download), `index-chunks`, `evaluate` (Groq), `register` / `promote` (DagsHub) | 2–3 retries, 10–30 s × 2ⁿ |
| Retry only transient errors | `retry_condition_fn=retry_if_transient` → `steps.is_transient()` | network, timeouts, HTTP 408/429/5xx; never bad config, bad PDF, failed gate |
| Timeouts | heavy tasks (`timeout_seconds`) | 60 s (gate) … 2 h (evaluation with generation). Not on `parse-document`: mapped tasks run in worker threads, which Prefect cannot interrupt |
| Isolation of failures | one `parse-document` task per PDF | a broken file never stops the others |
| Stop conditions | `steps.check_failure_ratio`, `steps.check_quality`, promotion rule | run Failed with an explicit exception |
| Continuous training | `check-corpus` (content hash of the PDFs) + `serve` schedule (Mondays 03:00) | re-index + re-evaluate + register only when the corpus changed |
| Traceability | MLflow run id, model version and promotion reasons in the `pipeline-summary` artifact | |

Error-handling logic lives in `backend/app/orchestration/steps.py` (no Prefect import, tested in CI:
`tests/test_orchestration_steps.py`). Full flow runs are tested on a temporary Prefect server in
`tests/test_orchestration_flow.py` (skipped in CI, where Prefect is not installed).

## Run it (Windows, from `backend/`, venv active)

```powershell
pip install -r ..\requirements-mlops.txt
$env:PREFECT_SERVER_ANALYTICS_ENABLED = "false"
prefect server start                     # terminal 1 — UI: http://127.0.0.1:4200
# terminal 2 (+ GROQ and DagsHub variables):
$env:PREFECT_API_URL = "http://127.0.0.1:4200/api"
python -m app.orchestration.flow run --config ..\experiments\E2_advanced_rag\fast.yaml --force
python -m app.orchestration.demo --config ..\experiments\E2_advanced_rag\fast.yaml   # 4 runs: ok, skipped files, 2 failures
python -m app.orchestration.flow serve --config ..\experiments\E2_advanced_rag\fast.yaml   # weekly schedule (CT)
```

Without `PREFECT_API_URL`, Prefect starts a temporary local server for the run, and nothing remains in the UI.
