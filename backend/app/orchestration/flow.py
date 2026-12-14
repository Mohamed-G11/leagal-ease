"""LegalEase pipeline orchestrated with Prefect (W5.3, validation criterion 5).

    preflight ─► check corpus ─► load embedder ─► parse each PDF (one task per file) ─► index ─► evaluate
        │ unchanged                     │ failed files: logged, skipped          │ MLflow run
        ▼                               ▼ too many failed: flow fails            ▼
     skipped                    failure table (artifact)              quality gate ─► register ─► promote
                                                                         │ below minimum: flow fails,
                                                                         ▼ nothing registered

Error handling, visible in the Prefect UI:
- retries with exponential backoff, ONLY on transient errors (network, Groq 429, DagsHub 5xx,
  model download): `retry_condition_fn=retry_if_transient`; a bad PDF or a bad config is not retried;
- timeouts on every task (`timeout_seconds`);
- a broken PDF fails its own task, the others continue; the run fails only if more than
  `max_failed_ratio` of the corpus failed;
- no registration if the evaluation fails or is below `min_recall_at_5`; no promotion if the new
  version regresses (promote.py rule).
Continuous training: the corpus fingerprint is compared with the last indexed one; a weekly
schedule (`serve`) re-runs the flow, which does nothing when the corpus did not change.

Run (from backend/, venv with requirements-mlops.txt, GROQ and DagsHub variables set):
    prefect server start                       # UI on http://127.0.0.1:4200 (other terminal)
    python -m app.orchestration.flow run --config ../experiments/E2_advanced_rag/fast.yaml
    python -m app.orchestration.flow serve --config ../experiments/E2_advanced_rag/fast.yaml
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from prefect import flow, get_run_logger, task, unmapped
from prefect.artifacts import create_markdown_artifact, create_table_artifact
from prefect.cache_policies import NO_CACHE
from prefect.tasks import exponential_backoff

from app.core.experiment_config import ExperimentConfig, load_config
from app.orchestration import steps


def retry_if_transient(task, task_run, state) -> bool:
    """Prefect calls this after a failure: retry only if the error is transient."""
    try:
        state.result()
    except Exception as exc:  # noqa: BLE001
        return steps.is_transient(exc)
    return False


# Factories, replaced in tests (heavy models, Qdrant client).
def make_embedder(cfg: ExperimentConfig):
    from app.retrieval.embedder import get_embedder

    return get_embedder(cfg.embedding)


def make_client(cfg: ExperimentConfig):
    from app.retrieval.store import get_client

    return get_client(cfg.qdrant)


def make_retriever(cfg: ExperimentConfig, embedder, client):
    from app.retrieval.hybrid import get_retriever

    return get_retriever(cfg, embedder=embedder, client=client)


# ------------------------------------------------------------------ tasks
@task(name="preflight", timeout_seconds=60, cache_policy=NO_CACHE)
def preflight(cfg: ExperimentConfig, config_path: Path, pdf_dir: Path, dataset: Path, generation: bool) -> None:
    steps.preflight(cfg, config_path, pdf_dir, dataset, generation)  # ConfigError: never retried


@task(name="check-corpus", timeout_seconds=300, cache_policy=NO_CACHE)
def check_corpus(pdf_dir: Path, state_file: Path, collection: str) -> tuple[bool, str]:
    return steps.corpus_changed(pdf_dir, state_file, collection)


@task(name="load-embedder", retries=3, retry_delay_seconds=exponential_backoff(backoff_factor=10),
      retry_condition_fn=retry_if_transient, timeout_seconds=1800, cache_policy=NO_CACHE)
def load_embedder(cfg: ExperimentConfig):
    return make_embedder(cfg)  # first run downloads BGE-M3 (~2.3 GB): network errors are retried


# No timeout here: mapped tasks run in worker threads, where Prefect cannot interrupt them
# (it only warns). Parsing one PDF takes about a second; the heavy steps below keep their timeouts.
@task(name="parse-document", task_run_name="parse-{pdf.name}", retries=1, retry_delay_seconds=2,
      retry_condition_fn=retry_if_transient, cache_policy=NO_CACHE)
def parse_document(pdf: Path, cfg: ExperimentConfig, embedder):
    return steps.parse_document(pdf, cfg, embedder.count_tokens)


@task(name="index-chunks", retries=2, retry_delay_seconds=exponential_backoff(backoff_factor=10),
      retry_condition_fn=retry_if_transient, timeout_seconds=3600, cache_policy=NO_CACHE)
def index(chunks, cfg: ExperimentConfig, embedder, client, recreate: bool) -> tuple[int, str]:
    from app.ingestion.temp_ingest import index_chunks

    return index_chunks(chunks, cfg, embedder, recreate=recreate, client=client)


@task(name="evaluate", retries=2, retry_delay_seconds=exponential_backoff(backoff_factor=30),
      retry_condition_fn=retry_if_transient, timeout_seconds=7200, cache_policy=NO_CACHE)
def evaluate(cfg: ExperimentConfig, config_path: Path, dataset: Path, generation: bool, retriever):
    return steps.evaluate(cfg, config_path, dataset, generation, retriever=retriever)


@task(name="quality-gate", timeout_seconds=60, cache_policy=NO_CACHE)
def quality_gate(metrics: dict, min_recall_at_5: float) -> None:
    steps.check_quality(metrics, min_recall_at_5)


@task(name="register", retries=3, retry_delay_seconds=exponential_backoff(backoff_factor=15),
      retry_condition_fn=retry_if_transient, timeout_seconds=900, cache_policy=NO_CACHE)
def register(cfg: ExperimentConfig, config_path: Path, metrics: dict, run_id: str) -> str:
    return steps.register(cfg, config_path, metrics, run_id)


@task(name="promote", retries=3, retry_delay_seconds=exponential_backoff(backoff_factor=15),
      retry_condition_fn=retry_if_transient, timeout_seconds=300, cache_policy=NO_CACHE)
def promote(version: str):
    from app.registry.promote import promote as promote_version

    return promote_version(version)


# ------------------------------------------------------------------ flow
@flow(name="legalease-rag-pipeline", log_prints=True)
def legalease_pipeline(
    config: str,
    pdf_dir: str = "../data/raw",
    dataset: str = "../data/evaluation/seed.jsonl",
    force: bool = False,
    recreate: bool = False,
    generation: bool = False,
    register_model: bool = True,
    promote_model: bool = True,
    max_failed_ratio: float = 0.2,
    min_recall_at_5: float = 0.5,
    state_file: str = "../data/.index_state.json",
) -> dict:
    log = get_run_logger()
    config_path, pdf_path, state_path = Path(config), Path(pdf_dir), Path(state_file)
    cfg = load_config(config_path)
    log.info("Config %s, collection %s", cfg.name, cfg.qdrant.collection)
    preflight(cfg, config_path, pdf_path, Path(dataset), generation)  # fails in seconds if a key is missing

    # 1. Continuous training trigger: nothing to do if the corpus did not change
    changed, fingerprint = check_corpus(pdf_path, state_path, cfg.qdrant.collection)
    if not changed and not force:
        log.info("Corpus unchanged since the last indexing: skipping (use force=True to re-run)")
        return {"status": "skipped", "reason": "corpus unchanged"}

    # 2. Parse every PDF in its own task: a broken file fails alone
    embedder = load_embedder(cfg)
    pdfs = sorted(pdf_path.glob("*.pdf"))
    futures = parse_document.map(pdfs, unmapped(cfg), unmapped(embedder))
    chunks, failures = [], []
    for pdf, future in zip(pdfs, futures, strict=True):
        future.wait()
        if future.state.is_completed():
            chunks.extend(future.result())
        else:
            error = future.result(raise_on_failure=False)
            failures.append({"file": pdf.name, "error": str(error)[:300]})
            log.warning("Skipped %s: %s", pdf.name, error)
    if failures:
        create_table_artifact(key="failed-documents", table=failures,
                              description="Documents skipped by the last run (not indexed)")
    steps.check_failure_ratio(len(pdfs) - len(failures), failures, max_failed_ratio)

    # 3. Index (one Qdrant client for the whole run: local mode allows a single client per folder,
    #    so it is always closed at the end, even when a later step fails)
    client = make_client(cfg)
    try:
        n_chunks, status = index(chunks, cfg, embedder, client, recreate)
        steps.save_state(state_path, {**steps.load_state(state_path), cfg.qdrant.collection: fingerprint})
        log.info("Indexed %d chunks (%s), %d document(s) skipped", n_chunks, status, len(failures))

        # 4. Evaluate, gate, register, promote
        retriever = make_retriever(cfg, embedder, client)
        metrics, run_id = evaluate(cfg, config_path, Path(dataset), generation, retriever)
        quality_gate(metrics, min_recall_at_5)  # raises -> run Failed, nothing registered
    finally:
        client.close()

    summary = {"status": "completed", "config": cfg.name, "documents": len(pdfs),
               "failed_documents": len(failures), "chunks": n_chunks, "mlflow_run_id": run_id,
               "recall_at_5": metrics.get("recall_at_5"), "mrr": metrics.get("mrr")}
    if register_model:
        version = register(cfg, config_path, metrics, run_id)
        summary["model_version"] = version
        if promote_model:
            decision = promote(version)
            summary["promoted"] = decision.promote
            summary["promotion_reasons"] = "; ".join(decision.reasons)

    create_markdown_artifact(
        key="pipeline-summary",
        markdown="| | |\n|---|---|\n" + "\n".join(f"| {k} | {v} |" for k, v in summary.items()),
        description=f"LegalEase pipeline run ({cfg.name})",
    )
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="LegalEase Prefect flow")
    p.add_argument("mode", choices=["run", "serve"])
    p.add_argument("--config", required=True)
    p.add_argument("--pdf-dir", default="../data/raw")
    p.add_argument("--dataset", default="../data/evaluation/seed.jsonl")
    p.add_argument("--force", action="store_true", help="run even if the corpus did not change")
    p.add_argument("--recreate", action="store_true", help="rebuild the collection from scratch")
    p.add_argument("--generation", action="store_true", help="also evaluate answers (Groq calls)")
    p.add_argument("--no-register", action="store_true")
    p.add_argument("--min-recall", type=float, default=0.5)
    p.add_argument("--cron", default=os.getenv("LEGALEASE_CRON", "0 3 * * 1"),
                   help="schedule for serve (default: Mondays 03:00)")
    a = p.parse_args()
    params = {"config": a.config, "pdf_dir": a.pdf_dir, "dataset": a.dataset, "force": a.force,
              "recreate": a.recreate, "generation": a.generation, "register_model": not a.no_register,
              "min_recall_at_5": a.min_recall}
    if a.mode == "run":
        print(legalease_pipeline(**params))
    else:  # long-running process: the schedule appears as a deployment in the UI
        legalease_pipeline.serve(name="weekly-reindex", cron=a.cron, parameters=params)


if __name__ == "__main__":
    main()
