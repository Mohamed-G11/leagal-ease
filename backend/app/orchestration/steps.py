"""Building blocks of the LegalEase pipeline flow (W5.3), without any Prefect import.

The Prefect flow (flow.py) wraps these functions in tasks; keeping them plain makes them
testable in CI (Prefect is only in requirements-mlops.txt) and easy to read during the validation:
error handling is decided here, retries and timeouts are declared on the tasks.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from app.core.experiment_config import ExperimentConfig
from app.core.schemas import Chunk


class DocumentError(Exception):
    """A single PDF could not be turned into chunks (corrupted, empty, scanned without OCR)."""


class TooManyFailedDocuments(Exception):
    """Too large a share of the corpus failed: indexing would silently lose too much content."""


class ConfigError(Exception):
    """Something the run needs is missing (API key, file): fail in seconds, before any heavy work."""


class QualityGateError(Exception):
    """The evaluation ran but scores are below the absolute minimum: nothing is registered."""


# ------------------------------------------------------------------ preflight
def preflight(cfg: ExperimentConfig, config_path: Path, pdf_dir: Path, dataset: Path, generation: bool) -> None:
    """Check everything the run needs BEFORE loading models and indexing (minutes of work).
    A missing key would otherwise only show up at the evaluation step."""
    import os

    problems = []
    for label, path in (("config", config_path), ("PDF folder", pdf_dir), ("dataset", dataset)):
        if not path.exists():
            problems.append(f"{label} not found: {path}")
    needs_groq = generation or cfg.query_transform.enabled or cfg.agent.enabled
    if needs_groq and not os.getenv("GROQ_API_KEY"):
        problems.append("GROQ_API_KEY is not set (needed by query rewriting / generation)")
    if os.getenv("MLFLOW_TRACKING_URI", "").startswith("https://dagshub.com") and not (
            os.getenv("MLFLOW_TRACKING_USERNAME") and os.getenv("MLFLOW_TRACKING_PASSWORD")):
        problems.append("DagsHub tracking URI set but MLFLOW_TRACKING_USERNAME / PASSWORD missing")
    if problems:
        raise ConfigError("; ".join(problems))


# ------------------------------------------------------------------ continuous training trigger
def corpus_fingerprint(pdf_dir: Path) -> str:
    """Content hash of the corpus: changes when a PDF is added, removed or modified."""
    h = hashlib.sha256()
    for pdf in sorted(pdf_dir.glob("*.pdf")):
        h.update(pdf.name.encode())
        h.update(hashlib.sha256(pdf.read_bytes()).digest())
    return h.hexdigest()


def load_state(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def save_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2), encoding="utf-8")


def corpus_changed(pdf_dir: Path, state_file: Path, collection: str) -> tuple[bool, str]:
    """True if the corpus differs from the one last indexed into this collection."""
    fingerprint = corpus_fingerprint(pdf_dir)
    return load_state(state_file).get(collection) != fingerprint, fingerprint


# ------------------------------------------------------------------ ingestion
def parse_document(pdf: Path, cfg: ExperimentConfig, count_tokens) -> list[Chunk]:
    """One PDF -> chunks. Any problem becomes a DocumentError (logged and skipped by the flow)."""
    from app.ingestion.temp_ingest import pdf_to_chunks

    try:
        chunks = pdf_to_chunks(pdf, cfg, count_tokens)
    except Exception as exc:  # noqa: BLE001 - PyMuPDF raises various types on broken files
        raise DocumentError(f"{pdf.name}: unreadable PDF ({exc.__class__.__name__}: {exc})") from exc
    if not chunks:
        raise DocumentError(f"{pdf.name}: no extractable text (empty or scanned without OCR)")
    return chunks


def check_failure_ratio(n_ok: int, failures: list[dict], max_failed_ratio: float) -> None:
    total = n_ok + len(failures)
    if total == 0:
        raise TooManyFailedDocuments("no PDF in the corpus")
    if n_ok == 0 or len(failures) / total > max_failed_ratio:
        names = ", ".join(f["file"] for f in failures[:5])
        raise TooManyFailedDocuments(
            f"{len(failures)}/{total} documents failed (max {max_failed_ratio:.0%}): {names}")


# ------------------------------------------------------------------ retries
TRANSIENT_HTTP = {408, 409, 425, 429, 500, 502, 503, 504}


def is_transient(exc: BaseException) -> bool:
    """Worth retrying: network problems, rate limits (Groq 429), server errors (DagsHub 5xx),
    model download hiccups. Not worth retrying: bad config, bad data, a failed quality gate."""
    if isinstance(exc, (DocumentError, TooManyFailedDocuments, QualityGateError, ConfigError,
                        ValueError, KeyError, TypeError, FileNotFoundError)):
        return False
    if isinstance(exc, (ConnectionError, TimeoutError)):
        return True
    status = getattr(exc, "status_code", None) or getattr(getattr(exc, "response", None), "status_code", None)
    if isinstance(status, int):
        return status in TRANSIENT_HTTP
    name = type(exc).__name__.lower()
    text = str(exc).lower()
    return any(k in name for k in ("timeout", "connection", "ratelimit", "unavailable")) or any(
        k in text for k in ("too many 500", "rate limit", "timed out", "connection reset", "max retries"))


# ------------------------------------------------------------------ evaluation and registry
def check_quality(metrics: dict, min_recall_at_5: float) -> None:
    recall = metrics.get("recall_at_5")
    if recall is None or recall < min_recall_at_5:
        raise QualityGateError(f"recall_at_5={recall} below the minimum {min_recall_at_5}: not registered")


def evaluate(cfg: ExperimentConfig, config_path: Path, dataset: Path, generation: bool,
             retriever=None, pipeline=None) -> tuple[dict, str]:
    """Runs the usual evaluation (one MLflow run) and returns (metrics, run_id)."""
    import mlflow

    from app.evaluation.run_experiment import run

    metrics = run(cfg, config_path, dataset, None, reindex=False, generation=generation,
                  retriever=retriever, pipeline=pipeline)
    return metrics, mlflow.last_active_run().info.run_id


def register(cfg: ExperimentConfig, config_path: Path, metrics: dict, run_id: str) -> str:
    """Registers the pipeline inside the evaluation run, so the version is linked to its metrics."""
    import mlflow

    from app.registry.register import register_pipeline

    with mlflow.start_run(run_id=run_id):
        return register_pipeline(cfg, config_path, metrics)
