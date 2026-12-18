"""Summarize checkpoints and optionally log their aggregate metrics to MLflow."""
import argparse
import json
import logging
import os
import statistics
from pathlib import Path


def summarize(folder):
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in folder.glob("*.json")
            if p.name != "manifest.json"]
    scores = {}
    for metric in ("faithfulness", "answer_relevancy", "context_precision", "context_recall"):
        values = [r.get("scores", {}).get(metric) for r in rows]
        values = [v for v in values if v is not None]
        if values:
            scores[metric] = statistics.mean(values)
        scores[f"{metric}_count"] = len(values)
    scores["questions_checkpointed"] = len(rows)
    scores["questions_excluded"] = sum("excluded_reason" in r for r in rows)
    latencies = [r["latency_ms"] for r in rows if "latency_ms" in r]
    if latencies:
        scores["latency_mean_ms"] = statistics.mean(latencies)
    for name in ("retrieval_ms", "generation_ms"):
        values = [r[name] for r in rows if name in r]
        if values:
            scores[f"{name}_mean"] = statistics.mean(values)
    total = manifest.get("subset_size", 0)
    if total:
        done = sum("excluded_reason" in r or all(r.get("scores", {}).get(k) is not None
                   for k in ("faithfulness", "answer_relevancy", "context_precision", "context_recall")) for r in rows)
        scores["completion_rate"] = done / total
    return manifest, scores


def main():
    # DagsHub client failures can include request details; use sanitized errors below.
    logging.disable(logging.CRITICAL)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--log-mlflow", action="store_true")
    parser.add_argument("--experiment", default="legalease-rag",
                        help="Name of an existing MLflow experiment")
    args = parser.parse_args()
    manifest, metrics = summarize(args.folder)
    print(json.dumps(metrics, indent=2))
    if args.log_mlflow:
        uri = os.environ.get("MLFLOW_TRACKING_URI", "")
        if not uri.startswith("https://dagshub.com/"):
            parser.error("Set MLFLOW_TRACKING_URI to your DagsHub tracking URI")
        import mlflow

        try:
            mlflow.set_tracking_uri(uri)
            experiment = mlflow.tracking.MlflowClient().get_experiment_by_name(args.experiment)
            if experiment is None or experiment.lifecycle_stage != "active":
                raise ValueError("Experiment does not exist or is archived")
            with mlflow.start_run(experiment_id=experiment.experiment_id,
                                  run_name="hend-ragas-checkpoint"):
                mlflow.log_params(manifest)
                mlflow.log_metrics(metrics)
                mlflow.log_artifact(str(args.folder / "manifest.json"))
        except Exception:
            raise SystemExit("MLflow logging failed; check DagsHub access and credentials.") from None


if __name__ == "__main__":
    main()
