"""Upload a downloaded three-example RAGAS demo archive to DagsHub MLflow."""

import argparse
import hashlib
import json
import math
import os
import statistics
import sys
import tempfile
import zipfile
from pathlib import Path

METRICS = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")
FILES = ("results.json", "results.csv", "summary.csv", "comparison.png")
TRACKING_URI = "https://dagshub.com/Mohamed-G11/leagal-ease.mlflow"
EXPERIMENT = "LegalEase-RAGAS-Demo"


def prepare(archive, output):
    with zipfile.ZipFile(archive) as source:
        for name in FILES:
            if name not in source.namelist():
                raise ValueError(f"Missing required artifact: {name}")
            (output / name).write_bytes(source.read(name))
    rows = json.loads((output / "results.json").read_text(encoding="utf-8"))
    if not isinstance(rows, list) or len(rows) != 3 or len({r.get("id") for r in rows}) != 3:
        raise ValueError("The archive must contain three uniquely identified examples")
    dataset = []
    for row in rows:
        if not all(row.get(key) for key in ("id", "question", "reference", "contexts", "source")):
            raise ValueError("An example is missing dataset fields")
        dataset.append({k: row[k] for k in ("id", "question", "reference", "contexts", "source")})
        for metric in METRICS:
            value = row.get(metric)
            if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))
                                      or not math.isfinite(value)):
                raise ValueError(f"Invalid score for {row['id']}: {metric}")
    (output / "evaluation_dataset.json").write_text(json.dumps(dataset, indent=2, ensure_ascii=False), encoding="utf-8")
    return rows


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Downloaded ragas_small_demo.zip")
    parser.add_argument("--env-file", type=Path, help="Optional local file containing MLflow credentials")
    parser.add_argument("--evaluation-git-commit", help="Actual evaluated notebook revision, if recorded")
    parser.add_argument("--evaluation-duration-seconds", type=float, help="Actual elapsed time, if recorded")
    args = parser.parse_args()
    if args.evaluation_duration_seconds is not None and (not math.isfinite(args.evaluation_duration_seconds)
                                                         or args.evaluation_duration_seconds < 0):
        parser.error("Duration must be a nonnegative finite number")
    if args.env_file:
        from dotenv import dotenv_values

        values = dotenv_values(args.env_file)
        for key in ("MLFLOW_TRACKING_USERNAME", "MLFLOW_TRACKING_PASSWORD"):
            if values.get(key) and not os.environ.get(key):
                os.environ[key] = values[key]
    if not all(os.environ.get(k) for k in ("MLFLOW_TRACKING_USERNAME", "MLFLOW_TRACKING_PASSWORD")):
        raise SystemExit("DagsHub MLflow username and password are required in the environment or env file.")
    os.environ["MLFLOW_TRACKING_URI"] = TRACKING_URI
    os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
    from mlflow.tracking import MlflowClient

    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        rows = prepare(args.archive, folder)
        client = MlflowClient(tracking_uri=TRACKING_URI)
        experiment = client.get_experiment_by_name(EXPERIMENT)
        experiment_id = experiment.experiment_id if experiment else client.create_experiment(EXPERIMENT)
        run = client.create_run(experiment_id, tags={
            "mlflow.runName": "three-example-ragas-demo",
            "scope": "three-example technical demonstration; not E0/E1/E2",
            "archive_sha256": hashlib.sha256(args.archive.read_bytes()).hexdigest(),
        })
        run_id = run.info.run_id
        try:
            params = {"scope": "three_example_demo_not_e0_e1_e2", "examples": "3",
                      "generation_model": "openai/gpt-oss-20b", "judge_model": "openai/gpt-oss-20b",
                      "embedding_model": "sentence-transformers/all-MiniLM-L6-v2", "ragas_version": "0.4.4",
                      "model_config_provenance": "inferred_from_demo_notebook_not_recorded_in_archive",
                      "evaluation_git_commit": args.evaluation_git_commit or "not_recorded",
                      "evaluation_duration": "recorded" if args.evaluation_duration_seconds is not None
                      else "not_recorded"}
            for key, value in params.items():
                client.log_param(run_id, key, value)
            if args.evaluation_duration_seconds is not None:
                client.log_metric(run_id, "evaluation_duration_seconds", args.evaluation_duration_seconds)
            for metric in METRICS:
                values = [row[metric] for row in rows if row.get(metric) is not None]
                client.log_metric(run_id, f"{metric}_count", len(values))
                if values:
                    client.log_metric(run_id, f"{metric}_mean", statistics.mean(values))
                for row in rows:
                    if row.get(metric) is not None:
                        name = row["id"].lower().replace(" ", "_")
                        client.log_metric(run_id, f"{name}_{metric}", row[metric])
            for path in sorted(folder.iterdir()):
                client.log_artifact(run_id, str(path))
            client.set_terminated(run_id, "FINISHED")
            verified = client.get_run(run_id)
            uploaded = {item.path for item in client.list_artifacts(run_id)}
            expected = set(FILES) | {"evaluation_dataset.json"}
            if not expected <= uploaded:
                raise RuntimeError("Not all artifacts appeared in the remote run")
            for name in expected:
                downloaded = Path(client.download_artifacts(run_id, name))
                original_hash = hashlib.sha256((folder / name).read_bytes()).digest()
                if hashlib.sha256(downloaded.read_bytes()).digest() != original_hash:
                    raise RuntimeError(f"Remote artifact mismatch: {name}")
            for metric in METRICS:
                values = [row[metric] for row in rows if row.get(metric) is not None]
                if verified.data.metrics.get(f"{metric}_count") != len(values):
                    raise RuntimeError(f"Remote metric count mismatch: {metric}")
                if values and not math.isclose(verified.data.metrics[f"{metric}_mean"], statistics.mean(values)):
                    raise RuntimeError(f"Remote mean mismatch: {metric}")
                for row in rows:
                    if row.get(metric) is not None:
                        key = f"{row['id'].lower().replace(' ', '_')}_{metric}"
                        if not math.isclose(verified.data.metrics[key], row[metric]):
                            raise RuntimeError(f"Remote question metric mismatch: {key}")
            print(f"Experiment ID: {experiment_id}\nRun ID: {run_id}")
            print(f"Experiment URL: {TRACKING_URI}/#/experiments/{experiment_id}")
            print(f"Run URL: {TRACKING_URI}/#/experiments/{experiment_id}/runs/{run_id}")
            print("Verified remote metric values and artifact contents.")
        except Exception as exc:
            try:
                client.set_terminated(run_id, "FAILED")
            except Exception:
                pass
            response = getattr(exc, "response", None)
            print(f"Upload or verification failed; run ID: {run_id}; error: {type(exc).__name__}; "
                  f"HTTP status: {getattr(response, 'status_code', 'unavailable')}")
            raise SystemExit(1) from None


if __name__ == "__main__":
    main()
