"""Resumable, per-question evaluation of the Sprint 4 team pipeline."""

import argparse
import hashlib
import json
import logging
import os
import re
import time
import sys
from pathlib import Path

from dotenv import load_dotenv

from app.core.experiment_config import get_groq_key, load_config
from app.evaluation.sprint4_recovered import METRICS, score, use_encoder
from app.pipeline import RAGPipeline
from app.retrieval.sprint4_chroma import CORPUS


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def redact_logging(secrets):
    """Remove credentials from library log messages and exception details."""
    secrets = tuple(value for value in secrets if value and len(value) >= 8)
    previous = logging.getLogRecordFactory()

    def factory(*args, **kwargs):
        record = previous(*args, **kwargs)
        message = record.getMessage()
        for secret in secrets:
            message = message.replace(secret, "[REDACTED]")
        if record.exc_info:
            message += " (exception: " + record.exc_info[0].__name__ + ")"
            record.exc_info = None
            record.exc_text = None
        record.msg, record.args = message, ()
        return record

    logging.setLogRecordFactory(factory)


def retry_delay(exc, attempt, delay):
    response = getattr(exc, "response", None)
    retry_after = response.headers.get("retry-after", "") if response is not None else ""
    seconds = float(retry_after) if retry_after.replace(".", "", 1).isdigit() else 0
    match = re.search(r"try again in\s+((?:\d+(?:\.\d+)?(?:ms|h|m|s))+)", str(exc), re.IGNORECASE)
    if match:
        factors = {"h": 3600, "m": 60, "s": 1, "ms": 0.001}
        seconds = max(
            seconds,
            sum(
                float(n) * factors[unit.lower()]
                for n, unit in re.findall(r"(\d+(?:\.\d+)?)(ms|h|m|s)", match.group(1), re.IGNORECASE)
            ),
        )
    return max(seconds, min(delay * 2 ** min(attempt, 6), 300))


def retry(call, attempts=8, delay=5):
    attempt = 0
    while True:
        try:
            return call()
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            if (
                status not in (408, 409, 429, 500, 502, 503, 504)
                and not isinstance(exc, (ConnectionError, TimeoutError))
                and type(exc).__name__ not in ("APIConnectionError", "APITimeoutError")
            ):
                raise
            if status == 429 and "request too large" in str(exc).casefold():
                raise
            if status != 429 and attempt + 1 >= attempts:
                raise
            seconds = retry_delay(exc, attempt, delay)
            print(f"Transient error {type(exc).__name__}; retrying in {seconds:.0f}s", flush=True)
            time.sleep(seconds)
            attempt += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--judge", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--env-file", type=Path, default=Path(__file__).resolve().parents[3] / ".env")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--delay", type=float, default=3)
    args = parser.parse_args()
    load_dotenv(args.env_file, override=False)
    redact_logging([os.getenv(name) for name in ("GROQ_API_KEY", "SECRET_KEY", "DATABASE_URL")])
    get_groq_key()
    cfg = load_config(args.config)
    if cfg.name != "sprint4_chroma" or cfg.llm.model == args.judge:
        parser.error("Use sprint4_chroma and distinct generator and judge")
    rows = [json.loads(line) for line in args.dataset.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit is not None:
        if args.limit < 1:
            parser.error("limit must be positive")
        rows = rows[: args.limit]
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "dataset_sha256": digest(args.dataset),
        "corpus_sha256": digest(CORPUS),
        "config_sha256": digest(args.config),
        "judge": args.judge,
        "judge_max_tokens": 2500 if args.judge == "openai/gpt-oss-20b" else 900,
        "judge_reasoning_effort": "low" if args.judge == "openai/gpt-oss-20b" else "none",
        "generator": cfg.llm.model,
        "count": len(rows),
    }
    manifest_path = args.output / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
        raise ValueError("Checkpoint manifest differs; choose another output directory")
    save(manifest_path, manifest)
    pipeline = RAGPipeline(cfg)
    use_encoder(pipeline.retriever.encoder)
    for i, row in enumerate(rows, 1):
        path = args.output / (row["id"] + ".json")
        record = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"id": row["id"]}
        if "sample" not in record:

            def predict(row=row):
                retrieval = pipeline._retrieve(row["question"], None, [])
                answer = pipeline.generator.generate(row["question"], retrieval.chunks, lang=retrieval.lang, history=[])
                return retrieval, answer

            retrieval, answer = retry(predict)
            record["sample"] = {
                "id": row["id"],
                "language": row["language"],
                "answerable": row["answerable"],
                "user_input": row["question"],
                "response": answer.answer,
                "retrieved_contexts": [x.chunk.text for x in retrieval.chunks],
                "reference": row["reference_answer"],
            }
            record["answer"] = answer.model_dump(mode="json")
            record["retrieved_chunks"] = [x.model_dump(mode="json") for x in retrieval.chunks]
            record["reference_sources"] = row["sources"]
            save(path, record)
            time.sleep(args.delay)
        sample = record["sample"]
        if sample["answerable"] and sample["retrieved_contexts"]:
            current = record.setdefault("scores", {})
            for metric in METRICS:
                for attempt in range(4):
                    if current.get(metric) is not None:
                        break
                    try:
                        values = retry(lambda sample=sample, metric=metric: score([sample], args.judge, [metric])).get(
                            row["id"], {}
                        )
                    except Exception as exc:
                        if getattr(exc, "status_code", None) in (400, 401, 403, 404, 429):
                            raise
                        record.setdefault("metric_errors", {})[metric] = type(exc).__name__
                        save(path, record)
                        print(f"Metric {metric} failed for {row['id']}: {type(exc).__name__}", flush=True)
                        break
                    current.update({k: v for k, v in values.items() if v is not None})
                    if current.get(metric) is not None:
                        record.get("metric_errors", {}).pop(metric, None)
                    save(path, record)
                    time.sleep(args.delay if current.get(metric) is not None else min(30 * (attempt + 1), 120))
            if any(record["scores"].get(metric) is None for metric in METRICS):
                print(f"Incomplete metrics for {row['id']}; resume to retry", flush=True)
        else:
            record["scores"] = {}
            save(path, record)
        print(f"{i}/{len(rows)} {row['id']} saved", flush=True)
    records = [json.loads((args.output / (row["id"] + ".json")).read_text(encoding="utf-8")) for row in rows]
    summary = {"total": len(records), "metrics": {}, "failed_cases": []}
    for metric in METRICS:
        vals = [r["scores"].get(metric) for r in records if r.get("scores", {}).get(metric) is not None]
        summary["metrics"][metric] = {"mean": sum(vals) / len(vals) if vals else None, "count": len(vals)}
    summary["failed_cases"] = [
        {
            "id": r["id"],
            "missing_metrics": [m for m in METRICS if r["sample"]["answerable"] and r.get("scores", {}).get(m) is None],
        }
        for r in records
        if r["sample"]["answerable"] and any(r.get("scores", {}).get(m) is None for m in METRICS)
    ]
    save(args.output / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return bool(summary["failed_cases"])


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"Evaluation stopped: {type(exc).__name__}", file=sys.stderr)
        raise SystemExit(1) from None
