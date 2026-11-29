"""Evaluate the team pipeline with the recovered RAGAS scorer."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

from app.core.experiment_config import get_groq_key, load_config
from app.evaluation.sprint4_recovered import Prediction, build_samples, log_run, score
from app.pipeline import RAGPipeline


def team_predictor(pipeline):
    def predict(row):
        result = pipeline._retrieve(row["question"], None, [])
        answer = pipeline.generator.generate(row["question"], result.chunks, lang=result.lang, history=[])
        return Prediction(answer.answer, [item.chunk.text for item in result.chunks])

    return predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--judge", required=True, help="Distinct Groq judge model")
    parser.add_argument("--tracking-path", type=Path, required=True)
    parser.add_argument("--env-file", type=Path, default=Path(__file__).resolve().parents[3] / ".env")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    from dotenv import load_dotenv

    load_dotenv(args.env_file, override=False)
    get_groq_key()
    cfg = load_config(args.config)
    if cfg.name != "sprint4_chroma":
        parser.error("use the sprint4_chroma configuration")
    if cfg.llm.model.casefold().removesuffix(":latest") == args.judge.casefold().removesuffix(":latest"):
        parser.error("judge and generation models must differ")
    if args.limit is not None and args.limit < 1:
        parser.error("limit must be positive")
    payload = args.dataset.read_bytes()
    rows = [json.loads(line) for line in payload.decode("utf-8").splitlines() if line.strip()]
    params = {
        "config": str(args.config),
        "generator": cfg.llm.model,
        "judge": args.judge,
        "dataset_sha256": sha256(payload).hexdigest(),
        "limit": args.limit or "all",
        "adapter": "team_RAGPipeline",
    }
    samples = []
    try:
        pipeline = RAGPipeline(cfg)
        samples.extend(build_samples(rows[: args.limit], team_predictor(pipeline)))
        scores = score(samples, args.judge)
    except Exception as exc:
        run_id = log_run(samples, {}, params, args.tracking_path.resolve(), type(exc).__name__)
        print(f"Failed MLflow run {run_id}", flush=True)
        raise
    run_id = log_run(samples, scores, params, args.tracking_path.resolve())
    print(f"MLflow run {run_id}")
    print(json.dumps(scores, indent=2))
    return int(not scores or any(None in values.values() for values in scores.values()))


if __name__ == "__main__":
    raise SystemExit(main())
