"""Evaluate a replaceable RAG adapter with local Ollama and RAGAS."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
from importlib import import_module
import json
from math import isfinite
from pathlib import Path
from shutil import copytree
from tempfile import mkdtemp

ROOT = Path(__file__).resolve().parents[3]
OLLAMA = "http://127.0.0.1:11434"
EMBEDDINGS = "sentence-transformers/all-MiniLM-L6-v2"
METRICS = ("faithfulness", "answer_relevancy", "llm_context_precision_with_reference")


@dataclass(frozen=True)
class Prediction:
    answer: str
    contexts: list[str]


def dense_adapter(model, tracking_path):
    import chromadb
    from langchain_ollama import ChatOllama
    from app.rag.retriever import CHROMA_DIR, build_context_parts, retrieve

    tracking_path.mkdir(parents=True, exist_ok=True)
    working_index = Path(mkdtemp(prefix="chroma-", dir=tracking_path))
    copytree(CHROMA_DIR, working_index, dirs_exist_ok=True)
    client = chromadb.PersistentClient(path=str(working_index))
    collection = client.get_collection("legalease_rag")

    generator = ChatOllama(model=model, base_url=OLLAMA, temperature=0, num_gpu=0, num_ctx=4096, num_predict=256, keep_alive=0)

    def predict(row):
        docs = retrieve(row["question"], lang=row["language"], top_k=8, collection=collection)
        contexts = build_context_parts(docs, max_chars=5000)
        context = "\n\n---\n\n".join(contexts)
        prompt = "Answer in the user's language using only this Tunisian legal context. Say when evidence is insufficient."
        reply = generator.invoke([("system", f"{prompt}\n\n{context}"), ("human", row["question"])])
        return Prediction(reply.content, contexts)

    return predict


def build_samples(rows, predict):
    for row in rows:
        prediction = predict(row)
        if not isinstance(prediction.answer, str) or not prediction.answer.strip():
            raise ValueError(f"Empty answer for {row['id']}")
        yield dict(id=row["id"], language=row["language"], answerable=row["answerable"],
                   user_input=row["question"], response=prediction.answer,
                   retrieved_contexts=prediction.contexts, reference=row["reference_answer"])


def score(samples, judge):
    from langchain_core.embeddings import Embeddings
    from langchain_ollama import ChatOllama
    from ragas import EvaluationDataset, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import Faithfulness, LLMContextPrecisionWithReference, ResponseRelevancy
    from ragas.run_config import RunConfig
    from sentence_transformers import SentenceTransformer

    class LocalEmbeddings(Embeddings):
        def __init__(self):
            self.encoder = SentenceTransformer(EMBEDDINGS, local_files_only=True)

        def embed_documents(self, texts):
            return self.encoder.encode(texts).tolist()

        def embed_query(self, text):
            return self.embed_documents([text])[0]

    eligible = [row for row in samples if row["answerable"] and row["retrieved_contexts"]]
    if not eligible:
        return {}

    keys = ("user_input", "response", "retrieved_contexts", "reference")
    dataset = EvaluationDataset.from_list([{key: row[key] for key in keys} for row in eligible])
    result = evaluate(
        dataset,
        metrics=[Faithfulness(), ResponseRelevancy(strictness=1), LLMContextPrecisionWithReference()],
        llm=LangchainLLMWrapper(ChatOllama(model=judge, base_url=OLLAMA, temperature=0, format="json", num_gpu=0, num_ctx=8192)),
        embeddings=LangchainEmbeddingsWrapper(LocalEmbeddings()),
        run_config=RunConfig(max_workers=1, timeout=300, max_retries=1),
        raise_exceptions=False, show_progress=False,
    )
    return {
        row["id"]: {key: float(values[key]) if isfinite(values[key]) else None for key in METRICS}
        for row, values in zip(eligible, result.scores, strict=True)
    }


def log_run(samples, scores, params, tracking_path, error=None):
    import mlflow

    tracking_path.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{(tracking_path / 'tracking.db').as_posix()}")
    name = "legalease-sprint4-local"
    experiment = mlflow.get_experiment_by_name(name)
    experiment_id = (
        experiment.experiment_id if experiment else
        mlflow.create_experiment(name, artifact_location=(tracking_path / "artifacts").as_uri())
    )
    with mlflow.start_run(experiment_id=experiment_id) as run:
        mlflow.log_params(params)
        if error:
            mlflow.set_tag("evaluation_status", "failed")
            mlflow.log_text(error, "error.txt")
        mlflow.log_metrics({
            "predictions": len(samples),
            "unanswerable_predictions": sum(not row["answerable"] for row in samples),
            "metric_eligible": len(scores),
        })
        for key in METRICS:
            values = [row[key] for row in scores.values() if row.get(key) is not None]
            mlflow.log_metric(key + "_count", len(values))
            if values:
                mlflow.log_metric(key, sum(values) / len(values))
        mlflow.log_dict({"predictions": samples, "scores_by_id": scores}, "evaluation.json")
        return run.info.run_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=Path, default=ROOT / "data/evaluation/seed.jsonl")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--generator", default="llama3.2:latest")
    parser.add_argument("--judge", default="qwen2.5:7b")
    parser.add_argument("--adapter", help="module:function taking the model name and returning predict(row)")
    parser.add_argument("--tracking-path", type=Path, default=ROOT / ".eval-runs")
    args = parser.parse_args()
    if args.generator.removesuffix(":latest") == args.judge.removesuffix(":latest"):
        parser.error("the judge and generator must be distinct models")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    payload = args.seed.read_bytes()
    rows = [json.loads(line) for line in payload.decode("utf-8").splitlines()]
    tracking_path = args.tracking_path.resolve()
    params = {
        "adapter": args.adapter or "existing-dense-chroma",
        "generator": args.generator, "judge": args.judge,
        "relevancy_embeddings": EMBEDDINGS, "relevancy_strictness": 1,
        "ollama_device": "cpu", "seed_sha256": sha256(payload).hexdigest(),
        "limit": args.limit or "all",
    }
    samples = []
    try:
        if args.adapter:
            module, name = args.adapter.split(":", 1)
            predict = getattr(import_module(module), name)(args.generator)
        else:
            predict = dense_adapter(args.generator, tracking_path)
        samples.extend(build_samples(rows[:args.limit], predict))
        scores = score(samples, args.judge)
    except Exception as error:
        run_id = log_run(samples, {}, params, tracking_path, type(error).__name__)
        print(f"Failed MLflow run {run_id}", flush=True)
        raise
    run_id = log_run(samples, scores, params, tracking_path)
    print(f"MLflow run {run_id}")
    print(json.dumps(scores, indent=2))
    return int(not scores or any(None in values.values() for values in scores.values()))


if __name__ == "__main__":
    raise SystemExit(main())
