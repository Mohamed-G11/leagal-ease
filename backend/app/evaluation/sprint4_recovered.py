"""Shared Sprint 4 RAGAS scoring and run logging helpers."""

import os
from dataclasses import dataclass
from math import isfinite

EMBEDDINGS = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
METRICS = ("faithfulness", "answer_relevancy", "llm_context_precision_with_reference")
_encoder = None


def use_encoder(encoder):
    """Reuse the retriever's cached encoder for RAGAS embeddings."""
    global _encoder
    _encoder = encoder


@dataclass(frozen=True)
class Prediction:
    answer: str
    contexts: list[str]


def build_samples(rows, predict):
    for row in rows:
        prediction = predict(row)
        if not isinstance(prediction.answer, str) or not prediction.answer.strip():
            raise ValueError(f"Empty answer for {row['id']}")
        yield dict(
            id=row["id"],
            language=row["language"],
            answerable=row["answerable"],
            user_input=row["question"],
            response=prediction.answer,
            retrieved_contexts=prediction.contexts,
            reference=row["reference_answer"],
        )


def score(samples, judge, selected_metrics=None):
    from langchain_core.embeddings import Embeddings
    from langchain_openai import ChatOpenAI
    from ragas import EvaluationDataset, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import Faithfulness, LLMContextPrecisionWithReference, ResponseRelevancy
    from ragas.run_config import RunConfig
    from sentence_transformers import SentenceTransformer

    class LocalEmbeddings(Embeddings):
        def __init__(self):
            global _encoder
            if _encoder is None:
                _encoder = SentenceTransformer(EMBEDDINGS, local_files_only=True)
            self.encoder = _encoder

        def embed_documents(self, texts):
            return self.encoder.encode(texts).tolist()

        def embed_query(self, text):
            return self.embed_documents([text])[0]

    eligible = [row for row in samples if row["answerable"] and row["retrieved_contexts"]]
    if not eligible:
        return {}

    keys = ("user_input", "response", "retrieved_contexts", "reference")
    dataset = EvaluationDataset.from_list([{key: row[key] for key in keys} for row in eligible])
    metric_objects = {
        "faithfulness": Faithfulness(),
        "answer_relevancy": ResponseRelevancy(strictness=1),
        "llm_context_precision_with_reference": LLMContextPrecisionWithReference(),
    }
    selected_metrics = tuple(selected_metrics or METRICS)
    result = evaluate(
        dataset,
        metrics=[metric_objects[name] for name in selected_metrics],
        llm=LangchainLLMWrapper(
            ChatOpenAI(
                model=judge,
                base_url="https://api.groq.com/openai/v1",
                api_key=os.environ["GROQ_API_KEY"],
                temperature=0,
                max_tokens=2500 if judge == "openai/gpt-oss-20b" else 900,
                model_kwargs={"reasoning_effort": "low" if judge == "openai/gpt-oss-20b" else "none"},
            )
        ),
        embeddings=LangchainEmbeddingsWrapper(LocalEmbeddings()),
        run_config=RunConfig(max_workers=1, timeout=300, max_retries=1),
        raise_exceptions=False,
        show_progress=False,
    )
    return {
        row["id"]: {key: float(values[key]) if isfinite(values[key]) else None for key in selected_metrics}
        for row, values in zip(eligible, result.scores, strict=True)
    }


def log_run(samples, scores, params, tracking_path, error=None):
    import mlflow

    tracking_path.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{(tracking_path / 'tracking.db').as_posix()}")
    name = "legalease-sprint4-local"
    experiment = mlflow.get_experiment_by_name(name)
    experiment_id = (
        experiment.experiment_id
        if experiment
        else mlflow.create_experiment(name, artifact_location=(tracking_path / "artifacts").as_uri())
    )
    with mlflow.start_run(experiment_id=experiment_id) as run:
        mlflow.log_params(params)
        if error:
            mlflow.set_tag("evaluation_status", "failed")
            mlflow.log_text(error, "error.txt")
        mlflow.log_metrics(
            {
                "predictions": len(samples),
                "unanswerable_predictions": sum(not row["answerable"] for row in samples),
                "metric_eligible": len(scores),
            }
        )
        for key in METRICS:
            values = [row[key] for row in scores.values() if row.get(key) is not None]
            mlflow.log_metric(key + "_count", len(values))
            if values:
                mlflow.log_metric(key, sum(values) / len(values))
        mlflow.log_dict({"predictions": samples, "scores_by_id": scores}, "evaluation.json")
        return run.info.run_id
