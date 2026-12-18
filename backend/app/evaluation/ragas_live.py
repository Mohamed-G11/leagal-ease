"""Checkpointed RAGAS 0.4.4 evaluation of the existing pipeline."""
import argparse
import asyncio
import hashlib
import importlib.metadata
import json
import logging
import math
import os
import time
from pathlib import Path


class CaptureRetriever:
    def __init__(self, wrapped):
        self.wrapped = wrapped
        self.contexts = []
        self.latency_ms = 0

    def __getattr__(self, name):
        target = getattr(self.wrapped, name)
        if name not in ("retrieve", "retrieve_with_meta"):
            return target

        def capture(*args, **kwargs):
            started = time.perf_counter()
            result = target(*args, **kwargs)
            self.latency_ms = (time.perf_counter() - started) * 1000
            chunks = result.chunks if name == "retrieve_with_meta" else result
            self.contexts = [hit.chunk.text for hit in chunks]
            return result
        return capture


class CaptureGenerator:
    def __init__(self, wrapped):
        self.wrapped = wrapped
        self.latency_ms = 0

    def generate(self, *args, **kwargs):
        started = time.perf_counter()
        result = self.wrapped.generate(*args, **kwargs)
        self.latency_ms = (time.perf_counter() - started) * 1000
        return result


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def checkpoint_path(folder, question_id):
    return folder / (hashlib.sha256(question_id.encode()).hexdigest() + ".json")


async def score(metric, kwargs):
    for attempt in range(3):
        try:
            result = await metric.ascore(**kwargs)
            return result.value if math.isfinite(result.value) else None
        except Exception as exc:  # Do not emit provider errors, which can contain credentials.
            if getattr(exc, "status_code", None) == 429 or attempt == 2:
                raise
            await asyncio.sleep(2 ** attempt)


async def run(args):
    from openai import AsyncOpenAI
    from ragas.embeddings.base import BaseRagasEmbedding
    from ragas.llms import llm_factory
    from ragas.metrics.collections import AnswerRelevancy, ContextPrecision, ContextRecall, Faithfulness

    from app.core.experiment_config import load_config
    from app.pipeline import RAGPipeline

    if not os.environ.get("GROQ_API_KEY"):
        raise RuntimeError("GROQ_API_KEY is required")
    if importlib.metadata.version("ragas") != "0.4.4":
        raise RuntimeError("RAGAS 0.4.4 is required")
    config = load_config(args.config)
    if config.llm.model == args.judge:
        raise ValueError("Generator and judge must be distinct")
    config_bytes = args.config.read_bytes()
    data_bytes = args.dataset.read_bytes()
    ids_bytes = args.ids.read_bytes()
    wanted = json.loads(ids_bytes)["ids"]
    manifest = {"config_sha256": hashlib.sha256(config_bytes).hexdigest(),
                "dataset_sha256": hashlib.sha256(data_bytes).hexdigest(),
                "ids_sha256": hashlib.sha256(ids_bytes).hexdigest(),
                "corpus_fingerprint": args.corpus_fingerprint,
                "experiment": config.name, "generator": config.llm.model,
                "embedding": config.embedding.model,
                "judge": args.judge, "ragas": "0.4.4", "judge_temperature": 0,
                "judge_max_tokens": 2500, "subset_size": len(wanted), "runner_version": 2}
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
        raise ValueError("Checkpoint manifest differs; choose a new output directory")
    write_json(manifest_path, manifest)
    items = [json.loads(line) for line in data_bytes.splitlines() if line.strip()]
    rows = {item["id"]: item for item in items}
    if len(rows) != len(items) or any(not isinstance(item.get("question"), str)
            or not item["question"].strip() or not isinstance(item.get("answerable"), bool)
            or (item["answerable"] and not str(item.get("reference_answer") or "").strip())
            for item in items):
        raise ValueError("Invalid dataset: duplicate IDs or missing question, answerability, or reference")
    if len(set(wanted)) != len(wanted) or any(i not in rows for i in wanted):
        raise ValueError("Subset contains duplicate or missing IDs")
    pipeline = RAGPipeline(config)
    pipeline.retriever = CaptureRetriever(pipeline.retriever)
    pipeline.generator = CaptureGenerator(pipeline.generator)
    from app.retrieval.embedder import get_embedder

    class RagasEmbedding(BaseRagasEmbedding):
        def __init__(self, embedder):
            super().__init__()
            self.embedder = embedder

        def embed_text(self, text, **kwargs):
            return self.embedder.embed_query(text)

        async def aembed_text(self, text, **kwargs):
            return self.embed_text(text)

    embeddings = RagasEmbedding(get_embedder(config.embedding))
    client = AsyncOpenAI(api_key=os.environ["GROQ_API_KEY"], base_url="https://api.groq.com/openai/v1",
                         max_retries=0, timeout=90)
    judge = llm_factory(args.judge, client=client, temperature=0, max_tokens=2500)
    metrics = {"faithfulness": Faithfulness(llm=judge),
               "answer_relevancy": AnswerRelevancy(llm=judge, embeddings=embeddings),
               "context_precision": ContextPrecision(llm=judge), "context_recall": ContextRecall(llm=judge)}
    for question_id in wanted:
        item = rows[question_id]
        path = checkpoint_path(args.output, question_id)
        record = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"id": question_id}
        if "response" not in record:
            started = time.perf_counter()
            answer = pipeline.answer(item["question"])
            total_ms = (time.perf_counter() - started) * 1000
            retrieval_ms = pipeline.retriever.latency_ms
            record.update(response=answer.answer, contexts=pipeline.retriever.contexts,
                          retrieval_ms=retrieval_ms, generation_ms=pipeline.generator.latency_ms,
                          latency_ms=total_ms, scores={})
            write_json(path, record)
        if (not item.get("answerable") or not record["contexts"] or not record["response"]
                or not item.get("reference_answer")):
            record["excluded_reason"] = "unanswerable or missing response/reference/contexts"
            write_json(path, record)
            continue
        for name, metric in metrics.items():
            if record["scores"].get(name) is not None:
                continue
            common = {"user_input": item["question"]}
            if name != "answer_relevancy":
                common["retrieved_contexts"] = record["contexts"]
            common.update({"response": record["response"]} if name in ("faithfulness", "answer_relevancy")
                          else {"reference": item["reference_answer"]})
            try:
                record["scores"][name] = await score(metric, common)
            except Exception:  # Stop rather than repeat successful requests or leak exception details.
                write_json(path, record)
                print(f"Stopped while scoring {question_id}; saved checkpoint. Resume later.")
                raise RuntimeError("Scoring failed; checkpoint saved") from None
            write_json(path, record)
        print(f"Completed {question_id}")


def main():
    # Provider and validation libraries can log request details containing credentials.
    logging.disable(logging.CRITICAL)
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "dataset", "ids", "output"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--corpus-fingerprint", required=True,
                   help="Fingerprint of the actual indexed corpus; use a new output if it changes")
    p.add_argument("--judge", default="openai/gpt-oss-20b")
    args = p.parse_args()
    try:
        asyncio.run(run(args))
    except Exception:
        raise SystemExit("Evaluation stopped; check configuration, credentials, service and quota.") from None


if __name__ == "__main__":
    main()
