"""Offline contract check; RAGAS is optional in the normal CI environment."""
import asyncio
import importlib.metadata

import pytest

pytest.importorskip("ragas")

from ragas.llms import InstructorBaseRagasLLM  # noqa: E402
from ragas.metrics.collections import ContextPrecision, ContextRecall, Faithfulness  # noqa: E402

from app.evaluation.ragas_live import score  # noqa: E402


class FakeJudge(InstructorBaseRagasLLM):
    def generate(self, prompt, response_model):
        name = response_model.__name__
        if name == "StatementGeneratorOutput":
            return response_model(statements=["Fact"])
        if name == "NLIStatementOutput":
            return response_model(statements=[{"statement": "Fact", "reason": "supported", "verdict": 1}])
        if name == "ContextPrecisionOutput":
            return response_model(reason="supported", verdict=1)
        if name == "ContextRecallOutput":
            return response_model(classifications=[{"statement": "Fact", "reason": "supported", "attributed": 1}])
        raise AssertionError(f"Unexpected response model {name}")

    async def agenerate(self, prompt, response_model):
        return self.generate(prompt, response_model)


def test_ragas_044_metric_contract_without_network():
    assert importlib.metadata.version("ragas") == "0.4.4"
    judge = FakeJudge()
    common = {"user_input": "Question?", "retrieved_contexts": ["Fact"]}
    faithfulness = asyncio.run(score(Faithfulness(llm=judge), {**common, "response": "Fact"}))
    precision = asyncio.run(score(ContextPrecision(llm=judge), {**common, "reference": "Fact"}))
    recall = asyncio.run(score(ContextRecall(llm=judge), {**common, "reference": "Fact"}))
    assert faithfulness == 1.0
    assert precision == pytest.approx(1.0)
    assert recall == 1.0
