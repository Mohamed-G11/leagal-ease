"""/metrics, the chat outcome and quality counters, with a fake pipeline and an in-memory database."""
import asyncio
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app.core.database import Base
from app.core.errors import APIError
from app.core.schemas import Answer, Chunk, Citation, ScoredChunk
from app.main import app

# Import every model module so that relationships resolve.
from app.models import analytics, chat, collaboration, procedure, user  # noqa: F401
from app.services.chat import ask
from app.services.rag import rag_service
from app.v1.endpoints.feedback import FeedbackRequest, submit_feedback


def outcome_count(outcome, lang="fr"):
    return REGISTRY.get_sample_value("legalease_chat_requests_total", {"outcome": outcome, "lang": lang})


def sample(name, **labels):
    return REGISTRY.get_sample_value(name, labels)


def duration_count():
    return REGISTRY.get_sample_value("legalease_chat_duration_seconds_count")


@pytest.fixture
def db():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        yield session


def use_pipeline(monkeypatch, result):
    def answer(question, filters=None, history=None):
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(rag_service, "ready_pipeline", lambda: SimpleNamespace(answer=answer))


@pytest.mark.parametrize("status", ["answered", "abstained"])
def test_successful_exchange_is_counted(db, monkeypatch, status):
    use_pipeline(monkeypatch, Answer(answer="ok", status=status, lang="fr"))
    before, timed = outcome_count(status), duration_count()
    ask(db, 1, "question ?", None, "fr")
    assert outcome_count(status) == before + 1 and duration_count() == timed + 1


def test_failed_exchange_is_counted_as_error(db, monkeypatch):
    use_pipeline(monkeypatch, ValueError("boom"))
    before = outcome_count("error")
    with pytest.raises(APIError):
        ask(db, 1, "question ?", None, "fr")
    assert outcome_count("error") == before + 1


def quality(lang="fr"):
    return tuple(
        sample(name, lang=lang)
        for name in (
            "legalease_chat_confidence_count",
            "legalease_chat_confidence_sum",
            "legalease_chat_citations_total",
            "legalease_chat_verified_citations_total",
        )
    )


def test_quality_of_an_answer_is_recorded(db, monkeypatch):
    cited = [Citation(chunk_id=i, doc_title="loi", page=1, quote=q) for i, q in (("a", "capital"), ("b", "absent"))]
    use_pipeline(monkeypatch, Answer(answer="ok", status="answered", lang="fr", confidence=0.5, citations=cited))
    chunks = [
        ScoredChunk(chunk=Chunk(chunk_id=i, text="le capital social", doc_id="d", doc_title="loi", page=1, lang="fr"),
                    score=1.0)
        for i in ("a", "b")
    ]
    monkeypatch.setattr("app.services.chat.retrieved_chunks", SimpleNamespace(set=lambda _: None, get=lambda: chunks))
    count, total, checked, verified = quality()

    ask(db, 1, "question ?", None, "fr")

    assert quality() == (count + 1, total + 0.5, checked + 2, verified + 1)


def test_abstention_records_no_quality(db, monkeypatch):
    use_pipeline(monkeypatch, Answer(answer="no", status="abstained", lang="fr"))
    before = quality()
    ask(db, 1, "question ?", None, "fr")
    assert quality() == before


def test_unknown_language_from_the_client_is_counted_as_other(db, monkeypatch):
    use_pipeline(monkeypatch, ValueError("boom"))
    before = outcome_count("error", "other")
    with pytest.raises(APIError):
        ask(db, 1, "question ?", None, "zz-made-up")
    assert outcome_count("error", "other") == before + 1
    assert outcome_count("error", "zz-made-up") is None


@pytest.mark.parametrize("rating", ["up", "down"])
def test_feedback_is_counted(db, rating):
    before = sample("legalease_feedback_total", rating=rating)
    asyncio.run(submit_feedback(FeedbackRequest(rating=rating), SimpleNamespace(id=1), db))
    assert sample("legalease_feedback_total", rating=rating) == before + 1


def test_metrics_endpoint_reports_requests_by_exact_status():
    client = TestClient(app)  # no `with`: the lifespan (scheduler, model loading) does not run
    client.get("/")
    client.get("/no-such-page")
    body = client.get("/metrics").text
    assert 'http_requests_total{handler="/",method="GET",status="200"}' in body
    assert 'status="404"' in body
    assert "http_request_duration_highr_seconds_bucket" in body
    assert 'legalease_chat_requests_total{lang="fr",outcome="abstained"}' in body
    assert 'legalease_feedback_total{rating="down"}' in body
    assert 'handler="/metrics"' not in body and 'handler="/health"' not in body
    assert "/metrics" not in app.openapi()["paths"]
