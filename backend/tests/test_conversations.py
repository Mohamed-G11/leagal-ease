"""The conversation list, rename and history ratings used by the chat page. Fake pipeline, SQLite."""
from datetime import datetime
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.database import Base, get_db
from app.core.dependencies import get_current_user
from app.core.errors import register_error_handlers
from app.core.schemas import Answer

# Import every model module so that relationships resolve.
from app.models import analytics, chat, collaboration, procedure, user  # noqa: F401
from app.services.rag import rag_service
from app.v1.endpoints import ai, feedback
from app.v1.endpoints import chat as chat_endpoint

LIST = "/api/v1/ai/conversations"


@pytest.fixture
def env(monkeypatch):
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    sessions = sessionmaker(bind=engine, autoflush=False)

    def override_db():
        with sessions() as db:
            yield db

    app = FastAPI()
    register_error_handlers(app)
    for router in (chat_endpoint.router, ai.router, feedback.router):
        app.include_router(router, prefix="/api/v1")
    app.dependency_overrides[get_db] = override_db
    app.dependency_overrides[get_current_user] = lambda: SimpleNamespace(id=1)

    def answer(question, filters=None, history=None):
        return Answer(answer=f"Réponse à {question}", status="answered", lang="fr")

    monkeypatch.setattr(rag_service, "ready_pipeline", lambda: SimpleNamespace(answer=answer))
    client = TestClient(app)

    def ask(message, conversation_id=None):
        return client.post("/api/v1/chat", json={"message": message, "conversation_id": conversation_id}).json()

    def age(conversation_id, day):
        """Give a conversation an old activity date (SQLite's clock only has seconds)."""
        with sessions() as db:
            db.get(chat.ChatConversation, conversation_id).updated_at = datetime(2020, 1, day)
            db.commit()

    def titles():
        return [c["title"] for c in client.get(LIST).json()]

    def as_user(user_id):
        app.dependency_overrides[get_current_user] = lambda: SimpleNamespace(id=user_id)

    return SimpleNamespace(client=client, ask=ask, age=age, titles=titles, as_user=as_user, sessions=sessions)


def test_a_new_message_moves_the_conversation_to_the_top(env):
    first = env.ask("premier")["conversation_id"]
    second = env.ask("second")["conversation_id"]
    env.age(first, 1)
    env.age(second, 2)
    assert env.titles() == ["second", "premier"]
    env.ask("encore", first)
    assert env.titles() == ["premier", "second"]


def test_the_list_counts_messages_and_accepts_a_limit(env):
    conv = env.ask("a")["conversation_id"]
    env.ask("a bis", conv)
    env.ask("b")
    counts = {c["title"]: c["message_count"] for c in env.client.get(LIST).json()}
    assert counts == {"a": 4, "b": 2}
    assert len(env.client.get(LIST, params={"limit": 1}).json()) == 1
    assert env.client.get(LIST, params={"limit": 101}).status_code == 422


def test_rename_changes_the_title_and_keeps_the_order(env):
    first = env.ask("premier")["conversation_id"]
    second = env.ask("second")["conversation_id"]
    env.age(first, 1)
    env.age(second, 2)
    response = env.client.patch(f"{LIST}/{first}", json={"title": "  Mon dossier  "})
    assert response.status_code == 200 and response.json()["title"] == "Mon dossier"
    assert env.titles() == ["second", "Mon dossier"]


@pytest.mark.parametrize("title", ["", "   ", "x" * 201])
def test_rename_refuses_an_empty_or_too_long_title(env, title):
    conv = env.ask("premier")["conversation_id"]
    assert env.client.patch(f"{LIST}/{conv}", json={"title": title}).status_code == 422
    assert env.titles() == ["premier"]


def test_another_user_can_neither_see_nor_rename_a_conversation(env):
    conv = env.ask("privé")["conversation_id"]
    env.as_user(2)
    assert env.titles() == []
    response = env.client.patch(f"{LIST}/{conv}", json={"title": "à moi"})
    assert response.status_code == 404 and response.json()["error"]["code"] == "not_found"
    env.as_user(1)
    assert env.titles() == ["privé"]


def test_history_shows_the_users_latest_rating(env):
    first = env.ask("question")
    conv = first["conversation_id"]
    env.ask("autre", conv)

    def rate(rating):
        body = {"rating": rating, "message_id": first["message_id"]}
        assert env.client.post("/api/v1/ai/feedback", json=body).status_code == 200

    def ratings():
        return [m["feedback"] for m in env.client.get(f"{LIST}/{conv}").json()["messages"]]

    assert ratings() == [None] * 4
    rate("up")
    rate("down")
    assert ratings() == [None, "down", None, None]
