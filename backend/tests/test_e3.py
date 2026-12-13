"""E3 agent tests (offline): routing, retry, references, citation check, regeneration, concurrency."""
import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

from app.agents.graph import AgentPipeline, _defines_article, build_pipeline
from app.agents.llm_tools import AgentLLM
from app.core.experiment_config import ExperimentConfig
from app.core.schemas import Chunk, RetrievalResult, ScoredChunk
from app.generation.generator import Generator
from app.pipeline import RAGPipeline


def chunk(cid, text, score, doc="loi", page=1):
    return ScoredChunk(chunk=Chunk(chunk_id=cid, doc_id=doc, doc_title="Loi", page=page, lang="fr", text=text),
                       score=score)


class FakeLLM:
    """Analyzer / rewriter."""

    def __init__(self, intent="legal", lang="fr", alternatives=("délai inscription registre",)):
        self.intent, self.lang, self.alternatives = intent, lang, list(alternatives)

    def analyze(self, question, history=None):
        return {"lang": self.lang, "intent": self.intent, "queries": [question, "question reformulée"]}

    def alternative_queries(self, question, tried):
        return self.alternatives


class FakeRetriever:
    """First search finds nothing relevant, the rewritten one does (when `good` is in the queries)."""

    def __init__(self, good="délai inscription registre", base_hits=()):
        self.good, self.calls = good, []
        self.base = SimpleNamespace(retrieve=lambda q, k=5, filters=None: list(base_hits))

    def retrieve_with_meta(self, question, k=5, filters=None, history=None, queries=None):
        self.calls.append(queries)
        if self.good in (queries or []):
            hits = [chunk("loi_p2_0", "Article 5 - Toute société doit être inscrite au registre dans un délai "
                                      "de dix jours, conformément à l'article 12.", 0.9, page=2)]
        else:
            hits = [chunk("loi_p9_0", "Texte sans rapport.", 0.05, page=9)]
        return RetrievalResult(chunks=hits, top_score=max(h.score for h in hits))


class ScriptedGroq:
    """Returns the given generator payloads in order (to test regeneration)."""

    def __init__(self, *payloads):
        self.payloads, self.calls = list(payloads), []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs["messages"])
        payload = self.payloads[min(len(self.calls), len(self.payloads)) - 1]
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))])


GOOD = {"status": "answered", "answer": "Dans un délai de dix jours [1].",
        "citations": [{"source": 1, "quote": "dans un délai de dix jours"}]}
HALLUCINATED = {"status": "answered", "answer": "Dans un délai de trente jours [1].",
                "citations": [{"source": 1, "quote": "dans un délai de trente jours"}]}


def make(llm=None, retriever=None, groq=None, **agent):
    cfg = ExperimentConfig()
    cfg.agent.enabled = cfg.reranker.enabled = True
    for k, v in agent.items():
        setattr(cfg.agent, k, v)
    groq = groq or ScriptedGroq(GOOD)
    pipe = AgentPipeline(cfg, retriever=retriever or FakeRetriever(), generator=Generator(cfg.llm, client=groq),
                         llm=llm or FakeLLM())
    return pipe, groq


def test_retry_with_alternative_queries_then_answer():
    retriever = FakeRetriever()
    pipe, _ = make(retriever=retriever)
    ans, trace = pipe.answer_with_trace("Quel délai ?")
    assert ans.status == "answered" and ans.citations[0].page == 2
    assert trace[:5] == ["analyze", "retrieve", "grade:0", "rewrite", "retrieve"]
    assert len(retriever.calls) == 2 and ans.confidence is not None and ans.retrieval_score == 0.9


def test_gives_up_after_max_retries():
    pipe, _ = make(llm=FakeLLM(alternatives=["encore autre chose"]))
    ans, trace = pipe.answer_with_trace("Question sans réponse ?")
    assert ans.status == "abstained" and trace[-1] == "abstain" and trace.count("rewrite") == 1


def test_routing_chitchat_and_out_of_scope():
    ans, trace = make(llm=FakeLLM(intent="chitchat", lang="darija"))[0].answer_with_trace("عسلامة")
    assert ans.status == "answered" and ans.lang == "darija" and trace == ["analyze", "direct:chitchat"]
    ans, trace = make(llm=FakeLLM(intent="out_of_scope"))[0].answer_with_trace("Recette du couscous ?")
    assert ans.status == "abstained" and "uniquement" in ans.answer and "retrieve" not in trace


def test_follows_article_references():
    ref = chunk("loi_p4_0", "Article 12 - Le registre est tenu par le Centre national.", 0.2, page=4)
    pipe, groq = make(retriever=FakeRetriever(base_hits=[ref]))
    ans, trace = pipe.answer_with_trace("Quel délai ?")
    assert "follow_refs:1" in trace
    assert "Article 12 - Le registre" in groq.calls[-1][-1]["content"]  # the referenced article reached the LLM


def test_unverifiable_citation_triggers_strict_regeneration():
    pipe, groq = make(groq=ScriptedGroq(HALLUCINATED, GOOD))
    ans, trace = pipe.answer_with_trace("Quel délai ?")
    assert ans.status == "answered" and "trente" not in ans.answer
    assert "verify:0" in trace and trace.count("generate") == 2
    assert "word for word" in groq.calls[-1][0]["content"]  # second attempt used the strict prompt


def test_abstains_when_citations_never_verify():
    ans, trace = make(groq=ScriptedGroq(HALLUCINATED))[0].answer_with_trace("Quel délai ?")
    assert ans.status == "abstained" and trace[-1] == "abstain"


def test_concurrent_requests_do_not_share_state():
    pipe, _ = make(follow_references=False)
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(pipe.answer_with_trace, ["Quel délai ?"] * 8))
    assert all(a.status == "answered" and t.count("rewrite") == 1 for a, t in results)


def test_defines_article_and_factory():
    assert _defines_article("Article 12 - Le registre", "12")
    assert _defines_article("Art. 1er : objet", "1") and _defines_article("الفصل 5 - يحدث", "5")
    assert not _defines_article("conformément à l'article 12 de la loi", "12")
    assert not _defines_article("dix jours, conformément à l'article 12.", "12")
    assert _defines_article("Article 25. Les actes modifiant", "25")
    assert _defines_article("Art. 6.- Tout employeur", "6")  # format of Loi 2002-32
    assert _defines_article("الفصل2 ـ تتولى", "2") and not _defines_article("الفصل 3 من الأمر", "3")
    cfg = ExperimentConfig()
    assert isinstance(build_pipeline(cfg, retriever=FakeRetriever(), generator=object()), RAGPipeline)


def test_agent_llm_never_raises():
    class Broken:
        chat = SimpleNamespace(completions=SimpleNamespace(create=lambda **k: (_ for _ in ()).throw(RuntimeError())))
    llm = AgentLLM(ExperimentConfig().agent, client=Broken())
    assert llm.analyze("q") == {"lang": None, "intent": "legal", "queries": ["q"]}
    assert llm.alternative_queries("q", ["q"]) == []


def test_answer_context_is_exactly_what_the_llm_numbered():
    """Grading drops chunks and follow_refs adds one: [n] must point into THAT list (API numbering)."""
    ref = chunk("loi_p4_0", "Article 12 - Le registre est tenu par le Centre national.", 0.2, page=4)
    pipe, groq = make(retriever=FakeRetriever(base_hits=[ref]))
    ans = pipe.answer("Quel délai ?")
    ids = [c.chunk.chunk_id for c in ans.context]
    assert ids == ["loi_p2_0", "loi_p4_0"]  # graded chunk + followed reference, in prompt order
    prompt = groq.calls[-1][-1]["content"]
    assert prompt.index('n="1"') < prompt.index("Toute société") < prompt.index('n="2"') < prompt.index("Article 12 -")
    assert "context" not in ans.model_dump()  # internal: not in API JSON


def test_api_numbering_and_verification_use_answer_context(monkeypatch):
    import os

    os.environ.setdefault("DATABASE_URL", "sqlite:///./_t.db")
    os.environ.setdefault("SECRET_KEY", "test")
    from app.services import chat

    ref = chunk("loi_p4_0", "Article 12 - Le registre est tenu par le Centre national.", 0.2, page=4)
    two = {"status": "answered", "answer": "Dix jours [1], tenu par le Centre [2].",
           "citations": [{"source": 1, "quote": "dans un délai de dix jours"},
                         {"source": 2, "quote": "tenu par le Centre national"}]}
    pipe, _ = make(retriever=FakeRetriever(base_hits=[ref]), groq=ScriptedGroq(two))
    ans = pipe.answer("Quel délai ?")
    chat.retrieved_chunks.set(())  # the API recorded nothing for the reference: context must suffice
    assert [c["number"] for c in chat.numbered_citations(ans)] == [1, 2]
    assert chat.verified_citations(ans) == 2
