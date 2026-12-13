"""E3 — Agentic RAG with LangGraph.

    analyze ──legal──► retrieve ──► grade ──relevant──► follow_refs ──► generate ──► verify ──ok──► END
       │                  ▲            │                                  ▲            │
       │                  └─ rewrite ◄─┘ nothing relevant (retry ≤ N)     └─ regenerate ┘ no verified citation
       ├─chitchat──► direct ──► END                                       (≤ M, stricter prompt)
       └─out_of_scope──► direct ──► END          grade / verify give up ──► abstain ──► END

Each request runs on its own state dict: one compiled graph can serve concurrent API requests.
The pipeline exposes .retriever and .generator like RAGPipeline, so the API hooks and the
Langfuse instrumentation keep working.
"""
from __future__ import annotations

import re
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from app.agents.llm_tools import AgentLLM
from app.core.experiment_config import ExperimentConfig
from app.core.schemas import Answer, ChatTurn, ScoredChunk, recent_history
from app.generation.confidence import compute_confidence, quote_in_chunk
from app.generation.generator import ABSTAIN_MSG, Generator, detect_query_lang

DIRECT_MSG = {
    "chitchat": {
        "fr": "Bonjour ! Posez-moi une question sur le droit ou les démarches administratives en Tunisie.",
        "ar": "مرحبا! اطرح سؤالك حول القانون أو الإجراءات الإدارية في تونس.",
        "en": "Hello! Ask me a question about Tunisian law or administrative procedures.",
        "darija": "عسلامة! اسألني على القانون ولا الإجراءات الإدارية في تونس.",
    },
    "out_of_scope": {
        "fr": "Je réponds uniquement aux questions sur le droit et les démarches administratives en Tunisie.",
        "ar": "أجيب فقط عن الأسئلة المتعلقة بالقانون والإجراءات الإدارية في تونس.",
        "en": "I only answer questions about Tunisian law and administrative procedures.",
        "darija": "نجاوب كان على الأسئلة متاع القانون والإجراءات الإدارية في تونس.",
    },
}

REF_MENTION = re.compile(r"(?:\barticle|\bart\.)\s*(\d{1,3})\b|الفصل\s*(\d{1,3})", re.IGNORECASE)


class AgentState(TypedDict, total=False):
    question: str
    history: list[ChatTurn]
    filters: dict | None
    lang: str
    intent: str
    queries: list[str]
    tried: list[str]
    chunks: list[ScoredChunk]
    top_score: float | None
    retries: int
    regenerations: int
    answer: Answer
    next: str  # decision of the verify node: "end" | "generate" | "abstain"
    trace: list[str]


class AgentPipeline:
    def __init__(self, cfg: ExperimentConfig, retriever=None, generator=None, llm=None):
        from app.retrieval.hybrid import get_retriever

        self.cfg = cfg
        self.retriever = retriever or get_retriever(cfg)
        self.generator = generator or Generator(cfg.llm)
        self.llm = llm or AgentLLM(cfg.agent)
        self.graph = self._build()

    # ---------------------------------------------------------------- public API (same as RAGPipeline)
    def answer(self, question: str, filters: dict | None = None,
               history: list[ChatTurn] | list[dict] | None = None) -> Answer:
        return self.answer_with_trace(question, filters=filters, history=history)[0]

    def answer_with_trace(self, question: str, filters: dict | None = None,
                          history=None) -> tuple[Answer, list[str]]:
        state: AgentState = {
            "question": question, "filters": filters,
            "history": recent_history(history, self.cfg.llm.max_history_messages),
            "retries": 0, "regenerations": 0, "tried": [], "trace": [],
        }
        final = self.graph.invoke(state, config={"recursion_limit": 25})
        return final["answer"], final["trace"]

    # ---------------------------------------------------------------- graph
    def _build(self):
        g = StateGraph(AgentState)
        for name in ("analyze", "retrieve", "grade", "rewrite", "follow_refs", "generate", "verify",
                     "abstain", "direct"):
            g.add_node(name, getattr(self, f"_{name}"))
        g.add_edge(START, "analyze")
        g.add_conditional_edges("analyze", lambda s: "retrieve" if s["intent"] == "legal" else "direct",
                                ["retrieve", "direct"])
        g.add_edge("retrieve", "grade")
        g.add_conditional_edges("grade", self._after_grade, ["follow_refs", "generate", "rewrite", "abstain"])
        g.add_edge("rewrite", "retrieve")
        g.add_edge("follow_refs", "generate")
        g.add_edge("generate", "verify")
        g.add_conditional_edges("verify", self._after_verify, [END, "generate", "abstain"])
        g.add_edge("abstain", END)
        g.add_edge("direct", END)
        return g.compile()

    @staticmethod
    def _step(state: AgentState, name: str) -> list[str]:
        return [*state.get("trace", []), name]

    # ---------------------------------------------------------------- nodes
    def _analyze(self, state: AgentState) -> dict[str, Any]:
        info = self.llm.analyze(state["question"], history=state["history"])
        lang = info["lang"] or detect_query_lang(state["question"], history=state["history"])
        return {"lang": lang, "intent": info["intent"], "queries": info["queries"],
                "trace": self._step(state, "analyze")}

    def _retrieve(self, state: AgentState) -> dict[str, Any]:
        k = self.cfg.retrieval.top_k
        if hasattr(self.retriever, "retrieve_with_meta"):
            result = self.retriever.retrieve_with_meta(state["question"], k=k, filters=state["filters"],
                                                       history=state["history"], queries=state["queries"])
            chunks, top = result.chunks, result.top_score
        else:  # E0/E1 base retriever: first query only
            chunks, top = self.retriever.retrieve(state["queries"][0], k=k, filters=state["filters"]), None
        return {"chunks": chunks, "top_score": top, "tried": [*state["tried"], *state["queries"]],
                "trace": self._step(state, "retrieve")}

    def _grade(self, state: AgentState) -> dict[str, Any]:
        """Uses the reranker probability as the grader: no extra LLM call."""
        chunks = state["chunks"]
        if self.cfg.reranker.enabled:
            chunks = [c for c in chunks if c.score >= self.cfg.agent.grade_threshold]
        return {"chunks": chunks, "trace": self._step(state, f"grade:{len(chunks)}")}

    def _after_grade(self, state: AgentState) -> str:
        if state["chunks"]:
            return "follow_refs" if self.cfg.agent.follow_references else "generate"
        return "rewrite" if state["retries"] < self.cfg.agent.max_retries else "abstain"

    def _rewrite(self, state: AgentState) -> dict[str, Any]:
        new = self.llm.alternative_queries(state["question"], state["tried"])
        return {"queries": new or state["queries"], "retries": state["retries"] + 1,
                "trace": self._step(state, "rewrite")}

    def _follow_refs(self, state: AgentState) -> dict[str, Any]:
        """Legal texts point to each other ("conformément à l'article 12"): fetch those articles."""
        chunks = list(state["chunks"])
        base = getattr(self.retriever, "base", self.retriever)
        have = {c.chunk.chunk_id for c in chunks}
        added = 0
        for c in list(chunks):
            for m in REF_MENTION.finditer(c.chunk.text):
                if added >= self.cfg.agent.max_references:
                    break
                n = m.group(1) or m.group(2)
                if _defines_article(c.chunk.text, n):
                    continue  # the chunk is that article itself
                for hit in base.retrieve(f"Article {n}", k=5, filters={"doc_id": c.chunk.doc_id}):
                    if hit.chunk.chunk_id not in have and _defines_article(hit.chunk.text, n):
                        chunks.append(ScoredChunk(chunk=hit.chunk, score=self.cfg.agent.grade_threshold))
                        have.add(hit.chunk.chunk_id)
                        added += 1
                        break
        return {"chunks": chunks, "trace": self._step(state, f"follow_refs:{added}")}

    def _generate(self, state: AgentState) -> dict[str, Any]:
        answer = self.generator.generate(state["question"], state["chunks"], lang=state["lang"],
                                         history=state["history"], strict=state["regenerations"] > 0)
        return {"answer": answer, "trace": self._step(state, "generate")}

    def _verify(self, state: AgentState) -> dict[str, Any]:
        """Keep only citations whose quote is really in the cited chunk."""
        answer = state["answer"]
        if answer.status != "answered":
            return {"next": "end", "trace": self._step(state, "verify:abstained")}
        texts = {c.chunk.chunk_id: c.chunk.text for c in state["chunks"]}
        verified = [c for c in answer.citations if quote_in_chunk(c.quote, texts.get(c.chunk_id, ""))]
        answer = answer.model_copy(update={"citations": verified})
        answer = answer.model_copy(update={
            "retrieval_score": state.get("top_score"),
            "confidence": compute_confidence(answer, state["chunks"], state.get("top_score")),
        })
        update = {"answer": answer, "trace": self._step(state, f"verify:{len(verified)}")}
        if verified:
            return {**update, "next": "end"}
        if state["regenerations"] < self.cfg.agent.max_regenerations:  # retry with a stricter prompt
            return {**update, "next": "generate", "regenerations": state["regenerations"] + 1}
        return {**update, "next": "abstain"}

    @staticmethod
    def _after_verify(state: AgentState) -> str:
        return END if state["next"] == "end" else state["next"]

    def _abstain(self, state: AgentState) -> dict[str, Any]:
        lang = state.get("lang") or "fr"
        return {"answer": Answer(answer=ABSTAIN_MSG[lang], status="abstained", lang=lang,
                                 retrieval_score=state.get("top_score")),
                "trace": self._step(state, "abstain")}

    def _direct(self, state: AgentState) -> dict[str, Any]:
        lang, intent = state["lang"], state["intent"]
        status = "answered" if intent == "chitchat" else "abstained"
        return {"answer": Answer(answer=DIRECT_MSG[intent][lang], status=status, lang=lang),
                "trace": self._step(state, f"direct:{intent}")}


def _defines_article(text: str, n: str) -> bool:
    """True when the text contains the article itself, i.e. its heading: "Article 12 -", "Art. 12 :",
    "Article 25. Les actes", "Art. 6.- Tout", "الفصل 12 ـ" (tatweel dash in the JORT).
    Case-sensitive on purpose: "l'article 12." is a reference, not the article."""
    heading = rf"(?:\bArticle|\bART(?:ICLE)?|\bArt\.)\s*{n}\s*(?:er\b\s*)?(?:\.?\s*[-–:]|\.\s+[A-ZÀ-Ý])"
    return bool(re.search(heading, text) or re.search(rf"الفصل\s*{n}\s*(?:-|–|ـ|:|\.)", text))


def build_pipeline(cfg: ExperimentConfig, **kwargs):
    """RAGPipeline (E0-E2) or AgentPipeline (E3), from the config."""
    if cfg.agent.enabled:
        return AgentPipeline(cfg, **kwargs)
    from app.pipeline import RAGPipeline

    return RAGPipeline(cfg, **{k: v for k, v in kwargs.items() if k in ("retriever", "generator")})
