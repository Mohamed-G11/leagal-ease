# E3 — Agentic RAG with LangGraph (Wiem, Sprint 5)

```
analyze ──legal──► retrieve ──► grade ──relevant──► follow_refs ──► generate ──► verify ──ok──► END
   │                  ▲            │                                  ▲            │
   │                  └─ rewrite ◄─┘ nothing relevant (≤ max_retries)  └─ regenerate ┘ no verified citation
   ├─chitchat──► direct ──► END                                          (≤ max_regenerations, strict prompt)
   └─out_of_scope──► direct ──► END            grade / verify give up ──► abstain ──► END
```

| Node | What it does | Cost |
|---|---|---|
| `analyze` | One `gpt-oss-20b` call: language (incl. Darija), intent (legal / chitchat / out_of_scope), standalone FR + MSA rewrites using the conversation history | 1 LLM call |
| `retrieve` | E2 retrieval (hybrid multi-query, reranker, compression) with the agent's queries | — |
| `grade` | Keeps chunks with reranker probability ≥ `grade_threshold` (the reranker is the grader: no LLM call) | — |
| `rewrite` | Nothing relevant → 2 alternative legal queries, then search again (≤ `max_retries`) | 1 LLM call |
| `follow_refs` | Chunks citing "article 12" / "الفصل 12": fetches that article in the same document (≤ `max_references`). Headings detected: 37/37 Loi 2002-32, 62/65 Loi 2018-52, 20/22 décret 2018-840 (AR) | — |
| `generate` | Same generator as E0–E2 (history, citations, abstention) | 1 LLM call |
| `verify` | Drops citations whose quote is not in the cited chunk (≥ 80 % of words, every number must match). None left → regenerate once with a stricter prompt, then abstain | — |
| `direct` / `abstain` | Canned answers in the user's language | — |

Files: `backend/app/agents/graph.py` (`AgentPipeline`, `build_pipeline`), `backend/app/agents/llm_tools.py`,
`experiments/E3_agentic_rag/` (config + 2 ablations + `run_e3.bat`), `backend/tests/test_e3.py`.

`build_pipeline(cfg)` returns `AgentPipeline` when `agent.enabled`, else `RAGPipeline`; used by the API,
the registry model and the evaluation. Thread-safe: each request has its own graph state.
Evaluation with `--generation` adds `agent_retry_rate`, `agent_regeneration_rate`, `agent_refs_followed_rate`,
`mean_confidence`, and the path of each question in `generation_results.jsonl`.
