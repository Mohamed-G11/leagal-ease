# Sprint 4 integration progress — 28 November 2026

The correct team repository is Mohamed-G11/leagal-ease. A separate checkout at
main commit 71779de contains the E0, E1 and E2 configurations and the shared
RAGPipeline. The original LegalEase-Tunisia checkout and its DVC cache remain
intact. See SPRINT4-RECOVERED-PROGRESS.md for recovered work.

The recovered 62 official-source PDFs and 100-question dataset were copied into
separate sprint4 directories and DVC-versioned locally in this checkout. The
original DVC status reported all targets up to date. The release dataset's
structural validation reported 100 questions, 80 answerable, 20 unanswerable,
15 Darija, 81 French and 4 Arabic. This does not verify each answer against its
cited provision. Eleven PDFs still have no native-text chunks; OCR quality and
full grounding review remain open.

backend/app/evaluation/sprint4_team.py connects the recovered RAGAS scorer to
the configured team retriever and generator and records model identifiers,
dataset hash, per-question predictions and scores in local MLflow. The scorer
excludes unanswerable cases and empty contexts from these three RAGAS metrics.
A live run has not been completed or validated: the team uses Groq and Qdrant,
and a Groq key, indexed corpus and team runtime dependencies were not present
in the inspected environment. No measured scores are claimed.

The team's existing retrieval evaluator expects doc_id and page labels; the
recovered dataset provides URLs and provisions instead. Do not run that
retrieval evaluator on the dataset until cited documents and pages have been
verified and mapped. DagsHub credentials and an explicitly configured DVC
remote remain outstanding. No push was made.

Verification: original Sprint 4/parser tests passed (6); the team adapter contract test passed (1). Team Qdrant and Groq client packages were installed in the separate environment. The RAGAS dependency stack and BGE-M3 index remain to be prepared there.

Further recovery: data/sprint4-processed is a local DVC snapshot of the 2,736 recovered chunks and extraction report; backend/app/ingestion/sprint4_parser.py preserves the parser. A literal URL-and-section-label check matched 26 of 80 answerable rows; mismatches include compound citations and differently formatted or unavailable section labels, so this is a mapping diagnostic, not a grounding score. The evaluation dependency installation was interrupted before completion because drive C had approximately 2.5 GB free; BGE-M3 and a Qdrant index also require storage. Groq credentials were not found in the inspected environments.

## Sprint 4 Chroma integration — 29 November 2026

The `sprint4_chroma` team pipeline configuration uses a separate local Chroma collection and the cached multilingual MiniLM model. The index contains 2,736 chunks and checks corpus SHA-256 `2c04803281e11807d74dab7ae270fef6fafd1ad08bd361cadffc505b48bba4fe`; it does not replace the historical collection. French and Arabic queries both returned passages from the new corpus. A French startup query ranked a company-code passage above the startup law, indicating a retrieval quality limitation.

The dataset remains unchanged. There are 162 chunks with no section label (145 French, 17 Arabic); 54 belong to the decree containing an activity-classification annex. The diagnostic `python data/sprint4_diagnostics.py` lists all literal citation mismatches and candidate labels for human verification. For example, `Article 2` and `Art. 2` differ literally, while reform citations often contain compound references. Candidates do not establish legal correctness or grounding.

The evaluator uses the team pipeline and a Groq judge through the OpenAI-compatible endpoint, with local MiniLM embeddings for RAGAS. It reads `.env` at the repository root or the file passed with `--env-file`. Run from the backend directory with an environment containing the existing project and evaluation dependencies:

```
python -m app.evaluation.sprint4_team --config ../experiments/sprint4_chroma/config.yaml --dataset ../data/sprint4-evaluation/seed.jsonl --judge <distinct-groq-model> --tracking-path ../.eval-runs --env-file ../.env
```

No Groq key was present in the workspace or process environment during this work. Live generation and RAGAS scores therefore remain unmeasured; the 20 unanswerable cases are excluded from the three RAGAS metrics and require separate abstention assessment. The original dataset and recovered corpus were not modified.

## Evaluation in progress — 29 November 2026

Groq generation is working. The previously selected judge `llama-3.3-70b-versatile` was unavailable to this account; the replacement judge is `qwen/qwen3.8-27b`. A one-question smoke test using the prior judge settings yielded faithfulness 0.60, response relevancy 0.725 and context precision 0.20. These are not full-dataset metrics or directly comparable with the baseline in progress.

Qwen was then tried with 900 maximum output tokens and `reasoning_effort=none`, but its account output-token limit rejected larger requests and some responses still truncated. Seven complete Qwen cases and a partial case are preserved under `eval_output_2/`. The final baseline instead uses the distinct available judge `openai/gpt-oss-20b`, with 2,500 maximum output tokens and low reasoning effort; it completed a one-case pilot. Because the generator is `openai/gpt-oss-120b`, the two models share a family, which is a potential judge bias. This judge and its settings must remain the same for the second run. Each baseline case is checkpointed in `eval_output_2/baseline20b/`; the manifest pins the corpus, dataset, config, model and judge settings. Resume the same run from `backend`:

```
python -m app.evaluation.sprint4_checkpoint --config ../experiments/sprint4_chroma/config.yaml --dataset ../data/sprint4-evaluation/seed.jsonl --judge openai/gpt-oss-20b --output ../eval_output_2/baseline20b
```

The runner saves raw answers, citations and retrievals before scoring, retries transient request errors, and saves each metric separately. Some RAGAS failures appear as missing values rather than exceptions; those are retried and explicitly reported, not treated as zero. Use `python -m app.evaluation.sprint4_report ../eval_output_2/baseline20b` for interim per-language counts and source-URL retrieval checks; source URL matches do not prove provision accuracy or answer grounding. A complete baseline, a results-based change, and a comparable second run are still pending.

The Groq account hit the judge's 200,000-token rolling daily quota after 53 completed cases, including 20 unanswerable cases that are excluded from the three RAGAS metrics. RAGAS now propagates rate-limit exceptions to the checkpoint runner, which respects Groq's retry delay and keeps prior case and metric records. The baseline was resumed; quota replenishment can make completion take many hours. `interim_report.json` is explicitly partial and includes an in-progress 54th case. Do not present its aggregate metrics as full-run results.

Citation diagnostic: `tn-077` cites Article 30 quinquies of the 2025 reform. Its text appears in the preserved export under `Article 30 quater` because the parser did not recognize the French `quinquies` suffix. The recovered parser now recognizes `quinquies`, `sexies`, and `septies`; a regression test and a fresh in-memory extraction of the original PDF detected a separate quinquies section. The 2,736-chunk snapshot and the active evaluation index remain unchanged, so this correction is not reflected in the current baseline.

The structured review `data/sprint4_citation_review.py` examines all 54 literal label mismatches. After normalizing article abbreviations and compound amendment references, 53 have at least one candidate chunk with a corresponding section label in the cited source; `tn-077` has the provision text but no corresponding label in the preserved corpus. The candidate mapping does not verify subparagraphs, legal validity, answer correctness, or grounding. The per-case review is stored in ignored `eval_output_2/citation_review.json`; the original evaluation data is unchanged.

Preliminary case inspection, not a full-run conclusion: for `tn-001`, the retrieved top passage is Article 20 of the startup law, while the reference points to Article premier, which is absent from the top five. The generated answer treats the Article 20 customs status as an objective of the law; the passage also runs into text from the following law in the gazette. The one-case judge gave this answer faithfulness 1.0, illustrating why an automated score alone does not establish provision accuracy or legal grounding.

Preliminary language inspection: in the first 54 saved cases, the seven answerable Darija questions were all passed through the dense retriever without query rewriting, and their answers were tagged `ar` by the generator's Arabic-script language detector. None of those seven retrieved the exact reference URL in the top five. This URL diagnostic can undercount relevant parallel editions: for example, `tn-012` retrieved an Arabic version of the 2025 reform while its reference URL is the French gazette. Neither observation by itself measures provision-level accuracy. Full-run conclusions and any retrieval change remain pending.

An initial full test collection exposed fragments of the Groq key in settings validation diagnostics because required test settings were missing. Settings errors now hide input values and tests use dummy credentials. Rotate the key after evaluation. After installing the missing test dependencies, the full suite passed (242 tests, 12 warnings); seven focused checkpoint and report tests also passed after additional tests were added.
