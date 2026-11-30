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

## Deadline-oriented evaluation work — 29 November 2026

The 100-question baseline remains in progress in `eval_output_2/baseline20b/`; do not discard or restart it while its process is running. At the recorded snapshot, 53 cases were complete (33 answerable, 20 unanswerable) and case `tn-054` was partially scored. `partial_report_20261129.json` contains the 54-case partial report and flagged cases. Its aggregates are not full-dataset results. The existing generator and judge are unchanged; the replacement judge is `openai/gpt-oss-20b` (low reasoning, 2,500 output tokens), and the generator is `openai/gpt-oss-120b`. Shared model family can bias judging. The 20 unanswerable questions are excluded from RAGAS metric means.

Before the daily limit, checkpoint modification times indicate a median of 45.1 seconds per case for cases 1–16 and 36.2 seconds for cases 37–53. These are unconstrained case-to-case intervals, not a valid current ETA. The 200,000-token rolling daily judge quota was exhausted after roughly 33 answerable scores plus prior pilot usage. A rough 6,000 tokens per answerable case would put the remaining 47 scores at about 282,000 tokens, or roughly 34 hours at 200,000 tokens per day if quota replenishment and token usage were uniform. This is an order-of-magnitude planning estimate, not a guaranteed completion time; bursty rolling resets, retries, other account usage, and changed per-case token counts can make it substantially different. A full second RAGAS run would consume additional quota and cannot yet be promised by Thursday.

Frozen development selection: `experiments/sprint4_chroma/dev_ids.json` contains 16 questions, including 14 answerable and two unanswerable, with French, Darija, Arabic, simple and compound references. It was selected using identifiers and metadata, but two included examples had already been inspected; it is not a blinded or statistically representative sample. The remaining 84 questions are held out from configuration selection; some were already processed by the baseline, so this is not an untouched evaluation in the chronological sense. The original dataset remains intact. Materialize the subset without overwriting an existing different file with `python -m app.evaluation.sprint4_dev ../data/sprint4-evaluation/seed.jsonl ../experiments/sprint4_chroma/dev_ids.json ../eval_output_2/dev_dataset.jsonl` from `backend`.

On this subset, the original dense retriever returned the exact cited source URL in the top five for 10/14 answerable questions and a normalized provision-label candidate for 5/14. A standard-library BM25-style lexical-only diagnostic, using the same corpus and top-five cutoff, produced 12/14 and 10/14 respectively; its raw chunk IDs are in `eval_output_2/dev_lexical_results.json`. For the two Arabic questions, the candidate-label counts were 0/2 dense and 2/2 lexical. For the two answerable Darija questions, both methods missed the exact cited URL. The source check can miss equivalent language editions, and a label match does not verify a subparagraph, citation correctness, grounding, or answer quality. The lexical probe is an experimental retrieval diagnostic, not an integrated production configuration and not a RAGAS comparison; no improvement in generated answers has been established. The missing quinquies label in the preserved corpus is one known source of a provision-label miss.

`sprint4_compare.py` now rejects different case IDs, question text, references, answerability or language even when dataset hashes and counts agree. `sprint4_checkpoint.py` redacts configured credentials from Python logging messages and suppresses exception details at its command-line boundary; tests always use dummy credentials. This does not retroactively change the already-running process or protect arbitrary third-party direct writes. The key was disclosed earlier in the session; rotate it after the run. Full backend tests passed with the team interpreter and the existing Tunisia dependency path: 254 passed, 12 warnings. After the final diagnostic test was added, the affected checkpoint/report/probe tests passed: 13 passed.

Pending: finish baseline when quota permits; integrate and evaluate a justified candidate using the actual pipeline; compare development configurations with identical judge and generator settings; evaluate the held-out questions and, if quota permits, the full final dataset. Do not describe the retrieval-only probe as a before/after RAGAS evaluation.

## Quota continuation — 30 November 2026

The user chose to continue at the current quota. The original baseline process is still retrying rate limits; it has not been restarted. At approximately 04:54 Paris time, 55 case files were present: 34 answerable cases had all three RAGAS scores, 20 unanswerable cases had been processed, and `tn-055` had two scores. A fresh partial report is saved as `eval_output_2/baseline20b/partial_report_20261130.json`. Case `tn-054` completed at 22:17 local time on 29 November and `tn-055` was last saved shortly afterwards, so actual progress is much slower than the earlier uniform-replenishment estimate. The remaining duration cannot be estimated reliably from these sparse completions; the previous 34-hour figure is not a dependable forecast. Continue preserving all checkpoints and distinguish partial from full results.
