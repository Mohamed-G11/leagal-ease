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
