@echo off
REM Run from backend\ with the venv activated, GROQ_API_KEY and DagsHub variables set.
REM Uses the E1 index (legalease_e1). E3's value is in generation metrics: always --generation.
set DS=..\data\evaluation\seed.jsonl
set E3=..\experiments\E3_agentic_rag
python -m app.evaluation.run_experiment --config %E3%\config.yaml           --dataset %DS% --generation
python -m app.evaluation.run_experiment --config %E3%\ablation_no_refs.yaml  --dataset %DS% --generation
python -m app.evaluation.run_experiment --config %E3%\ablation_no_retry.yaml --dataset %DS% --generation
echo Compare with E2_advanced_fast_gen on DagsHub. Register when ready: add --register --promote to the first line.
