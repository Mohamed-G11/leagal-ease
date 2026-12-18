# LegalEase RAGAS demonstration

## Standalone three-example demo

The [small demo notebook](https://colab.research.google.com/github/Mohamed-G11/leagal-ease/blob/feat/corpus-drift/RAGAS_Small_Demo.ipynb)
uses three hand-written examples and is not an E0/E1/E2 evaluation. It only
requires the `GROQ_API_KEY` Colab Secret and exports a ZIP of actual results.
To upload a downloaded ZIP to the dedicated DagsHub MLflow experiment, use:

```powershell
python backend/scripts/upload_ragas_demo.py <path-to-zip> --env-file <path-to-local-env>
```

The local env file supplies `MLFLOW_TRACKING_USERNAME` and
`MLFLOW_TRACKING_PASSWORD`; do not commit it. The uploader logs the dataset,
available question scores and averages, source files and chart, and verifies
the uploaded metrics and artifacts. If the original run recorded its evaluated
Git revision and duration, provide `--evaluation-git-commit` and
`--evaluation-duration-seconds`. Otherwise these are recorded as unavailable,
not inferred from the current checkout. Model settings are identified as
inferred from the demo notebook when the archive does not record them.

## Evaluation overview

The full evaluation uses the same questions and corpus for three retrieval
strategies: **E0** uses dense embeddings, **E1** adds BM25, and **E2** adds query
rewriting, reranking and compression. The strategies share the generator and
judge. The fixed 16-question subset runs first; it is a diagnostic sample, not
a representative benchmark.

RAGAS measures **faithfulness** (whether the answer is supported by the
contexts), **answer relevancy** (whether the answer addresses the question),
**context precision** (the relevance of retrieved contexts), and **context
recall** (how well the contexts cover the reference answer). The evaluation
also records retrieval, generation and total response times. Automated scores
do not establish legal correctness; qualified reviewers must assess the
references and sources.

## Run the full evaluation

1. Open [the full evaluation notebook in Colab](https://colab.research.google.com/github/Mohamed-G11/leagal-ease/blob/feat/corpus-drift/LegalEase_Final_Validation.ipynb).
2. Select **Runtime → Change runtime type → GPU**. Create and enable the Colab
   Secrets `GROQ_API_KEY`, `DAGSHUB_USERNAME` and `DAGSHUB_TOKEN`. The DagsHub
   token must have access to the project's DVC storage and MLflow experiment.
3. Select **Runtime → Run all** and keep the session open. The notebook clones
   the branch, installs dependencies, retrieves the data, starts an isolated
   Qdrant instance, indexes the PDFs once with BGE-M3 and runs E0, E1 and E2.
4. Review the table, charts and run in the DagsHub MLflow experiment
   `legalease-rag`. Download the ZIP when prompted. It contains answers and
   passages, so inspect it before sharing.

The comparison table uses only questions scored across all three systems.
Compare `complete_or_excluded` with `expected_cases`: if they differ, the
results are **partial**. `paired_scored_cases` is the number of questions in
the shared averages. Questions without a usable reference answer are excluded
from RAGAS scores and require separate abstention review. If Groq reaches its
quota, wait for the quota to reset and rerun the evaluation cell in the same
session. The checkpoints allow the work to resume. Then rerun the comparison,
MLflow and download cells.

To run all 100 questions after the diagnostic subset, change `IDS_FILE` to
`ROOT / "experiments/E1_hybrid_rag/all_ids.json"`, select a new `OUTPUT_PREFIX`,
and rerun from that cell. The required time and quota may be substantial. Colab
runtimes are temporary: a new runtime requires a new index and does not restore
downloaded checkpoints automatically.
