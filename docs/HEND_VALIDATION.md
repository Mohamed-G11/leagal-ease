# Hend integration validation

## RAGAS continuation, 2026-12-17

The runner supports four RAGAS 0.4.4 metrics and separate retrieval, generation
and end-to-end wall times. E0, E1 and E2 have matching `hend-evaluation.yaml`
configs and share an index, generator, embedding and judge. E0 uses dense
retrieval, E1 hybrid retrieval, and E2 adds rewriting, reranking and compression.
Answer relevancy reuses the BGE-M3 embedding model. E2 retrieval time includes
rewriting, reranking and compression. Model loading and judging are excluded from
latencies. Compare the same completed IDs under similar runtime conditions.

Use the commands below for each configuration, with distinct output folders and
the same verified index fingerprint. Replace `dev_ids.json` with `all_ids.json`
and use new output folders for the full dataset. Runner version 2 refuses older
checkpoints because metric and timing definitions changed. Unanswerable cases
are excluded from RAGAS scores and require separate abstention assessment.

```powershell
cd backend
python -m app.evaluation.ragas_live --config ../experiments/E0_naive_rag/hend-evaluation.yaml --dataset ../data/sprint4-evaluation/seed.jsonl --ids ../experiments/E1_hybrid_rag/dev_ids.json --output ../eval_output_2/e0-ragas-v2 --corpus-fingerprint $env:LEGALEASE_INDEX_FINGERPRINT
python -m app.evaluation.ragas_report ../eval_output_2/e0-ragas-v2
```

The dataset has 100 unique IDs, 80 answerable cases and nonempty references for
those 80. This structural check does not establish legal correctness; mapping
candidates and citations require human review. The 16-case subset is diagnostic,
not representative or blinded.

On 17 December the isolated Docker Qdrant was started and reported no
collections. The host had approximately 0.74 GiB available after Docker startup.
No compatible index was found there, and no new ingestion or live evaluation
was performed under that memory constraint. Offline RAGAS tests use a fake judge
and embeddings and are not evaluation scores. The Colab notebook has since been
updated for E0, version 2 metrics, paired comparisons and MLflow, but has not
been executed in a Colab runtime. See `docs/RAGAS_DEMO.md` for launch steps. No
usable authorized cloud runtime was available in this session. No E0/E1/E2
RAGAS comparison is claimed.

## Colab continuation, 2026-12-14

`LegalEase_Final_Validation.ipynb` prepares a high-RAM Colab runtime, restores
the DVC data using Colab Secrets, starts isolated Qdrant, runs BGE-M3 ingestion
twice, checks a fingerprint of stored points, and runs the existing E1/E2
RAGAS runner in separate processes. It exports the actual logs, index evidence,
retrieval examples, checkpoints and comparison. GPU device and batch size settings
are adjusted for execution; the models and experiment methodology are retained.
Follow the notebook's first cell to configure secrets and inspect the exported
files before sharing them. A completed run still requires review of retrieval
relevance and any errors or excluded samples. The notebook has not yet been
executed in Colab; it does not establish ingestion or evaluation results.

On 2026-12-14 the local Qdrant health check passed and its collection list was
empty. Available host physical memory was 455,172 KiB, so model execution was
deferred to Colab. The local focused E0/E1/E2, mapping and evaluation checkpoint
suite passed 23 tests with one warning. PRs #21 and #25 each had both CI jobs
passing at heads `c1258da` and `25abc86`, respectively. GitHub's comparison
reported that these heads diverged (PR #25 was 42 commits ahead and one behind
PR #21); review integration rather than merging both blindly.

## Docker validation on 2026-12-13

Docker Engine 29.2.1 was reachable. An isolated Qdrant v1.20.0 container
`legalease-hend-qdrant` was started with its own named volume
`legalease_hend_qdrant_data` and host port 16333. `GET /healthz` returned
`healthz check passed`; `GET /collections` returned an empty list. No corpus
was indexed in this run: document, chunk and vector counts in this instance
are all zero. This does not supersede the historical parser-only counts below.

```powershell
docker run -d --name legalease-hend-qdrant -p 127.0.0.1:16333:6333 -v legalease_hend_qdrant_data:/qdrant/storage qdrant/qdrant:v1.20.0
Invoke-RestMethod http://127.0.0.1:16333/healthz
Invoke-RestMethod http://127.0.0.1:16333/collections
$env:QDRANT_URL = 'http://127.0.0.1:16333'
```

The `docker run` command is for first creation; use `docker start
legalease-hend-qdrant` if the container already exists. The host reported
8 logical processors, 8,218,300 KiB total and 972,268 KiB free physical
memory, and approximately 16.5 GB free disk before the image pull. Docker
reported 4,019,879,936 bytes of memory. With less than 1 GiB free host RAM,
BGE-M3 was not loaded and neither real ingestion nor E1/E2 was attempted.
Free memory and run the workloads sequentially before resuming; E2 additionally
needs its reranker. The existing fixed 16-question subset is diagnostic, not a
representative or blinded evaluation. No RAGAS scores, retrieval quality or
latency were measured in this run.

The local Ruff check passed. A full local pytest run was interrupted after it
stalled during startup under memory pressure; it is not a passing test result.
At the time of inspection, both CI jobs on PRs #21 and #25 had passed. PR #21
was reported mergeable but behind its base; its branch is not an ancestor of
the combined branch, so its integration needs review rather than an assumption
that merging both PRs is conflict-free.

The combined integration includes `main` through `8094d6e`. The three draft PRs are stacked:
data, ingestion, then mapping. The original Sprint 4 branch, local commits and
checkpoints are preserved. The team pipeline is unchanged.
PR #25 targets `main` as a combined draft so CI can check the complete series;
the smaller draft PRs remain available for focused review.

## Data

The DVC targets contain 62 PDFs, the original 100-question JSONL, and the
previous 2,736-chunk snapshot. On Windows, if DVC cannot write its machine-wide
cache, set `$env:DVC_SITE_CACHE_DIR = "$PWD/.dvc/tmp/site-cache"`. A fresh local
clone restored all three targets from a local rehearsal remote and `dvc status`
reported them up to date.

The default `dagshub` remote uses the repository endpoint following DagsHub's
documented S3 convention; the repository owner confirmed the endpoint in the UI.
Set authentication with the `--local` commands shown there; never commit
`.dvc/config.local`.

On 2026-12-13, both CI jobs passed on PRs #21 and #25. The stacked PRs #22–#24
did not have separate check runs. After credentials were configured, DVC 3.67.1
with dvc-s3 3.3.0 pushed 68 objects to DagsHub. A fresh Git checkout with its
own DVC cache pulled 68 objects and added 65 files; `dvc status` reported data
and pipelines up to date. Independent SHA-256 comparisons matched all 62 PDFs,
the evaluation file and both processed files (65 files total). The clone shared
local Git objects to save disk, but used an independent DVC cache and remote
pull. No credentials were committed.

## Corpus and mapping

The existing ingestion path recognizes French and Arabic article headings and
keeps `doc_id`, title, page, section, language and source filename. E1/E2 demo
configs use `legalease_hend_eval`, isolated from team collections. Set
`QDRANT_URL` to the Docker server before running. An existing collection is
upserted; removed or re-chunked documents can leave stale points. Use a new
isolated collection for a new corpus version and do not use `--recreate` on a
team collection.

From the repository root, with the team environment installed:

```powershell
cd backend
python -m app.ingestion.temp_ingest --pdf-dir ../data/sprint4-official-laws --config ../experiments/E1_hybrid_rag/hend-evaluation.yaml --inventory ../data/sprint4-inventory.csv
python -m app.evaluation.legal_mapping ../data/sprint4-evaluation/seed.jsonl ../data/sprint4-inventory.csv ../data/sprint4-processed/legal_chunks.jsonl ../data/mapping-candidates.jsonl --pdf-dir ../data/sprint4-official-laws
```

The ingestion command uses the inventory to put
the source URL and title into each chunk's metadata; all 62 PDFs have URLs in
that inventory. The team's Prefect parser currently records the source filename
and page, which can be looked up in the same inventory; it does not pass the
optional inventory into per-document parsing.

An offline parser-only pass with approximate word counts produced 2,902 chunks
from 57 of 62 PDFs; it used neither BGE-M3 token counts nor Qdrant. Scanned or
poorly extracted pages require review. The old 2,736-chunk snapshot is a
different parser output and is not evidence of a current index.

The mapping pass produced 28 single candidates, 24 ambiguous, 28 unresolved and
20 unanswerable rows. Candidate pages come from the older extraction snapshot,
and source/section matches do not prove legal correctness. No row has been
human-verified. After reviewing candidates, a reviewer can create a JSON
object mapping IDs to `{"doc_id": "...", "page": 1}` selections and pass
`--reviews <file> --retrieval-output <file>` to the mapping command. Only
selected candidates are exported in the team's evaluator format. Check that
document identifiers and pages correspond to the actual newly indexed corpus.

## RAGAS and MLflow

Install the existing `requirements-mlops.txt` when sufficient disk is available.
Rotate the exposed Groq key first. The runner uses RAGAS 0.4.4's modern metric
API and the team pipeline. It checkpoints each response, contexts and metric;
it stops on quota/errors and resumes with the same manifest. The supplied corpus
fingerprint must identify the actual Qdrant index, not just the source PDFs.
Use different output directories but the same judge and subset for E1 and E2.

```powershell
cd backend
python -m app.evaluation.ragas_live --config ../experiments/E1_hybrid_rag/hend-evaluation.yaml --dataset ../data/sprint4-evaluation/seed.jsonl --ids ../experiments/E1_hybrid_rag/dev_ids.json --output ../eval_output_2/e1-ragas --corpus-fingerprint $env:LEGALEASE_INDEX_FINGERPRINT
python -m app.evaluation.ragas_report ../eval_output_2/e1-ragas
python -m app.evaluation.ragas_live --config ../experiments/E2_advanced_rag/hend-evaluation.yaml --dataset ../data/sprint4-evaluation/seed.jsonl --ids ../experiments/E1_hybrid_rag/dev_ids.json --output ../eval_output_2/e2-ragas --corpus-fingerprint $env:LEGALEASE_INDEX_FINGERPRINT
python -m app.evaluation.ragas_report ../eval_output_2/e2-ragas
```

Repeat with the E2 demo config and a separate output directory. Supply the
rotated `GROQ_API_KEY` and the actual `LEGALEASE_INDEX_FINGERPRINT` in the
process environment. To log aggregate
results, set `MLFLOW_TRACKING_URI` to the DagsHub MLflow URI and provide
`MLFLOW_TRACKING_USERNAME` and `MLFLOW_TRACKING_PASSWORD` securely, then add
`--log-mlflow` to the report command. The report uses the existing `legalease-rag`
experiment; pass `--experiment NAME` to select another existing active experiment.
It will not create an experiment. Do not publish checkpoint files containing
questions, answers and contexts without reviewing them. No E1/E2 live RAGAS
scores have been verified yet. Answer relevancy and
retrieval metrics are not reported by this runner; retrieval needs reviewed
document/page labels.

The configurations share the 16 IDs, corpus, collection, generator, embedding,
judge and retrieval limits; E2 enables query transformation, reranking and
compression. E2 also requires its reranker model, which may need additional disk
space. No model download or live comparison was run under the current disk
constraint. On Windows, set `$env:PYTHONIOENCODING = 'utf-8'` before MLflow
commands to avoid a console encoding error when the client prints links.

On 2026-12-13, DagsHub MLflow read and write were verified in the existing
`legalease-rag` experiment. The [finished connectivity-only run](https://dagshub.com/Mohamed-G11/leagal-ease.mlflow/#/experiments/0/runs/204a21c472b94688963cca032ae0b639)
has the parameter `validation_type=connectivity_only`; it is not an evaluation.

The RAGAS 0.4.4 metric constructors and `ascore` signatures were checked in a
lightweight environment without making a provider request. That environment
does not contain the complete pinned team stack; install the full requirements
before a live run.

## Orchestration

The drift command compares non-content features (language, text and word counts,
and whether a section is present) using Evidently 0.7.23. It does not assess
the legal accuracy of the text and is not by itself a retraining decision:

```powershell
cd backend
python -m app.evaluation.corpus_drift --reference ../data/sprint4-processed/legal_chunks.jsonl --current $env:LEGALEASE_CURRENT_CHUNKS --output ../eval_output_2/corpus-drift
```

Set `LEGALEASE_CURRENT_CHUNKS` to the current snapshot path. A local Evidently
0.7.23 smoke test compared the 2,736-chunk snapshot with itself and found zero
drifted features. A deliberately synthetic shift of all four features reported
four drifted features. These exercise the report, not real-world drift. Reports
are in the ignored `eval_output_2/drift-self-check` and `drift-shift-check`
directories. Its `run` function can be called from a Prefect task without
changing the existing flow's gates.

The team's Prefect implementation was merged in PR #20. Its existing flow uses
corpus fingerprints, evaluation quality gates and registry promotion. The
optional adapter invokes that flow only when the drift share
meets the threshold. It requires a nonempty human-reviewed retrieval dataset,
`QDRANT_URL` and an isolated collection named `legalease_hend_*`; it disables
collection recreation, registration and promotion. Use a new isolated
collection for each changed corpus to avoid stale upserted chunks. It does not
create a scheduler; the team's existing Prefect flow owns orchestration.

```powershell
python -m app.evaluation.improvement --report ../eval_output_2/corpus-drift/corpus-drift.json --config ../experiments/E1_hybrid_rag/hend-evaluation.yaml --pdf-dir ../data/sprint4-official-laws --dataset $env:LEGALEASE_REVIEWED_DATASET --min-share 0.5
```

Set `LEGALEASE_REVIEWED_DATASET` to the reviewed retrieval JSONL. The adapter
was tested against the team's real Prefect flow in its local test harness, using
fake embeddings, temporary local Qdrant and fixture labels; registration was
disabled. It has not been run with Docker Qdrant or human-reviewed labels. A
drift alert is a prompt for review, not proof that reindexing will improve
retrieval quality.

The team's term "continuous training" here means scheduled corpus-change
detection, reindexing, evaluation and gated registry promotion. Neither the
existing flow nor this adapter fine-tunes BGE-M3 model weights.

## Five-minute demonstration

1. Show PR #25 and the passing CI checks; explain that it is a draft and the
   smaller PRs provide focused review.
2. Show `dvc remote list` and the three DVC targets. Explain the DagsHub push,
   independent-cache pull and 65 matching SHA-256 checks described above.
3. Open the connectivity-only MLflow run linked above, and distinguish it from
   a real evaluation run.
4. Open `eval_output_2/drift-self-check/corpus-drift.html` and the synthetic
   `drift-shift-check` report. Explain their 0/4 and 4/4 feature results.
5. Show the E1/E2 commands and shared fixed subset above. Explain that live
   scores require an isolated Qdrant index, available models and a rotated key;
   no scores have been fabricated.
