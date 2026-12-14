# LegalEase-RAG

[![CI](https://github.com/Mohamed-G11/leagal-ease/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Mohamed-G11/leagal-ease/actions/workflows/ci.yml?query=branch%3Amain)

A retrieval-augmented assistant for Tunisian legal texts and administrative procedures (startup creation, RNE,
CNSS). It answers in French, English, Arabic or Tunisian Darija **from the indexed documents, with the sources
cited**, and says so when the documents do not contain the answer. It gives legal information, not legal advice.

University capstone project, AI Engineering course.

## Features

- **Cited answers.** Each answer lists its sources (document, page, quoted passage), and abstains rather than guess.
- **Retrieval experiments** selected by config: E0 dense, E1 hybrid (dense + BM25, the default), E2 advanced
  (query rewriting, reranking, compression), [E3](docs/README_E3.md) agentic graph in LangGraph on top of E2 (routing,
  grading, one new search if nothing is relevant, citation check).
- **Chat page** (`/chat`) with conversation history (search, rename, delete), citations, a confidence line, thumbs
  up/down, and right-to-left Arabic. A floating widget on other pages shares the conversations, and a separate
  welcome bot answers visitors who have no account.
- **Procedure tracking:** step-by-step timelines, deadlines and reminders, document uploads, teammates, admin pages.
- **Model registry:** the API serves the `champion` pipeline from MLflow and switches without a redeploy.
- **MCP server:** the corpus as tools for any MCP client (demo with the MCP Inspector).
- **Operations:** request log, user feedback, Prometheus metrics, Grafana dashboard, email alerts, Langfuse traces, CI, image
  publishing, staging and prod environments with automatic rollback.

## Architecture

```mermaid
flowchart LR
    subgraph ingestion[Ingestion]
        PDF[Legal PDFs] --> CHUNK["Chunk and embed<br/>BGE-M3 + BM25"]
    end
    CHUNK --> QD[(Qdrant)]

    subgraph retrieval["Retrieval, chosen by config"]
        E0[E0 dense]
        E1["E1 hybrid<br/>(default)"]
        E2["E2 rewrite, rerank,<br/>compression"]
        E3["E3 agentic graph<br/>(LangGraph)"]
    end
    QD --> E0 & E1 & E2 & E3

    subgraph api[FastAPI]
        PIPE["RAG pipeline<br/>or E3 agent"] --> GEN[Generator]
    end
    E0 & E1 & E2 & E3 --> PIPE
    GEN <--> GROQ[["Groq LLM"]]

    FE["React frontend"] <--> api
    api <--> PG[(PostgreSQL)]
    REG["MLflow model registry<br/>(DagsHub)"] -- champion --> api
    PROM[Prometheus] -- scrapes /metrics --> api
    GRAF[Grafana] --> PROM
    api -- traces --> LF[Langfuse]

    subgraph cicd[CI/CD]
        GHA["GitHub Actions<br/>lint, test, build"] --> GHCR["GHCR<br/>API and frontend images"]
    end
    GHCR -- "deploy script" --> ENV["staging, then prod"]
```

Deployment is described in [Deployment](#deployment).

## Quick start

You need Docker, about 8 GB of free disk space, a [Groq API key](https://console.groq.com) and the PDF documents
to index (they are not in the repository).

```bash
cp .env.example .env        # set SECRET_KEY, GROQ_API_KEY and the PostgreSQL password (see Configuration)
docker compose up -d --build
```

| What | Address |
|---|---|
| Web app | `http://localhost:5173` |
| API and Swagger UI | `http://localhost:8000/docs` |
| Health | `http://localhost:8000/health` |
| Prometheus | `http://localhost:9090` |
| Grafana | `http://localhost:3000` (needs `GRAFANA_ADMIN_PASSWORD`) |

Every port is bound to `127.0.0.1`: other machines on the network cannot reach the services.

### First start

1. **Build.** Building the images takes about 10 minutes the first time.
2. **Model download.** The embedding model (BGE-M3, about 2.3 GB) is downloaded into the `hf_cache` volume. Until it
   is there, `/health` says `"pipeline": "loading"` (about 15 minutes on our connection; later starts take under a
   minute). Follow it with `docker compose logs -f api`.
3. **Migrations** are applied automatically each time the API container starts.
4. **Ingestion.** Put the PDFs in `data/raw/` and index them into the Docker Qdrant, once:

   ```bash
   docker compose run --rm --no-deps -v "${PWD}/data/raw:/srv/data/raw:ro" api \
     python -m app.ingestion.temp_ingest --pdf-dir /srv/data/raw --config /srv/experiments/E1_hybrid_rag/config.yaml
   ```

   (PowerShell: put it on one line. Git Bash: prefix it with `MSYS_NO_PATHCONV=1`.) **This replaces the collection**
   named in the config. Until it exists, `/health` says `"qdrant": "empty"` and the chat returns HTTP 503.
5. **Account.** Sign up in the web app. Optional:

   ```bash
   docker compose exec api python -m scripts.seed_procedure          # procedure templates for the timeline
   docker compose exec api python -m scripts.make_admin <username>   # admin rights
   ```

`/health` should then report `"status": "ok"`.

## Deployment

| Environment | Runs | Web | API | Qdrant | Configuration |
|---|---|---|---|---|---|
| dev | your working copy, built locally (`docker compose up -d --build`) | 5173 | 8000 | 6333 | `.env` |
| staging | published images, by tag | 5273 | 8100 | 6433 | `.env.staging` |
| prod | published images, by tag | 5373 | 8200 | 6533 | `.env.prod` |

Everything runs on one machine, bound to `127.0.0.1`. Staging and prod have their own containers, PostgreSQL,
Qdrant, uploads, database password and `SECRET_KEY`. They share the model cache (weights only) and, if you choose,
the Groq key and the Langfuse project (traces are labelled `staging` or `prod`). Neither runs Prometheus,
Grafana or MCP: the dev Prometheus watches them ([Alerts](#alerts)).

**Memory** (measured with E1, after one question). Each API uses about 0.85 GB of its own, plus 1.3 GB of model file
that the system keeps in its file cache. Environments read that file from the same volume, so it should be loaded
once. `docker stats` leaves it out and shows under 1 GB. Allow about 4 GB for staging and prod together, their
databases included, and stop dev (`docker compose stop`) if memory is short. E2 was not measured and needs more.

**Model registry.** MLflow is off in staging and prod: they serve the `RAG_CONFIG` of their image, so a tag decides
everything and a rollback is complete. **Show the registry (champion alias, reload) in dev.**

### The path of a change

1. A pull request is merged into `main`. CI has run on it.
2. CD publishes `ghcr.io/mohamed-g11/leagal-ease-api` and `-frontend`, tagged with the commit SHA and `latest`, then
   moves the `staging` tag of the API image to that commit.
3. Staging receives the SHA, by hand or with `watch`.
4. After checking staging, `promote` puts the same images in prod.

GitHub Actions cannot reach your machine, so staging pulls: nothing from outside can start a command on it.

### First setup

You need Docker, Python 3.11 and a clone of the repository. The commands are for PowerShell; elsewhere, replace
`.\deploy\deploy.ps1` with `python deploy/deploy.py`. If Windows refuses to run the script, use
`powershell -ExecutionPolicy Bypass -File .\deploy\deploy.ps1 ...`.

1. **Images.** The API package is public. GitHub usually creates a new package as private: after the first CD run,
   open the `leagal-ease-frontend` package settings on GitHub and make it public. To keep it private instead, run
   `docker login ghcr.io -u <user>` once with a token that has only `read:packages`. Never put it in a file of the
   repository.
2. **Settings.** Create `.env.staging` and `.env.prod` (git-ignored) from their `.example` templates, with random
   passwords. Then open each and set `GROQ_API_KEY`:

   ```powershell
   .\deploy\deploy.ps1 init staging
   .\deploy\deploy.ps1 init prod
   ```

3. **Index.** Each environment has an empty Qdrant. Copy the dev index into it, with the dev Qdrant running:

   ```powershell
   docker compose start qdrant       # dev Qdrant only
   .\deploy\deploy.ps1 seed staging
   .\deploy\deploy.ps1 seed prod
   ```

   `seed` replaces the `legalease_e1` collection of the target. If an image uses another collection, pass
   `--collection` and index it first.

### Deploy, promote, roll back

```powershell
.\deploy\deploy.ps1 deploy staging <commit sha>   # a short SHA works in a clone that has the commit
.\deploy\deploy.ps1 promote                       # staging's current tag to prod
.\deploy\deploy.ps1 rollback prod                 # back to the previous tag
.\deploy\deploy.ps1 status                        # tags and health of both
```

`deploy` pulls the images, backs up the database, runs the migrations with the new image, starts it and runs a smoke
test:

- `/health` must report PostgreSQL, Qdrant, pipeline and Groq key all good (the status code alone is not enough:
  it is 200 even when the pipeline has failed). It waits up to `--timeout` seconds, 900 by default, because the very
  first start downloads the model.
- A login with an unknown user must be refused (`/api/v1` routing and database).
- The web app must answer and point at this environment's API.

It never calls the chat or Groq, so it does not prove the Groq key works: ask one question in staging before
promoting.

**If the smoke test fails**, the script prints the API's last log lines, restarts the previous tag, tests it, and
exits with code 1. A first deployment that fails is stopped. **If the migration fails**, nothing is restarted and
the running version stays.

**Promotion rule.** Prod only accepts a tag recorded as having passed staging on this machine, with the same image
digests. `promote` takes staging's current tag; `deploy prod <tag>` accepts any tag that passed.

The record is in `deploy/state/<environment>.json` (current tag, previous tag, tags that passed or failed). It is
local and git-ignored: deploy from one machine.

To stop an environment: `docker compose -p legalease-staging stop`. Start it again with `... start`.
Do not use `down -v`: it deletes the database and the index.

### Automatic staging

```powershell
.\deploy\deploy.ps1 watch staging                  # checks every 5 minutes (--interval seconds)
.\deploy\deploy.ps1 watch staging --once           # one check, for Windows Task Scheduler
```

It deploys each new `main` build once, with the same smoke test and rollback. A build that failed is not retried:
deploy it by hand after fixing the cause. Watching means running whatever is merged into `main`, so keep reviews on
pull requests. Prod is never automatic.

A self-hosted GitHub runner was rejected: on a public repository, a pull request from a stranger could run code on
the machine that holds the env files.

### Database migrations and rollback

**Migrations are forward-only.** A rollback changes the images and leaves the schema as it is. It runs no
`alembic` command: an older image does not know newer revisions.

So every migration must be **additive**, such that the previous release still works on the new schema:

- Allowed: a new table, a new column that is nullable or has a server default, a new index.
- Not in one release: dropping or renaming a column or table, changing a type, adding a constraint that old code
  breaks. Do it in two releases: first add the new shape and stop using the old one, remove it later.

Nothing enforces this rule: check it in review. A migration that breaks it can make the rolled-back release fail,
and the smoke test only covers a small part of the API.

**Backups.** Before migrating a running environment, `deploy` saves a dump in `deploy/backups/<environment>/`
(the last 10 are kept). They contain user data. Restoring one **loses everything written since**, so it is a last
resort, done by hand:

```powershell
docker compose -p legalease-prod stop api
docker cp deploy\backups\prod\<file>.dump legalease-prod-postgres-1:/tmp/restore.dump
docker exec legalease-prod-postgres-1 sh -c 'pg_restore --clean --if-exists --single-transaction -U "$POSTGRES_USER" -d "$POSTGRES_DB" /tmp/restore.dump'
docker compose -p legalease-prod start api
```

Rollback does not restore the Qdrant index or uploaded files.

## Configuration

Everything is read from `.env` at run time; it is never committed or copied into an image. Compose replaces
`DATABASE_URL` and `QDRANT_URL` with the container addresses, so those two only matter when running from source.

| Variable | Needed | Meaning |
|---|---|---|
| `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_DB` | yes | Credentials and database of the PostgreSQL container |
| `DATABASE_URL` | from source | Must start with `postgresql+psycopg2://`, host port **5433** |
| `QDRANT_URL` | from source | `http://localhost:6333`. Empty means a local `qdrant_local/` folder |
| `SECRET_KEY` | yes | Signs the login tokens. Use a long random value |
| `ALGORITHM`, `ACCESS_TOKEN_EXPIRE_MINUTES` | no | Token signature (`HS256`) and lifetime (30 minutes) |
| `GROQ_API_KEY` | yes | LLM calls |
| `RAG_CONFIG` | no | Experiment config served, default `experiments/E1_hybrid_rag/config.yaml` |
| `RESEND_API_KEY`, `RESEND_FROM_EMAIL` | no | Deadline reminder emails |
| `MLFLOW_TRACKING_URI` | no | Model registry (DagsHub: `https://dagshub.com/<user>/<repo>.mlflow`). Empty serves `RAG_CONFIG` |
| `MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD` | with the registry | DagsHub user name and access token |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` | no | Tracing is on only when both are set |
| `LANGFUSE_BASE_URL` | no | Langfuse region or server shown with your keys |
| `LANGFUSE_CAPTURE_TEXT` | no | `true` also sends question, answer and prompt text to Langfuse |
| `GRAFANA_ADMIN_PASSWORD` | for Grafana | Password of the `admin` user, stored at Grafana's first start |
| `FRONTEND_PORT` | no | Host port of the web app, default 5173 |
| `VITE_API_URL` | no | API address for the frontend when it is built from source |
| `API_URL` | no | API address given to the frontend container when it starts |

## Using the API

Swagger UI is at `http://localhost:8000/docs`. The chat endpoints need a login token.

- `POST /api/v1/chat` returns the whole answer as JSON, with citations (used by the chat page and widget). Each citation has
  a `number`: the `[n]` that refers to it in the answer text, or `null` when unknown.
- `POST /api/v1/ai/chat/stream` sends the answer as server-sent events.
- `GET /api/v1/ai/conversations?limit=` lists the user's conversations, most recently used first (20 by default,
  100 at most). `GET`, `PATCH` (title) and `DELETE` act on one of them.
- `POST /api/v1/ai/feedback` rates an answer: send `rating` (`up` or `down`) and the `message_id` of the answer.
- `POST /api/v1/ai/chat/public` is the welcome bot: no login, 10 requests per minute per address.

Follow-up questions work within a conversation: its last messages (`llm.max_history_messages` in the served config,
6 by default) are sent to the model as context, without failed exchanges and without the `[n]` markers of past
answers. Facts must still come from the retrieved sources. The `history` field of the stream endpoint is ignored.
Until the pipeline and the index are ready, the chat returns HTTP 503.

### Which model is served

With `MLFLOW_TRACKING_URI` set, the API serves the version of `legalease-rag` that has the `champion` alias in the
MLflow Model Registry (see [docs/README_REGISTRY.md](docs/README_REGISTRY.md)). It serves the `RAG_CONFIG` file
instead when the variable is empty, the registry is unreachable, there is no champion, or the model cannot be loaded.
`/health` says which: `"model": {"source": "registry", "version": "3", "config": "E1_hybrid_rag"}`.

After moving the alias, switch the running API with an admin token (no restart or redeploy):

```bash
curl -X POST http://localhost:8000/api/v1/admin/rag/reload -H "Authorization: Bearer <admin token>"
```

- If the new champion cannot be loaded, the current model keeps serving and `message` says why.
- A registry model runs the code it contains: give write access to the registry only to people you trust.
- The API runs its own `app` code, so a new version changes the experiment config, not the code.
- The new version's collection must already be indexed in Qdrant.

## MCP server

The corpus is also available as [Model Context Protocol](https://modelcontextprotocol.io) tools, for the MCP
Inspector or any MCP client.

| Tool | Returns | Limits | Calls Groq |
|---|---|---|---|
| `search_legal_texts(query, k, lang?)` | passages with document, page and score | `k` 1–10, query ≤ 1000 characters | E2 only |
| `ask_legal_question(question)` | answer, cited sources, confidence | ≤ 4000 characters, 10 per minute | yes |
| `get_document_page(doc_id, page)` | the indexed passages of one page | one page per call | no |
| `list_documents()` | documents with ids, languages and page counts | none | no |

With E1 (the default) `score` is a reciprocal rank fusion score: it ranks passages and is not a similarity.
`lang` is `fr`, `ar` or `en`.

The server loads its own pipeline, like the API (registry champion, else `RAG_CONFIG`), so it uses its own memory
(about 900 MB) and does not need the API. It connects at once and loads the model in the background: until it is
ready, tools answer "still loading, retry". A model switch (`/admin/rag/reload`) does not reach it: restart it.

### Before you start

- The project installed as in "Running from source", and `.env` filled in, with `QDRANT_URL=http://localhost:6333`
  and `GROQ_API_KEY`. The server reads `.env` itself: **no client configuration needs a key.**
- The **Qdrant server** with the index (`docker compose up -d qdrant postgres`). A local index is never used.
- For the Inspector: Node.js 22.23.4+ or 24.22.1+.

### Demo with the MCP Inspector

**Over stdio** (the Inspector starts the server). From the repository root:

```bash
npx @modelcontextprotocol/inspector@2.17.0 .venv/Scripts/python.exe backend/scripts/run_mcp.py
# Linux / macOS: .venv/bin/python
```

Open the address it prints, connect the server, open **Tools**, pick a tool, fill in its fields and press **Execute
Tool**. In the first half minute or so the answer is "still loading": execute again.

**Over streamable HTTP** (a compose service, off by default):

```bash
docker compose --profile mcp up -d --build mcp        # http://127.0.0.1:8001/mcp
npx @modelcontextprotocol/inspector@2.17.0 --transport http --server-url http://127.0.0.1:8001/mcp
```

Or from the command line:

```bash
I="npx @modelcontextprotocol/inspector@2.17.0 --cli http://127.0.0.1:8001/mcp"
$I --method tools/list
$I --method tools/call --tool-name list_documents
$I --method tools/call --tool-name search_legal_texts --tool-arg "query=durée du label Startup" k=3 lang=fr
$I --method tools/call --tool-name get_document_page --tool-arg doc_id=article_la_startup_en_droit_tunisien page=2
$I --method tools/call --tool-name ask_legal_question --tool-arg "question=Quelle est la durée du label Startup ?"
```

The command line only calls tools over HTTP: over stdio each command starts a new server, which is still loading.

The HTTP service has **no login** and is bound to `127.0.0.1`. Do not expose it. Without Docker:
`python backend/scripts/run_mcp.py --http`. Stop it with `docker compose --profile mcp stop mcp`.

### Smoke test

```bash
python backend/scripts/mcp_client.py      # starts the server over stdio and calls each tool once
```

It exits with 1 if a tool fails. The test suite runs the same script against a fake server
(`backend/tests/mcp_fake_server.py`), so CI needs no model, Groq or Qdrant.

### LangChain and LangGraph

The tools load with [`langchain-mcp-adapters`](https://github.com/langchain-ai/langchain-mcp-adapters), which is **not**
a dependency of this project. Its 0.3.2 release needs `mcp<2` while the server uses `mcp` 2.x, so the client must have
**its own virtual environment** (checked with 0.3.2, `mcp` 1.30.0, `langchain-core` 1.8.5):

E3 does not use these tools. `langchain-mcp-adapters` 0.3.x requires `mcp<2`, so use a separate
environment and connect over HTTP.

```python
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools

client = MultiServerMCPClient({"legalease": {"transport": "streamable_http", "url": "http://127.0.0.1:8001/mcp"}})

async with client.session("legalease") as session:   # one session for the whole agent run
    tools = await load_mcp_tools(session)
```

Use a session, especially over stdio: without one each tool call starts a new server and reloads the model. A tool
that fails (for example "still loading") returns the error as its text.

### Claude Desktop (optional)

In `claude_desktop_config.json`, with absolute paths and no key:

```json
{
  "mcpServers": {
    "legalease": {
      "command": "C:\\path\\to\\LegalEase-RAG\\.venv\\Scripts\\python.exe",
      "args": ["C:\\path\\to\\LegalEase-RAG\\backend\\scripts\\run_mcp.py"],
      "cwd": "C:\\path\\to\\LegalEase-RAG"
    }
  }
}
```

Restart Claude Desktop. This was not tested with Claude Desktop itself.

### What is recorded

`search_legal_texts` and `ask_legal_question` write a row in `ai_query_logs` (`endpoint` `mcp_search` or `mcp_ask`)
with the question, language, status and latency, and nothing about who asked. These rows are left out of the admin
answer rate and unanswered questions. If PostgreSQL is off or not migrated (`alembic upgrade head`), the tools still
work and the server log says so. With Langfuse keys, timings and token counts are traced, **never the text**, whatever
`LANGFUSE_CAPTURE_TEXT` says. MCP calls are not in the Prometheus metrics.

## Orchestration with Prefect

The flow `legalease-rag-pipeline` parses the PDFs, indexes them, evaluates retrieval and registers the model
([docs/README_ORCHESTRATION.md](docs/README_ORCHESTRATION.md)). The flows run on your machine; Docker runs the
Prefect server that records and shows their runs. It is off by default: nothing else needs it.

```powershell
docker compose up -d prefect        # UI: http://localhost:4200 (no login, this machine only)
```

Runs are kept in the `prefect_data` volume. `docker compose stop prefect` stops the server.

### Run the demo

It produces four runs: two Completed (the nominal run, then one that skips broken PDFs) and two Failed on purpose
(quality gate, then too many broken PDFs). From the repository root, with the virtual environment active:

```powershell
pip install -r requirements-mlops.txt
New-Item -ItemType Directory -Force data/raw
Copy-Item backend/app/rag/datasets/docs/*.pdf data/raw/       # the corpus of data/evaluation/seed.jsonl

cd backend
$env:PREFECT_API_URL = "http://localhost:4200/api"
$env:PYTHONUTF8 = "1"
python -m app.orchestration.demo --config ../experiments/E1_hybrid_rag/config.yaml
```

Then open <http://localhost:4200> → **Runs**. Without `PREFECT_API_URL`, Prefect uses a temporary server and nothing
appears there.

- With E1 no Groq key is needed. It needs about 3 GB of free memory (stop staging and prod if short) and took about
  6 minutes on a CPU-only laptop, with the embedding model (about 2.3 GB) already downloaded.
- `../experiments/E2_advanced_rag/fast.yaml` also works with the demo: set `$env:GROQ_API_KEY` first (query
  rewriting). It adds the reranker model, so it needs more memory and time.
- The demo indexes into the local folder `backend/qdrant_local`, not the Docker Qdrant.
- The first run **registers and promotes a model**. With the variables above it goes to the local file
  `backend/mlflow.db`. If the shell also has the `MLFLOW_TRACKING_*` variables, it goes to the team's DagsHub
  registry: do that only on purpose.

## Docker images

| Image | Built from | Contains | A new version differs by |
|---|---|---|---|
| `leagal-ease-api` | [backend/Dockerfile](backend/Dockerfile) | Python 3.11, runtime packages with CPU torch, `experiments/`, migrations, the API code | code, experiment configs, migrations, `requirements.lock` |
| `leagal-ease-frontend` | [frontend/Dockerfile](frontend/Dockerfile) | nginx and the built React app | frontend code and npm packages |
| `leagal-ease-mlops` | [backend/Dockerfile.mlops](backend/Dockerfile.mlops) | Everything the MLOps jobs need: the runtime packages plus Prefect, RAGAS and Evidently, `experiments/`, the code and scripts | code, experiment configs, `requirements-mlops.lock` |

No image contains models, data or secrets. Models are downloaded at run time into the `hf_cache` volume, data is
mounted, and keys are environment variables. CD publishes the three images to GHCR, tagged with the commit SHA.

### The MLOps image, layer by layer

It is the "training environment" of the project. Nothing fine-tunes model weights: training here means parsing,
indexing, evaluating and registering the pipeline.

| Layer | Contents | Size | Rebuilt when |
|---|---|---|---|
| 1. Base | `python:3.11-slim`, environment variables, user `app` (not root) | 0.13 GB | the base image is updated |
| 2. Dependencies | `pip install` of `requirements-mlops.txt`, every version fixed by `requirements-mlops.lock` | 2.74 GB | the requirements or lock files change |
| 3. Code | `experiments/`, then `backend/scripts` and `backend/app` | under 1 MB | code or configs change |
| 4. Version | commit SHA, as label `org.opencontainers.image.revision` and variable `GIT_COMMIT` | 0 | every commit |

The image is 2.87 GB (the API image: 2.4 GB). Dependencies come before the code, so a code change reuses layer 2:
on a laptop the first build took 10 minutes and a rebuild after a one-line change 1.5 seconds. Packages that the API
also uses have the same version in both images (a test checks it). What is sent to Docker is an allow-list,
[backend/Dockerfile.mlops.dockerignore](backend/Dockerfile.mlops.dockerignore).

```bash
docker image inspect legalease-mlops:local --format '{{index .Config.Labels "org.opencontainers.image.revision"}}'
docker history legalease-mlops:local        # size of each layer
```

Experiment runs made inside the container are tagged `git_commit: unknown`: `run_experiment.py` asks `git`, which
the image does not contain. The commit is available in `GIT_COMMIT` for when the script reads it.

### Run the jobs in the container

`docker compose run` starts Prefect and Qdrant if needed. The data folder of your machine is mounted: the PDFs go in
`data/raw/` (see [Run the demo](#run-the-demo)). Stop staging and prod first if memory is short: a job loads the
embedding model (about 3 GB).

```powershell
$env:GIT_COMMIT = git rev-parse HEAD                      # optional: records the commit in the image
docker compose --profile mlops build mlops

# The flow once
docker compose run --rm mlops python -m app.orchestration.flow run --config ../experiments/E1_hybrid_rag/config.yaml --force
# The weekly schedule (Mondays 03:00 UTC), as a long-running service
docker compose up -d mlops-serve
# One experiment
docker compose run --rm mlops python -m app.evaluation.run_experiment --config ../experiments/E1_hybrid_rag/config.yaml --dataset ../data/evaluation/seed.jsonl
# The demo: 2 Completed and 2 Failed runs at http://localhost:4200
docker compose run --rm mlops python -m app.orchestration.demo --config ../experiments/E1_hybrid_rag/config.yaml
```

- **The jobs index into the Docker Qdrant**, in the collection of the config. With E1 that is `legalease_e1`, the one
  the dev API searches. To try something without touching it, give a copy of the config with another collection.
- **MLflow is local** (volume `mlflow_data`), whatever `.env` says, because the flow registers and promotes models.
  To use the team's DagsHub server on purpose, set `MLOPS_MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME` and
  `MLFLOW_TRACKING_PASSWORD`.
- Stopping `mlops-serve` does **not** pause its schedule: pause it in the Prefect UI (Deployments), or runs that came due
  in the meantime may start when the service is up again.
- `GROQ_API_KEY` (from `.env`) is only needed by configs with query rewriting or by evaluations with generation.
- On Linux, the container user (id 10001) needs write access to `data/`.
- The image runs **one Prefect task at a time** (`PREFECT_TASK_RUNNER_THREAD_POOL_MAX_WORKERS=1`). PDFs are parsed
  as parallel tasks and PyMuPDF segfaults on Linux when threads open broken PDFs together: set the same variable when
  running the flows on Linux outside Docker.

After changing `requirements.txt`, `requirements.lock` or `requirements-mlops.txt`, regenerate the lock (PowerShell):

```powershell
docker run --rm -v "${PWD}/requirements.txt:/src/requirements.txt:ro" -v "${PWD}/requirements.lock:/src/requirements.lock:ro" -v "${PWD}/requirements-mlops.txt:/src/requirements-mlops.txt:ro" -v "${PWD}/requirements-mlops.lock:/out.lock" python:3.11-slim sh -c 'pip install -q -r /src/requirements-mlops.txt -c /src/requirements.lock && { grep -E ^[#-] /out.lock; pip freeze; } > /tmp/new && cat /tmp/new > /out.lock'
```

## Monitoring and observability

### Prometheus and Grafana

| Service | Address | Notes |
|---|---|---|
| Metrics | `http://localhost:8000/metrics` | Served by the API |
| Prometheus | `http://localhost:9090` | Scrapes the API every 15 s |
| Grafana | `http://localhost:3000` | User `admin`. Dashboard "LegalEase API" in the LegalEase folder |
| Alerts | `http://localhost:9090/alerts` | State of each alert rule |
| Alertmanager | `http://localhost:9093` | Alerts being sent, silences |

- The datasource and dashboard are provisioned from `monitoring/`. Edit the files, not the Grafana UI.
- Grafana does not start without `GRAFANA_ADMIN_PASSWORD`, and keeps the password of its first start.
- CPU and memory are those of the API process only.
- `/metrics` has **no authentication**. Do not expose port 8000 to the internet without blocking that path.
- The dev Prometheus watches all three environments, told apart by the `env` label: dev, and staging and prod on
  host ports 8100 and 8200. An environment that is not running shows no data. The dev stack must be up for any
  alert to work. This relies on Docker Desktop: on Linux, ports published on `127.0.0.1` cannot be reached from a
  container.

### What is monitored

| Metric | Meaning |
|---|---|
| `http_requests_total`, `http_request_duration_*` | Requests and latency per route and status |
| `legalease_chat_requests_total{outcome,lang}` | Exchanges: `answered`, `abstained` or `error` |
| `legalease_chat_duration_seconds` | Time spent in the RAG pipeline |
| `legalease_chat_confidence{lang}` | Confidence shown with each answer |
| `legalease_chat_citations_total`, `legalease_chat_verified_citations_total` | Quotes checked, and found in the cited passage |
| `legalease_feedback_total{rating}` | Thumbs up and down (a changed rating counts again) |

Only `/chat` and `/chat/stream` are counted: not the public bot, not MCP. `lang` is `fr`, `ar`, `en`, `darija` or
`other`. Counters start again at zero when the API restarts; `ai_query_logs` keeps the history. Staging and prod
report the quality metrics once an image that has them is deployed there.

The **Model quality** row of the dashboard shows outcome shares, verified citations, confidence, ratings and
languages. The empty **Data drift** row is for Evidently: drift metrics would join the ones above, with their rules
in a new file in `monitoring/rules/`.

### Alerts

| Alert | Fires when | Default threshold |
|---|---|---|
| `ApiDown` | An API that answered in the last 24 h cannot be reached, for 1 min | |
| `HighChatLatency` | 95th percentile of the chat latency over 5 min is too high, for 1 min | 30 s |
| `HighChatErrorRate` | Share of failed exchanges over 10 min is too high, for 1 min | 10 % |
| `HighAbstentionRate` | Share of abstentions over 10 min is too high, for 1 min | 40 % |
| `LowVerifiedCitationRatio` | Share of quotes found in the cited passage over 10 min is too low, for 1 min | 70 % |

On a CPU-only laptop real answers can take 25 s, hence the 30 s threshold. The latency alert fires after the 95th percentile has been too high for **1 minute**, a short duration chosen so that
it can be shown in a demo. In real use, raise its `for:` in `alerts.yml` (for example to `5m`) so that a short slow
spell does not send an email.

The last three need at least 5 exchanges (for the last one, 5 answers) in the 10 minutes, so that one bad answer
does not send an email. Thresholds are in [monitoring/rules/thresholds.yml](monitoring/rules/thresholds.yml); after
a change run `docker compose restart prometheus`. Time windows and durations are in
[monitoring/rules/alerts.yml](monitoring/rules/alerts.yml).

**Why there is no alert on confidence.** With the default configuration (E1, no reranker) the confidence *is* the
share of verified quotes, so the two alerts would always fire together. Confidence is on the dashboard only. With a
reranker (E2 and later) it also reflects the retrieval score, and an alert on it would then be worth adding. Both
numbers say that the quotes exist in the cited passages, not that the answer is right (see Known limitations).

### Email notifications

Alertmanager sends an email when an alert starts firing and another when it is resolved. Without the settings below,
alerts are only shown in the web pages. With Gmail:

1. Turn on 2-Step Verification: <https://myaccount.google.com/security>.
2. Create an app password: <https://myaccount.google.com/apppasswords>, name it `LegalEase alerts`, and copy the
   16 characters. Some school and company accounts do not offer this: use a personal account.
3. `cp monitoring/alertmanager/smtp.env.example monitoring/alertmanager/smtp.env`
4. In `smtp.env`, set `SMTP_USER` (the Gmail address), `SMTP_PASSWORD` (the app password) and `ALERT_EMAIL_TO`.
5. `docker compose up -d alertmanager`. `docker compose logs alertmanager` says "Alerts are sent by email."

`smtp.env` is ignored by git. Never commit it; delete the app password in your Google account to revoke it.

### Test the alerts

Start `docker compose up -d` and wait until `http://localhost:8000/health` is `ok`. The script creates a
`demo-alerts-…` account and asks questions through the real API, so it uses your Groq quota. An alert shows as
*pending*, then *firing* about one to two minutes later; the email follows within seconds.

| Alert | Trigger | Back to normal |
|---|---|---|
| `ApiDown` | `docker compose stop api` | `docker compose start api` |
| `HighChatErrorRate` | `docker compose -f docker-compose.yml -f monitoring/demo/compose.badkey.yml up -d api`, then `python backend/scripts/demo_alerts.py` | `docker compose up -d api` |
| `HighAbstentionRate` | `python backend/scripts/demo_alerts.py --off-topic --count 10` | wait 10 min |
| `HighChatLatency`, `LowVerifiedCitationRatio` | `docker compose -f docker-compose.yml -f monitoring/demo/compose.demo.yml up -d prometheus`, then `python backend/scripts/demo_alerts.py` | `docker compose up -d prometheus` |

- Wait for `/health` to be `ok` again after restarting the API.
- A ratio is computed over everything in the last 10 minutes: earlier good answers can keep it under the threshold.
- The demo thresholds make latency and verified citations fire on normal answers. Go back to the real ones after.
- Add `--rate up` or `--rate down` to fill the feedback panels.

To remove the demo accounts and their chats from the dev database:

```sql
DELETE FROM ai_feedback   WHERE user_id IN (SELECT id FROM users WHERE username LIKE 'demo-alerts-%');
DELETE FROM ai_query_logs WHERE user_id IN (SELECT id FROM users WHERE username LIKE 'demo-alerts-%');
DELETE FROM users         WHERE username LIKE 'demo-alerts-%';
```

Run it with `docker compose exec postgres sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB"'`.

### Testing the rules

The rules have unit tests, with made-up series and no running stack (PowerShell: `${PWD}` works as is):

```bash
docker run --rm --entrypoint promtool -v "${PWD}/monitoring:/m" -w /m prom/prometheus:v3.16.0 test rules tests/alerts_test.yml
```

### Langfuse traces

With both keys set, each `/chat` and `/chat/stream` request is one trace named `chat`, grouped by conversation:
`retrieval` (chunk ids and scores, containing `query_rewrite` and `reranking` when used) and `generation` (model and
token counts), plus status, number of citations, message id and served model. Costs appear when the model has a price
in your Langfuse project. The public bot is traced as `chat_public` with status, duration and token counts only.
A Langfuse failure never fails a chat request.

**Text is not sent by default.** `LANGFUSE_CAPTURE_TEXT=true` adds question, answer and prompt, which includes the
earlier messages of the conversation (never for the public bot). Deleting a conversation in the app does **not**
erase it from Langfuse.

### Request log and privacy

Every chat request writes one row in `ai_query_logs`: question, language, status, latency, citations, verified
citations (quotes found in the cited passage), reranker score (E2 and later) and `message_id`. Feedback rows in
`ai_feedback` carry the same `message_id`:

```sql
SELECT l.question, l.status, l.latency_ms, f.rating
FROM ai_query_logs l LEFT JOIN ai_feedback f ON f.message_id = l.message_id;
```

- The public bot logs question, language, status and latency only: no IP address or visitor identifier.
- The admin answer rate and unanswered-questions list leave out public and MCP rows.
- Deleting a conversation erases the question text from its log rows and the question and answer text from its
  feedback rows. Ratings and numeric fields stay.
- SQL statements are not echoed, and database errors hide query parameters.

## Running from source

Python 3.11, Node.js 20.19+ or 22.13+, Docker for PostgreSQL and Qdrant.

```bash
py -3.11 -m venv .venv              # Linux / macOS: python3.11 -m venv .venv
.venv\Scripts\activate              # Linux / macOS: source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env                # then edit the values

docker compose up -d postgres qdrant
cd backend
alembic upgrade head                # also after every pull
uvicorn app.main:app --reload
```

In another terminal:

```bash
cd frontend
npm ci
npm run dev                         # http://localhost:5173
```

To index from your machine instead of a container (the command does not read `.env`):

```bash
cd backend
export QDRANT_URL=http://localhost:6333      # PowerShell: $env:QDRANT_URL = "http://localhost:6333"
python -m app.ingestion.temp_ingest --pdf-dir ../data/raw --config ../experiments/E1_hybrid_rag/config.yaml
```

The index must be in the server the API uses: one built in local mode (`qdrant_local/`) is not visible to it.

## Tests and checks

```bash
ruff check .                        # from the repo root
pytest                              # from the repo root: SQLite and fakes, no Groq, registry or Langfuse calls
cd frontend && npm run lint && npm run build
```

CI (`.github/workflows/ci.yml`) runs these on every pull request, plus the migrations on PostgreSQL (upgrade,
downgrade, upgrade, and a check that models and migrations agree). The frontend has no automated tests.

### Dependencies

- `requirements.txt`: pinned runtime dependencies. `requirements-dev.txt` adds pytest, httpx and ruff.
- `requirements-mlops.txt`: adds Prefect, RAGAS and Evidently for offline tools. CI and the API image skip it.
- `requirements.lock`: full `pip freeze` of the dev environment.

PyTorch installs as the CPU build. For a local GPU, replace it after the normal install (and do not commit the change):

```bash
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126 --force-reinstall --no-deps
```

## Team

| Member | Area |
|---|---|
| Wiem | Retrieval, agents, MLflow, model registry, Prefect |
| Hend | Data, DVC, RAGAS, Evidently |
| Mohamed | Platform, CI/CD, monitoring |

Not in the repository yet: DVC data versioning, RAGAS evaluation and Evidently
reports (their packages are pinned).

Component notes: [E0](docs/README_E0.md), [E1](docs/README_E1.md), [E2](docs/README_E2.md),
[E3](docs/README_E3.md),
[model registry](docs/README_REGISTRY.md).

## Links

- DagsHub (experiments and model registry): _to be added_
- Prefect: local only, `http://localhost:4200` (see Orchestration with Prefect)
- Grafana: _to be added_ (local: `http://localhost:3000`)

## Known limitations

**Answers**
- The answer's `[n]` markers are not part of the shared `Citation` schema. The API derives each citation's number from
  the order of the retrieved chunks. With E3, an article fetched because another passage refers to it is not in that
  list: its citation gets no number (the widget then removes the markers) and counts as unverified, which lowers
  `verified_citations_count` and the verified-citation metric.
- The confidence shown measures whether the quotes are found in the cited passages, not whether those passages
  answer the question: a wrong answer can show 100%. It is an indicator, not a probability.
- `verified_citations_count` and the confidence can overstate: when the model gives no quote, `parse_answer` uses the
  first 200 characters of the chunk, which always matches. Reported to its author.
- With E1 (the default), a follow-up question is searched as typed ("and for an SARL?"), so retrieval may miss; only
  E2 rewrites it using the conversation.
- A short French follow-up question can be answered in English: the language is guessed from the question alone.
  Reported to Wiem.
- Documents can state different durations for related rules (for example the Startup label); the answer then depends
  on which passage is retrieved. Check the cited source.
- The public welcome bot is not grounded in the documents.

**E2 (advanced retrieval)**
- The reranker is slow on CPU.

**Privacy and security**
- The web server's access log records IP addresses (the database does not).
- A PostgreSQL error message can quote a rejected row, including question text.
- `/metrics` is not authenticated.
- Anything sent to Langfuse is not erased when a conversation is deleted.

**Platform**
- The web app calls the API at `http://127.0.0.1` in every environment, so it only works on the machine that runs it.
- Staging and prod are on one machine: this separates their data, not their hardware failures.
- One API process: the rate limit and the loaded model are per process.
- With Qdrant in local mode (no `QDRANT_URL`), the served model cannot be switched without a restart.
- The chat page lists at most 100 conversations, and searches their titles only.
