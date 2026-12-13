# Enterprise Agentic RAG

An agentic retrieval-augmented generation application with a Streamlit chat
interface and a FastAPI backend. It uses LangGraph to decide whether to answer
from conversation history or retrieve documentation, Qdrant for vector search,
FlashRank for reranking, and the LiteLLM proxy for language-model calls.

## Features

- Streamlit chat UI with conversation memory, retrieved source chunks, and an
  answer-process timeline.
- FastAPI service for RAG queries and graph visualization.
- LangGraph planner, retriever, and responder workflow.
- Input and output policy checks.
- Qdrant vector search with FlashRank semantic reranking.
- OpenAI embeddings with a local `sentence-transformers` fallback.
- SQLite-backed LangGraph conversation checkpoints.
- Logfire and optional LangSmith observability.
- CPU-only PyTorch in the Docker image.

## Application flow

```text
Browser
  -> Streamlit UI (port 8501)
  -> FastAPI (port 8000)
  -> Input policy check
  -> LangGraph planner
       -> conversation-only response
       -> embeddings -> Qdrant search -> FlashRank reranking
  -> LiteLLM proxy (rag-primary) -> Groq / configured fallbacks
  -> Output policy check
  -> SQLite conversation checkpoint
```

Qdrant is an external dependency; it is not started by the included Docker
Compose configuration.

## Project layout

```text
app/
  agents/                 LangGraph state, workflow, and planner/retriever/responder nodes
  gateway/                LiteLLM gateway and model routing
  guardrails/             Input and output policy checks
  ingestion/              Document loading, parsing, chunking, and indexing
  services/retrieval/     Embeddings, Qdrant search, and reranking
  UI/                     Streamlit chat application
  evaluation/             Evaluation helpers
  main.py                 FastAPI application
tests/                    Automated tests
DATA/                     Local source documents (not included in Docker image)
processed_data/           Locally generated ingestion metadata
Dockerfile                Shared API/UI container image
compose.yaml              API and UI services
requirements.txt          Python dependencies
constraints.txt           CPU-only PyTorch version constraint
```

## Requirements

### Runtime prerequisites

- Python 3.11 for local development. The Docker image uses `python:3.11-slim`.
- A reachable Qdrant instance and its endpoint and API key.
- An OpenAI API key for embeddings and proxy fallback models, plus a Groq API
  key for the proxy's primary model.
- A LiteLLM master key for application requests to the proxy.
- Docker Desktop with Docker Compose v2 if using containers.
- A terminal. Commands below use Windows PowerShell; adapt paths and activation
  commands for other shells.

The Docker image installs the system packages `libgomp1` and `libmagic1`.

### Python dependencies

The packages in [`requirements.txt`](requirements.txt) are:

| Area | Dependencies |
| --- | --- |
| API and UI | `fastapi`, `uvicorn[standard]`, `python-dotenv`, `requests`, `streamlit` |
| Numerics and utilities | `numpy`, `pytz`, `nest-asyncio` |
| OpenAI integration | `langchain-openai` |
| Vector search and reranking | `qdrant-client`, `flashrank` |
| Agent orchestration | `langchain`, `langgraph`, `langchain-community`, `pydantic>=2.0.0` |
| Document ingestion | `unstructured`, `python-pptx`, `python-docx`, `pypdf`, `beautifulsoup4`, `pdfplumber` |
| Observability | `langsmith`, `logfire[fastapi,requests]`, `loguru` |
| LLM gateway and memory | `langchain-openai`, `langgraph-checkpoint-sqlite`, `tiktoken` |
| Evaluation | `ragas`, `deepeval`, `langfuse`, `openevals` |
| Local embedding fallback | `sentence-transformers` |

PyTorch is constrained separately in [`constraints.txt`](constraints.txt) to
`torch==2.10.0+cpu`. Install it from the official PyTorch CPU wheel index before
installing the remaining requirements. The Dockerfile follows this order and
checks that CUDA is unavailable in the installed PyTorch build.

## Configuration

Create a `.env` file in the project root. Do not commit it or put real
credentials in source control.

```dotenv
# Required for embeddings and the proxy's OpenAI fallback models
OPENAI_API_KEY=replace_with_openai_api_key
# Required by the LiteLLM proxy's primary model
GROQ_API_KEY=replace_with_groq_api_key

# Required for application requests to the LiteLLM proxy and its dashboard
LITELLM_MASTER_KEY=replace_with_a_long_random_key
LITELLM_DB_PASSWORD=replace_with_a_url_safe_password
# Optional; defaults to litellm
LITELLM_DB_USER=litellm

# Required for Qdrant
QUADRANT_CLUSTER=https://your-qdrant-host
QUADRANT_API_KEY=replace_with_qdrant_api_key

# Optional observability
LOGFIRE_TOKEN=
LANGSMITH_TRACING=false
LANGSMITH_API_KEY=
LANGSMITH_PROJECT=enterprise-rag

# Optional UI setting for running locally
BACKEND_URL=http://127.0.0.1:8000

# Optional persistence and context limits
# SQLITE_DB_PATH=data/enterprise_rag.sqlite3
# MAX_CONTEXT_MESSAGES=10
# MAX_CONTEXT_TOKENS=4000
# MAX_LLM_INPUT_TOKENS=12000
# MAX_LLM_OUTPUT_TOKENS=1024
```

Use the exact Qdrant variable names shown above: the application currently
spells them `QUADRANT_CLUSTER` and `QUADRANT_API_KEY`.

| Variable | Required? | Purpose |
| --- | --- | --- |
| `OPENAI_API_KEY` | Yes | OpenAI embeddings and proxy fallback models. |
| `GROQ_API_KEY` | Yes for the proxy | Primary RAG model provider; used by LiteLLM, not the application client. |
| `LITELLM_MASTER_KEY` | Yes | Authenticates application requests to the LiteLLM proxy and dashboard. |
| `LITELLM_API_BASE` | No | LiteLLM URL; defaults to `http://127.0.0.1:4000` locally. Compose sets `http://litellm:4000`. |
| `LITELLM_DB_PASSWORD` | Required for the Compose proxy | Password for LiteLLM's PostgreSQL database; use URL-safe characters. |
| `LITELLM_DB_USER` | No | PostgreSQL user for LiteLLM; defaults to `litellm`. |
| `QUADRANT_CLUSTER` | Yes | Qdrant service URL. |
| `QUADRANT_API_KEY` | Yes | Qdrant authentication. |
| `LOGFIRE_TOKEN` | No | Remote Logfire tracing; tracing can run locally without it. |
| `LANGSMITH_TRACING` | No | Enables/disables LangSmith tracing; defaults to `false`. |
| `LANGSMITH_API_KEY` | No | LangSmith API authentication. |
| `LANGSMITH_PROJECT` | No | LangSmith project name; defaults to `default`. |
| `BACKEND_URL` | No | FastAPI URL used by the UI; defaults to `http://127.0.0.1:8000`. Compose sets this to `http://api:8000` for the UI container. |
| `SQLITE_DB_PATH` | No | SQLite checkpoint file; defaults to `data/enterprise_rag.sqlite3` in the project. |
| `MAX_CONTEXT_MESSAGES` | No | Maximum conversation messages considered; defaults to `10`. |
| `MAX_CONTEXT_TOKENS` | No | Conversation-history token budget; defaults to `4000`. |
| `MAX_LLM_INPUT_TOKENS` | No | Model input budget; defaults to `12000`. |
| `MAX_LLM_OUTPUT_TOKENS` | No | Model output budget; defaults to `1024`. |

Embeddings use OpenAI's `text-embedding-3-small` when the startup probe succeeds;
otherwise, the application loads the local `all-mpnet-base-v2` model. These
produce different vector dimensions. Use the same embedding provider when
ingesting documents and querying the resulting Qdrant collection.

## Run locally

Run all commands from the project root.

### 1. Create a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

If PowerShell prevents script activation, run the virtual environment's
Python directly as `.venv\Scripts\python.exe`.

### 2. Install CPU-only PyTorch and project dependencies

```powershell
python -m pip install `
  --index-url https://download.pytorch.org/whl/cpu `
  --constraint constraints.txt `
  torch

python -m pip install `
  --constraint constraints.txt `
  -r requirements.txt
```

Keep the constraints option when installing requirements so a dependency
cannot replace the CPU-only PyTorch build.

### 3. Configure and start the API

Create and populate `.env` as described above, then start the backend in one
terminal:

```powershell
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

The API is available at `http://127.0.0.1:8000`. Interactive API
documentation is at `http://127.0.0.1:8000/docs`.

### 4. Start the Streamlit UI

In another terminal with the virtual environment active:

```powershell
python -m streamlit run app\UI\chat_ui.py
```

Open `http://localhost:8501`. The local UI defaults to the API at
`http://127.0.0.1:8000`; set `BACKEND_URL` in `.env` to override it.

### View the LiteLLM dashboard

The root [`litellm_config.yaml`](litellm_config.yaml) configures the LiteLLM
proxy with the same model deployments and fallbacks used by the application. Set
`GROQ_API_KEY`, `OPENAI_API_KEY`, `LITELLM_MASTER_KEY`, and
`LITELLM_DB_PASSWORD` in `.env`, then start the proxy and its database from the
project root:

```powershell
docker compose up --build litellm
```

Open `http://localhost:4000/ui` and sign in with `LITELLM_MASTER_KEY`. The
application sends its `rag-primary` and `rag-judge` requests through this
proxy, so they appear in its logs and spend data. Compose configures the API
container to use `http://litellm:4000`; when running the API directly on the
host, the default is `http://127.0.0.1:4000`. The proxy connects to PostgreSQL
using the internal service name `db`, not `localhost`.

## Ingest documents

Ingestion parses supported files, splits them into chunks, saves metadata under
`processed_data/`, creates the `enterprise_rag` Qdrant collection if needed,
and upserts the embedded chunks.

Supported formats include PDF, HTML/HTM, TXT, DOCX, and PPTX. By default, the
processor scans the `DATA` directory:

```powershell
python -m app.ingestion.processor DATA
```

You can pass a different folder and, optionally, a source type:

```powershell
python -m app.ingestion.processor path\to\documents
python -m app.ingestion.processor path\to\documents technical-docs
```

The `--wipe` option deletes the existing `enterprise_rag` Qdrant collection
before recreating and ingesting it. **This is destructive**; use it only when
you intend to replace the collection.

The Docker build excludes `DATA/` from its build context. Run ingestion on the
host with the local environment, or explicitly mount documents into a container
if you want to ingest from Docker.

## Run with Docker Compose

Docker Compose starts the API and UI, plus the LiteLLM proxy and its PostgreSQL
database:

- `api`: FastAPI on `127.0.0.1:8000`
- `ui`: Streamlit on `127.0.0.1:8501`
- `litellm`: LiteLLM proxy and dashboard on `127.0.0.1:4000`
- `db`: PostgreSQL for LiteLLM spend tracking (internal to the Compose network)

Qdrant must be reachable separately and configured in `.env`. Set
`LITELLM_MASTER_KEY` and `LITELLM_DB_PASSWORD` in `.env` before starting
Compose. The database password should use URL-safe characters because it is
embedded in the proxy's database URL. The proxy uses `db` as its database host;
the host-side `localhost` value in any local `DATABASE_URL` is not used by the
Compose proxy.

```powershell
# Create .env and add your credentials/configuration first.
docker compose config
docker compose up --build
```

Open the UI at `http://localhost:8501`, the API docs at
`http://localhost:8000/docs`, or the LiteLLM dashboard at
`http://localhost:4000/ui`.

Useful commands:

```powershell
docker compose ps
docker compose logs -f api ui litellm db
docker compose down
```

Conversation checkpoints and LiteLLM spend data persist in the named
`rag_data` and `litellm_db` Docker volumes. To remove containers and
**permanently delete those volumes and their saved data**, use:

```powershell
docker compose down --volumes
```

## API

### `GET /`

Returns an API health message.

### `GET /graph`

Returns a PNG visualization of the compiled LangGraph workflow when graph
rendering is available.

### `POST /query`

Request body:

```json
{
  "q": "How do I check the status of Kubernetes Jobs?",
  "thread_id": "optional-conversation-id"
}
```

`thread_id` is optional; the API generates one when omitted. The response
includes the question, thread ID, answer, processing plan, status, and retrieved
sources.

## Tests

Install pytest in the active virtual environment if it is not already present:

```powershell
python -m pip install pytest
python -m pytest -q
```

The test suite includes checks for embeddings, gateway/cache logging,
guardrails, response generation, and static responses.

## Troubleshooting

- **API connection failed in the UI:** Start the API first and confirm
  `BACKEND_URL`. Inside Compose, the UI must use `http://api:8000`; outside
  Compose, use `http://127.0.0.1:8000`.
- **Qdrant connection or empty retrieval:** Check `QUADRANT_CLUSTER`,
  `QUADRANT_API_KEY`, network access, and that documents have been ingested into
  the `enterprise_rag` collection.
- **LiteLLM request failed:** Confirm the proxy is running, `LITELLM_MASTER_KEY`
  matches its configured key, and the app's `LITELLM_API_BASE` reaches it.
- **Missing provider credentials:** Set `OPENAI_API_KEY` for embeddings and
  fallback models, and `GROQ_API_KEY` for the proxy's primary deployment.
- **Docker hash mismatch:** Treat a package hash mismatch as an installation
  integrity failure. Retry using a trusted package index/network and inspect
  the failing package; do not disable hash verification to bypass it.
- **First local embedding use is slow:** The fallback
  `sentence-transformers` model may need to download the first time it is
  initialized.
- **CPU-only PyTorch:** The Dockerfile installs the `+cpu` wheel from
  `https://download.pytorch.org/whl/cpu` and fails the image build if the
  installed PyTorch reports CUDA support.

