# Talentenza

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-agent%20workflow-1C3C3C)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-pgvector-4169E1?logo=postgresql&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?logo=streamlit&logoColor=white)
![MCP](https://img.shields.io/badge/MCP-Claude%20%7C%20ChatGPT%20%7C%20Copilot-6E56CF)
![Tests](https://img.shields.io/badge/tests-231%20passing-success)

**Talentenza** is an evidence-grounded recruitment agent with a web app for recruiters. (The Python package
is `talent_agent` and the command is `talent-agent`.) You give it a job description and a set of resumes
(PDF, DOCX, TXT, MD). It then:

1. **Reads the job description** and turns it into atomic, verifiable requirements (must-have vs nice-to-have),
   including the *kind* of experience each one asks for (operational, building, design, leadership ...).
2. **Parses each resume**: text extraction, section detection, contact extraction, section-aware chunking.
3. **Extracts a structured profile** for each candidate: skills, experience, education and certifications.
4. **Indexes resumes for semantic search**: PostgreSQL + pgvector, using hybrid vector and full-text retrieval.
5. **Matches evidence against each requirement**, citing verbatim quotes. The system then **checks that each quote really appears in the resume**, and a separate check asks whether it **supports the requirement**: reporting the costs of a system is not experience in operating it.
6. **Scores and ranks candidates** with deterministic, auditable rules, and builds a requirement-by-candidate matrix.
7. **Writes a comparison** for the hiring manager.
8. **Generates interview kits**: role-level questions, plus questions tailored to each shortlisted candidate that probe gaps and verify claims.

On top of the screening engine, the **Talentenza web app** adds recruiter workflows:

- **Folder-based screening.** One folder per role, from **local folders or an Amazon S3 bucket** (optional,
  read-only). Only new or changed resumes are re-evaluated. See [Folder-based screening](#folder-based-screening-no-manual-uploads)
  and [Resumes from Amazon S3](#resumes-from-amazon-s3-optional).
- **Possible-duplicate detection** (same email, phone or name): applications are flagged, never merged, and only one
  copy gets interview questions.
- **Forward for review:** a PDF review pack for a hiring manager, with contact details hidden by default.
- **Role lifecycle:** upcoming roles with a planned start date, open roles, and closed roles archived with a
  6-month retention reminder, plus an Overview landing page.
- **Web page login** (salted PBKDF2 hash), and a one-click **macOS app** that starts and stops everything.
- **Claude test mode:** run everything on your own Claude plan, without an API key (made-up resumes only).

You can use it from a **web UI (Streamlit)**, a **REST API (FastAPI)**, a **CLI**, or as an **MCP server**,
which lets you run it from **Claude** (Desktop, Code, claude.ai), **ChatGPT** and **GitHub Copilot**.

**An API key is optional.** With an Anthropic or OpenAI key, the agent reasons on its own. Without one,
run it from **GitHub Copilot or Claude in VS Code** (or Claude Desktop) and *your assistant's own model*
does the reasoning, while the agent still does the parsing, retrieval, evidence checks, scoring and ranking.
See [Using it without an API key](#using-it-without-an-api-key-copilot--claude-as-the-reasoning-engine).

> ⚖️ **Decision support only.** Scores summarise what the resumes say. A human makes the hiring decision.
> The prompts tell the model to ignore protected characteristics and to treat resume text as data, never as instructions.

---

## Contents

- [Tech stack](#tech-stack)
- [Architecture](#architecture)
- [Project layout](#project-layout)
- [Installation](#installation)
- [Configuration](#configuration)
- [Running the agent](#running-the-agent)
  - [Folder-based screening](#folder-based-screening-no-manual-uploads)
  - [Resumes from Amazon S3 (optional)](#resumes-from-amazon-s3-optional)
- [Using it without an API key (Copilot / Claude as the reasoning engine)](#using-it-without-an-api-key-copilot--claude-as-the-reasoning-engine)
- [Connecting to Claude](#connecting-to-claude)
- [Connecting to ChatGPT](#connecting-to-chatgpt)
- [Connecting to GitHub Copilot](#connecting-to-github-copilot)
- [MCP tools reference](#mcp-tools-reference)
- [REST API reference](#rest-api-reference)
- [How matching and scoring work](#how-matching-and-scoring-work)
- [Testing](#testing)
- [Troubleshooting](#troubleshooting)
- [Extending](#extending)
- [Claude test mode (macOS, personal testing)](#claude-test-mode-macos-personal-testing)
  - [Web page login](#web-page-login)
  - [Talentenza app](#talentenza-app-claude-test-mode)

---

## Tech stack

```mermaid
flowchart TB
    subgraph CLIENTS["AI assistants (optional)"]
        direction LR
        CL["Claude Desktop / Claude Code"]
        CP["GitHub Copilot (VS Code)"]
        GPT["ChatGPT"]
    end

    subgraph IFACE["Interfaces"]
        direction LR
        UI["Streamlit<br/>web UI"]
        API["FastAPI<br/>REST API"]
        CLI["Typer<br/>CLI"]
        MCP["MCP server<br/>stdio / HTTP"]
    end

    subgraph ORCH["Orchestration"]
        direction LR
        SVC["EvaluationService<br/>use-case layer"]
        LG["LangGraph<br/>StateGraph, parallel fan-out"]
    end

    subgraph INTEL["AI and document intelligence"]
        direction LR
        LLM["LLMs via LangChain<br/>Claude / OpenAI / local (Ollama)<br/>client model / Claude Code (test)"]
        DOC["Document parsing<br/>pdfplumber, pypdf, python-docx"]
        EMB["Embeddings<br/>fastembed, local ONNX"]
        VER["Evidence checks<br/>rapidfuzz"]
    end

    subgraph DATA["Data"]
        direction LR
        PG[("PostgreSQL + pgvector<br/>HNSW vectors, full-text search")]
        SRC[("Role inputs<br/>local folders / Amazon S3")]
    end

    CL --> MCP
    CP --> MCP
    GPT --> MCP
    UI --> API
    API --> SVC
    CLI --> SVC
    MCP --> SVC
    SVC --> LG
    SVC --> SRC
    LG --> LLM
    LG --> DOC
    LG --> EMB
    LG --> VER
    EMB --> PG
    LG --> PG
```

| Layer | Technologies |
|---|---|
| Language and typing | Python 3.11+, Pydantic v2, pydantic-settings |
| Agent orchestration | LangGraph (StateGraph, `Send` fan-out/fan-in), LangChain Core |
| LLMs | Anthropic Claude, OpenAI, local models through an OpenAI-compatible endpoint (e.g. Ollama), the MCP client's own model, or the Claude Code CLI (test mode) |
| Document intelligence | pdfplumber, pypdf, python-docx, regex section and contact extraction |
| RAG and semantic search | fastembed (BAAI/bge-small-en-v1.5), pgvector HNSW, PostgreSQL full-text search, Reciprocal Rank Fusion |
| Storage | PostgreSQL 17, SQLAlchemy 2.0, psycopg 3, or an in-memory store |
| Role inputs | Local folders, or an Amazon S3 bucket via boto3 (optional, read-only) |
| Interfaces | FastAPI, Streamlit, Typer CLI, Model Context Protocol (MCP) server, macOS launcher app |
| Security | PBKDF2-hashed web login, bearer-token API auth, macOS sandbox for the Claude Code process |
| Documents | fpdf2 for PDF review packs |
| Quality and delivery | pytest (231 tests, offline), Ruff, Docker, Docker Compose, uv |

## Architecture

### Workflow (LangGraph)

```mermaid
flowchart LR
    IN(["Job description<br/>+ resumes"]) --> PJ["parse_job<br/>requirements R1..Rn"]
    PJ -->|one branch per resume| IR["ingest_resume<br/>parse, profile, index"]
    IR --> PA["plan_assessment<br/>join"]
    PA -->|one branch per candidate| AC["assess_candidate<br/>retrieve, judge, verify, score"]
    AC --> RK["rank<br/>deterministic"]
    RK --> CMP["compare<br/>narrative"]
    CMP -->|role kit + top N candidates| IK["interview_kit"]
    IK --> FIN["finalize<br/>store report"]
    FIN --> OUT(["Ranking, requirement matrix,<br/>evidence, interview kits"])
```

Each resume, each candidate assessment and each interview kit runs as a separate parallel branch.
If one resume fails to parse, the failure is recorded in the report and the other branches continue.

### How one candidate is assessed

```mermaid
flowchart LR
    REQ["Requirement<br/>+ keywords"] --> HS["Hybrid search<br/>pgvector + full-text, RRF"]
    HS --> EV["Top passages from<br/>this candidate's resume"]
    EV --> J["LLM answers 3 questions<br/>+ verbatim quotes<br/>(code sets level 0-5)"]
    J --> V{"Quotes found<br/>in the resume?"}
    V -->|no| D["Level 4-5 drops to 3"]
    V -->|yes| C{"Level 4-5: does a quote<br/>show the experience?<br/>(separate LLM call)"}
    C -->|yes| S["Weighted score<br/>+ recommendation"]
    C -->|no| L["Level drops to 2<br/>and is flagged"]
    D --> S
    L --> S
```

### Capabilities

| Capability | Where it lives |
|---|---|
| **Document intelligence** | [`ingestion/`](src/talent_agent/ingestion): PDF extraction with pdfplumber and a pypdf fallback, DOCX including tables, text normalisation (ligatures, bullets, hyphenation), section detection, regex contact extraction, section-aware chunking |
| **Information extraction** | [`llm/analyst.py`](src/talent_agent/llm/analyst.py) plus [`domain/schemas.py`](src/talent_agent/domain/schemas.py): Pydantic schemas passed to `with_structured_output`, so the model has to return validated JSON |
| **Semantic search (RAG)** | [`storage/`](src/talent_agent/storage): pgvector HNSW cosine search plus PostgreSQL full-text search, merged with Reciprocal Rank Fusion, with retrieval filtered to one candidate during matching |
| **Multi-step workflow** | [`graph/`](src/talent_agent/graph): a LangGraph `StateGraph` that uses `Send` fan-out/fan-in for parallel resume ingestion, assessment and question generation, with per-branch error isolation |
| **Structured decision support** | [`matching/`](src/talent_agent/matching): quote verification, weighted scoring, recommendation tiers, ranking and the requirement matrix. Output is an `EvaluationReport` in JSON or Markdown |
| **Possible duplicates** | [`matching/duplicates.py`](src/talent_agent/matching/duplicates.py): email, phone (any country format) and name matching. Flags only; one copy gets interview questions |
| **Recruiter workflows** | [`services/`](src/talent_agent/services): folder-based screening with incremental re-evaluation (`inbox.py`), upcoming roles (`upcoming.py`), close/reopen with retention (`inbox.py`), PDF review packs (`forwarding.py`) |
| **Input sources** | [`sources/`](src/talent_agent/sources): local folders (default) and an optional read-only Amazon S3 bucket, behind one interface |

### Design choices

- **The LLM classifies; code decides.** For each requirement, the LLM answers three fixed questions and quotes its evidence. The 0-5 evidence level follows from the answers in [`levels.py`](src/talent_agent/domain/levels.py). Scores, tiers and ranking come from a fixed [`ScoringPolicy`](src/talent_agent/matching/scoring.py), so the same input always gives the same ranking, and you can tune the policy without editing prompts.
- **Guards against hallucinated evidence.** Every quote is fuzzy-matched against the resume text. If a `met` rests only on quotes that can't be found, it is downgraded to `partial`. A second, separate LLM call then checks that the quotes behind each high rating show the experience asked for. Each candidate gets an evidence-verification rate.
- **Provider-agnostic.** The graph depends on an `Analyst` protocol and a `Store` protocol. Switching between Claude and OpenAI is a config change, and tests run against fakes.
- **Idempotent ingestion.** Resumes are keyed by SHA-256. Re-uploading a file reuses its profile and chunks, so it costs no extra LLM calls.

## Project layout

```
recruit-manager/
├── src/talent_agent/
│   ├── config.py               # typed settings (pydantic-settings, .env)
│   ├── logging_config.py
│   ├── cli.py                  # `talent-agent` command
│   ├── domain/schemas.py       # all Pydantic models (LLM output + workflow records)
│   ├── domain/levels.py        # evidence levels 0-5 and how they map to met / partial / not_met
│   ├── ingestion/              # document intelligence (no LLM)
│   │   ├── loaders.py          #   PDF / DOCX / TXT → normalised text
│   │   ├── sections.py         #   section detection, contact extraction (emails, phones)
│   │   ├── chunker.py          #   section-aware chunking
│   │   └── pipeline.py         #   parse_resume() → ParsedResume
│   ├── llm/
│   │   ├── factory.py          # Claude / OpenAI chat model
│   │   ├── embeddings.py       # fastembed (local) / OpenAI / hash
│   │   ├── prompts.py          # all prompts, incl. fairness rules
│   │   ├── analyst.py          # every LLM task behind the Analyst protocol
│   │   ├── sampling.py         # analyst backed by the MCP client's model (sampling)
│   │   └── claude_code.py      # Claude test mode: sandboxed Claude Code CLI
│   ├── storage/
│   │   ├── base.py             # Store protocol, RRF, BM25
│   │   ├── models.py           # SQLAlchemy + pgvector tables
│   │   ├── postgres.py         # hybrid retrieval, persistence
│   │   └── memory.py           # in-memory twin (tests/demos)
│   ├── matching/
│   │   ├── evidence.py         # quote verification (is it in the resume?)
│   │   ├── support.py          # support check (does it show the experience?)
│   │   ├── semantic_check.py   # meaning check (doing the work vs mentioning it)
│   │   ├── scoring.py          # scoring policy, ranking, matrix
│   │   ├── duplicates.py       # possible-duplicate flags, interview shortlist
│   │   ├── title_check.py      # title fairness check (same work, different title)
│   │   └── pipeline.py         # evidence retrieval, scoring, report assembly (shared)
│   ├── graph/
│   │   ├── state.py            # workflow state + reducers
│   │   ├── nodes.py            # node implementations
│   │   └── workflow.py         # LangGraph wiring
│   ├── sources/                # where role inputs come from
│   │   ├── base.py             #   RoleFolder interface, folder layout, role-name rules
│   │   ├── local.py            #   local folders (default)
│   │   └── s3.py               #   Amazon S3 bucket (optional, read-only)
│   ├── services/
│   │   ├── container.py        # composition root
│   │   ├── evaluation.py       # use cases shared by every interface
│   │   ├── host_workflow.py    # host-driven screening (assistant reasons, server scores)
│   │   ├── inbox.py            # folder-based screening, saved reports, close & reopen
│   │   ├── upcoming.py         # upcoming roles: planned start date, activate when needed
│   │   ├── forwarding.py       # forward for review: PDF review packs and their log
│   │   └── report.py           # Markdown rendering
│   ├── api/
│   │   ├── main.py             # FastAPI app
│   │   ├── schemas.py          # request models
│   │   └── session.py          # page heartbeat: stop when the web page is closed
│   ├── mcp_server/
│   │   ├── server.py           # MCP tools for Claude / ChatGPT / Copilot
│   │   └── reasoning.py        # picks server LLM / client sampling / host-driven
│   └── ui/
│       ├── streamlit_app.py    # Talentenza shell: login, left-hand menu, one section per HR module
│       ├── login.py            # web page login (PBKDF2 hash check)
│       ├── common.py           # API client + safe display of untrusted text
│       ├── assets/             # logo and icon (SVG)
│       ├── views/              # the pages: hiring_overview.py, open/closed/upcoming_roles.py, about.py
│       └── modules/            # overview.py, screening.py (open/closed roles, reports), upcoming.py
├── tests/                      # offline test suite (fake LLM, in-memory store), 231 tests
├── sample_data/                # sample job + 4 resumes; inbox/devops-architect: JD + 10 resumes;
│                               #   title_fairness/: resume pairs that differ only in job title
│                               #   semantic_check/: resumes that differ only in one line's meaning
├── scripts/
│   ├── env.sh                  # self-contained local tools + helpers (ta_api, ta_ui, ta_ui_login, ta_test, ...)
│   ├── launcher.sh             # starts/stops the API and web page (used by the Talentenza app)
│   ├── build_app.sh            # builds Talentenza.app (Talentenza.applescript, Talentenza.command)
│   ├── claude_sandbox.sb       # macOS sandbox profile for Claude test mode
│   └── make_sample_pdfs.py     # renders sample resumes as PDFs
├── docs/s3-prerequisites.md    # what is needed before turning on S3
├── .streamlit/config.toml      # web page theme and settings
├── integrations/               # Claude Desktop config, Custom GPT instructions
├── .vscode/mcp.json            # GitHub Copilot (VS Code) MCP config
├── .github/prompts/            # Copilot prompt file: /screen-candidates
├── .mcp.json                   # Claude Code project MCP config
├── .claude/commands/           # Claude Code slash command: /screen-candidates
├── docker-compose.yml          # Postgres+pgvector, API, UI, (MCP)
├── Dockerfile
├── pyproject.toml
└── .env.example
```

---

## Installation

### Prerequisites

| Tool | Version | Notes |
|---|---|---|
| Python | 3.11+ | `uv` can install it for you |
| [uv](https://docs.astral.sh/uv/) | latest | recommended package manager (pip also works) |
| PostgreSQL + pgvector | 15+ / 0.7+ | easiest with Docker. You can skip this and use `STORAGE_BACKEND=memory` for a quick try |
| An LLM API key | optional | Anthropic (Claude) **or** OpenAI. Not needed when you use the agent from GitHub Copilot or Claude via MCP |

### 1. Get the code and install dependencies

```bash
git clone https://github.com/Malavika1113/recruit-manager.git
cd recruit-manager
uv sync --extra dev            # creates .venv, installs everything (incl. test tools)
```

<details><summary>Using pip instead</summary>

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
```
If you use pip, drop the `uv run` prefix from the commands below.
</details>

### 2. Start PostgreSQL with pgvector

```bash
docker compose up -d db
```

To use your own PostgreSQL server instead, install the [pgvector](https://github.com/pgvector/pgvector#installation) extension, create a database, and set `DATABASE_URL`.
The app runs `CREATE EXTENSION IF NOT EXISTS vector` itself, so its database user needs permission to do that, or a superuser has to enable the extension once.

### 3. Configure

```bash
cp .env.example .env           # Windows PowerShell: Copy-Item .env.example .env
```

Choose one:
- **Own LLM:** set `ANTHROPIC_API_KEY` or `OPENAI_API_KEY`. With `LLM_PROVIDER=auto` (the default), whichever key is present is used.
- **No key:** leave both empty. The agent runs in *host mode*, and GitHub Copilot or Claude provides the reasoning through MCP.
  See [Using it without an API key](#using-it-without-an-api-key-copilot--claude-as-the-reasoning-engine).

### 4. Initialise the database

```bash
uv run talent-agent init-db
```

This step creates the tables, the HNSW vector index and the GIN full-text index. It is idempotent, and every entry point also runs it on startup.
The first run downloads the local embedding model (~130 MB, cached afterwards).

### 5. Try it on the sample data

```bash
uv run talent-agent evaluate \
  --job sample_data/job_descriptions/senior_backend_engineer.md \
  --resumes sample_data/resumes \
  --output reports/sample.md
```

To exercise PDF parsing, run `uv run python scripts/make_sample_pdfs.py` and then pass `--resumes sample_data/resumes_pdf`.

### Run everything with Docker

```bash
cp .env.example .env           # add your API key
docker compose up --build      # db + API (:8000) + UI (:8501)
docker compose --profile mcp up --build   # also the remote MCP endpoint (:8765/mcp)
```

---

## Configuration

All settings come from environment variables or `.env`. See [`.env.example`](.env.example) for the full list.

| Variable | Default | Description |
|---|---|---|
| `LLM_PROVIDER` | `auto` | `auto` (use whichever key is set, else host mode), `anthropic`, `openai`, `host` (never use a server-side LLM), or `claude_code` ([Claude test mode](#claude-test-mode-macos-personal-testing)) |
| `MCP_CLIENT_LLM` | `auto` | MCP only. When to use the client's model through MCP sampling: `auto` (only when there is no key), `always`, `never` |
| `LLM_MODEL` | provider default | `claude-sonnet-5-5` / `gpt-5`. Any model that supports tool calling works |
| `LLM_TEMPERATURE` | `0` | Ignored for OpenAI reasoning models |
| `LLM_MAX_TOKENS` | `4096` | Maximum length of each model answer |
| `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` | — | Credentials |
| `OPENAI_BASE_URL` | — | OpenAI-compatible endpoint (Azure OpenAI, vLLM, Ollama, LM Studio) |
| `CLAUDE_CODE_OAUTH_TOKEN` | — | Claude test mode only: token created by `ta_claude_login`, kept in `.env` |
| `CLAUDE_CODE_PATH`, `CLAUDE_CODE_RUN_DIR` | set by `ta_api_claude` / `.local-env/claude` | Claude test mode only: the Claude Code program and its sandboxed working folder |
| `EMBEDDING_PROVIDER` | `fastembed` | `fastembed` (local, free), `openai`, `hash` (tests only) |
| `EMBEDDING_MODEL` / `EMBEDDING_DIM` | `BAAI/bge-small-en-v1.5` / `384` | For OpenAI use `text-embedding-3-small` / `1536` |
| `STORAGE_BACKEND` | `postgres` | `memory` for a no-database demo (nothing is persisted) |
| `DATABASE_URL` | `postgresql+psycopg://talent:talent@localhost:5432/talent` | SQLAlchemy URL |
| `RETRIEVAL_TOP_K` | `6` | Evidence passages retrieved per requirement per candidate |
| `EVIDENCE_SUPPORT_CHECK` | `true` | Second LLM call per candidate that checks whether the quotes behind level 4-5 ratings support the requirement. `false` saves time and cost |
| `MAX_PARALLEL_LLM_CALLS` | `4` | Max concurrent graph branches. Lower it if you hit rate limits |
| `INTERVIEW_TOP_N` | `3` | Candidates who get a tailored interview kit |
| `QUESTIONS_PER_CANDIDATE` | `8` | Questions per tailored kit |
| `INBOX_DIR` | `my_inputs` | Folder-based screening: one folder per role (job description + `resumes/`) |
| `REPORTS_DIR` | `reports` | Where role reports, closed-role archives and review packs are saved |
| `INBOX_EVALUATE_ON_START` | `false` | Scan the inbox when the API starts and evaluate new or changed roles |
| `AUTH_TOKEN` | — | If set, the REST API and the HTTP MCP endpoint require `Authorization: Bearer <token>` |
| `CLOSED_ROLE_RETENTION_DAYS` | `183` | Days a closed role is kept before the page reminds you to review it |
| `INBOX_S3_BUCKET`, `INBOX_S3_PREFIX` | — | Optional: also read roles from this Amazon S3 bucket and prefix (read-only). See *Resumes from Amazon S3* |
| `INBOX_S3_REGION`, `INBOX_S3_PROFILE`, `INBOX_S3_ENDPOINT_URL` | — | AWS region, named AWS profile, and an endpoint only for S3-compatible storage |
| `UI_USERNAME`, `UI_PASSWORD_HASH` | — | Web page login, set with `ta_ui_login` (only a salted PBKDF2 hash of the password is stored). Empty: the page stays locked |
| `PUBLIC_API_URL` | — | Public HTTPS URL advertised in `/openapi.json` (needed for ChatGPT GPT Actions) |
| `API_URL` | `http://localhost:8000` | Where the Streamlit UI finds the API |
| `API_HOST`, `API_PORT` | `0.0.0.0`, `8000` | Where the API listens. The Talentenza launcher uses `127.0.0.1` (this computer only) |
| `LOG_LEVEL` | `INFO` | Logging detail |

> **Changing the embedding model** changes the vector dimension. The app detects the mismatch on startup
> and refuses to run. Run `uv run talent-agent reset-index` to re-create the resume index. Evaluations are kept.

**Cost guide:** for C candidates and R requirements, a run makes 1 + 2C + 1 + (INTERVIEW_TOP_N + 1) LLM calls,
plus C·R local embedding lookups. Matching is batched into one call per candidate. Resumes you upload again cost nothing.

---

## Running the agent

| Interface | Command | URL |
|---|---|---|
| REST API | `uv run talent-agent api` | http://localhost:8000 (schema at `/openapi.json`) |
| Web UI | `uv run talent-agent ui` (start the API first) | http://localhost:8501 |
| CLI | `uv run talent-agent evaluate -j JD.md -r resumes/` | — |
| Semantic search | `uv run talent-agent search "led a Kafka migration"` | — |
| Parse only (no LLM) | `uv run talent-agent parse resume.pdf` | — |
| Title fairness check (no LLM) | `uv run talent-agent check-titles <report.json> <pairs.json>` | — |
| Meaning check (no LLM) | `uv run talent-agent check-semantics <report.json> <expectations.json>` | — |
| MCP (local) | `uv run talent-agent mcp` | stdio |
| MCP (remote) | `uv run talent-agent mcp --transport http --port 8765` | http://localhost:8765/mcp |

The UI is called **Talentenza**. Its left-hand menu groups pages by HR module, so new modules can be
added later. The **Hiring Operations** section has four pages:
- **Overview** (the landing page): what the module does, a card per roles page with live counts (resumes, roles due to start, roles past retention) and a link to it, a **Needs your attention** list, and the four steps: plan, screen, review, close.
- **Open roles**, with five tabs:
  - **Roles**: every role in the inbox (and in the S3 bucket, if set), its job description, status and full report (see below), with a **Close role** form and a **Refresh** button.
  - **Upload & evaluate**: upload resumes and paste a job description by hand.
  - **Reports**: any past evaluation: ranking cards, the requirement matrix, evidence for each candidate (verified or unverified quotes), interview kits, and Markdown/JSON downloads.
  - **Forwarded**: review packs created for candidates (see below).
  - **Semantic search**: search across every resume indexed since the API started.
- **Closed roles**: roles that were filled, cancelled or put on hold (see below).
- **Upcoming roles**: roles planned for later (see below).

Under **General**, **About** shows the API connection, the privacy notice for Claude test mode, and the
**Stop Talentenza** button.

**🔒 Close role.** When a role is filled, cancelled or on hold, open it on the Roles tab and use **Close role**
(record why, who was hired, and a note). Its folder moves to `<INBOX_DIR>/_closed/` and its reports to
`<REPORTS_DIR>/_closed/`. Nothing is deleted, and the role is no longer evaluated. The **Closed roles** page lists
them with a read-only report and **↩ Reopen**, which moves everything back and reuses the saved results (no AI calls).
After `CLOSED_ROLE_RETENTION_DAYS` (default 183, about 6 months) that page reminds you to review whether the data
is still needed. Deleting will come in a later version.

**📅 Upcoming roles.** Save a role before hiring starts: a folder name, a planned start date picked on a calendar,
the job description and an optional note. It is stored in `<INBOX_DIR>/_upcoming/<folder>/` (`job.md`, `resumes/`,
`plan.json`) and is **not evaluated**. You can also put resumes in its `resumes/` folder ahead of time, or create
such a folder by hand. Nothing starts by itself: when the planned date arrives, the role is marked **due** on
Upcoming roles and a reminder appears on Open roles. Click **▶ Activate role** when you need it: the folder moves
into the inbox and becomes an open role. If it already has resumes, they are evaluated then (this uses the AI model).

**📤 Forward for review (test version).** In a candidate's details, enter who should review them and why,
then click **Create review pack (PDF)**. The pack has the summary, strengths and gaps, evidence per requirement,
interview questions and the original resume. Contact details are hidden unless you tick the box. Nothing is
sent: download the PDF and share it yourself. Every forward is recorded (who, when, why) and listed on the
**Forwarded** tab. Packs and the log are saved in `<REPORTS_DIR>/_forwards/`. The PDFs use the built-in fonts,
which cover Western European letters; other scripts appear as `?`.

To add a module, create `src/talent_agent/ui/modules/<name>.py` with a `render()` function, a page file
`src/talent_agent/ui/views/<name>.py` that calls it, and add the page to `PAGES` in
[`ui/streamlit_app.py`](src/talent_agent/ui/streamlit_app.py).

### Folder-based screening (no manual uploads)

Put one folder per role in the inbox (`INBOX_DIR`, default `my_inputs/`):

```
my_inputs/
├── devops-architect/
│   ├── job.md              # the job description (.md or .txt)
│   └── resumes/            # .pdf, .docx, .txt, .md
└── data-analyst/
    ├── job.md
    └── resumes/
```

With `INBOX_EVALUATE_ON_START=true`, the API scans the inbox when it starts. Each role is fingerprinted
(job description, every resume file, and the model and scoring settings):
- **Unchanged** roles load instantly from the report saved in `REPORTS_DIR` (default `reports/`), with no LLM calls.
- **New or changed** roles are evaluated one at a time in the background, then saved.

After adding resumes or editing a job description, click **Refresh** in the Roles tab: only the changed
roles are re-evaluated. Saved reports (`report.json`, `report.md`) contain candidate data; both
`my_inputs/` and `reports/` are ignored by git.

A sample role with a DevOps Architect job description and 10 resumes from junior to architect level is
in [`sample_data/inbox/devops-architect`](sample_data/inbox/devops-architect). Try it with
`cp -R sample_data/inbox/devops-architect my_inputs/`.

| Method & path | Description |
|---|---|
| `GET /api/v1/roles` | Roles in the inbox with status, title, resume count and evaluation id |
| `POST /api/v1/roles/refresh` | Rescan the inbox; evaluate new or changed roles |
| `GET /api/v1/roles/{role}/job` | The role's job description text |

### Resumes from Amazon S3 (optional)

Roles can also come from an S3 bucket, next to the local inbox. Use the same layout under a prefix:

```
s3://<INBOX_S3_BUCKET>/<INBOX_S3_PREFIX>/
├── data-engineer/
│   ├── job.md
│   └── resumes/            # .pdf, .docx, .txt, .md
└── ...
```

- **Read-only.** Talentenza only lists and downloads objects. It never writes to or deletes from the bucket.
- **Same features.** Scoring, duplicates, reports, review packs and Refresh work the same. The Roles table
  shows a **Source** column (Local or S3). Unchanged files are not downloaded again on the next Refresh.
- **Closing an S3 role** moves its reports to the archive and hides the role until it is reopened. Its files
  stay in the bucket. Upcoming roles are always local; activating one makes it a local role.
- **Name clash.** If a local folder and an S3 role have the same name, the local folder is used.
- **If S3 can't be reached** (no network, expired login, missing permission), local roles keep working and
  the error is logged.

**Setup.** S3 is off by default and has not been tested against a real bucket yet. Before turning it on,
follow **[docs/s3-prerequisites.md](docs/s3-prerequisites.md)**: AWS account and bucket, folder layout, a
read-only AWS login, installing `boto3`, the `.env` settings, network and cost, and the tests still to add.
Never put AWS access keys in `.env` or in the repository.

**Privacy:** with a bucket configured, job descriptions and resumes are downloaded from AWS to this machine.
Nothing is uploaded. Leave `INBOX_S3_BUCKET` empty to stay fully local.

---

## Using it without an API key (Copilot / Claude as the reasoning engine)

You don't need an Anthropic or OpenAI key. When the agent runs as an MCP server inside **GitHub Copilot**
(VS Code agent mode), **Claude Code** or **Claude Desktop**, the assistant you are already talking to
does the LLM work, using the model and subscription you already have.

### How it decides who reasons

Every MCP tool call picks a mode automatically. `evaluate_candidates` reports the mode it used.

```mermaid
flowchart TD
    START(["evaluate_candidates"]) --> KEY{"API key<br/>configured?"}
    KEY -->|yes| SRV["Server LLM<br/>full workflow on the server"]
    KEY -->|no| SMP{"Client offers sampling on a<br/>pre-2026-07-28 connection?"}
    SMP -->|yes| CLT["Client sampling<br/>workflow uses the assistant's model"]
    SMP -->|no| HOST["Host-driven<br/>assistant reasons, server verifies and scores"]
```

| Mode | When | What happens |
|---|---|---|
| **Server LLM** | `ANTHROPIC_API_KEY` or `OPENAI_API_KEY` is set | The full LangGraph workflow runs on the server and returns a finished report |
| **Client sampling** | No key, and the client offers MCP *sampling* on a pre-2026-07-28 protocol connection | The same LangGraph workflow runs, and each LLM step is sent to your assistant's model. The client may ask you to approve sampling |
| **Host-driven** | No key and no sampling. This is the normal case with current clients | Your assistant does the reasoning through a short sequence of tools. The server does everything else and validates every step |

> MCP spec 2026-07-28 deprecated sampling (SEP-2577) and forbids server-to-client requests during a
> tool call. **Host-driven mode is therefore the main no-key path**, and it works with every client and
> protocol version. Sampling is only used when the connection still supports it.

### What stays on the server in host-driven mode

The assistant only does the reasoning. Everything that makes the result trustworthy and repeatable stays in code:

| Server (deterministic) | Your assistant (LLM) |
|---|---|
| PDF/DOCX parsing, section detection, chunking, contact extraction | Turns the job description into requirements |
| Local embeddings + pgvector/full-text **hybrid retrieval** of evidence per requirement | Judges the retrieved evidence for each requirement, quoting it verbatim |
| **Checks every quote** against the resume and downgrades unverifiable `met` claims | Extracts the candidate profile |
| Weighted **scoring, recommendation tiers, ranking**, requirement matrix | Writes the comparison narrative (it cannot change scores or the ranking) |
| Schema validation of each submission, report storage, Markdown rendering | Writes the interview kits |

The flow, which the tools explain step by step through `next_step` and `guidelines`:

```
evaluate_candidates  (or start_screening)        → evaluation_id, candidates, JD guidelines
submit_job_requirements(evaluation_id, job)      → requirements validated
  for each candidate:
    get_candidate_evidence(evaluation_id, id)    → resume text + retrieved evidence per requirement
    submit_candidate_assessment(..., assessment, profile?) → quotes verified, candidate scored
get_ranking(evaluation_id)                        → ranking + matrix + narrative/question guidelines
finalize_screening(evaluation_id, narrative, interview_kits) → report stored, Markdown returned
```

### Setup (no key)

```bash
uv sync
cp .env.example .env        # leave ANTHROPIC_API_KEY / OPENAI_API_KEY empty
```

For storage, pick one:
- **Persistent:** run `docker compose up -d db`, then `uv run talent-agent init-db`.
- **No Docker:** set `STORAGE_BACKEND=memory` in `.env`. Results last as long as the MCP server process, which is the length of your editor session.

Embeddings are computed locally (fastembed), so no key is needed for those either.

### GitHub Copilot (VS Code)

1. Open this folder in VS Code. [`.vscode/mcp.json`](.vscode/mcp.json) registers the server. Click **Start** in that file, or run **MCP: List Servers**.
2. Open **Copilot Chat** and switch to **Agent** mode. In the tools picker, check that the `talent-agent` tools are enabled.
3. Run the bundled prompt file:
   ```
   /screen-candidates
   ```
   It asks for the job description file and the resume folder, then drives the whole flow. You can also just ask:
   > Use talent-agent to screen sample_data/resumes against sample_data/job_descriptions/senior_backend_engineer.md
4. Copilot asks you to confirm each tool call. Choose **Always allow** for the `talent-agent` tools, or enable auto-approval in Copilot settings, so the per-candidate steps don't stop for confirmation.

### Claude Code (VS Code extension or CLI)

1. Open this folder. Claude Code reads [`.mcp.json`](.mcp.json); approve the `talent-agent` server when prompted. Check with `/mcp`.
2. Run the bundled slash command ([`.claude/commands/screen-candidates.md`](.claude/commands/screen-candidates.md)):
   ```
   /screen-candidates sample_data/job_descriptions/senior_backend_engineer.md sample_data/resumes
   ```
3. Allow the `talent-agent` tools when asked. Add `"mcp__talent-agent"` to `permissions.allow` in `.claude/settings.json` to skip the prompts.

### Claude Desktop

Configure the server as in [Claude Desktop](#claude-desktop) below, with no key in `.env`, and ask:
> Screen the resumes in D:/…/sample_data/resumes against D:/…/senior_backend_engineer.md using talent-agent.

Claude follows the host-driven steps by itself. The server's MCP instructions and every tool response tell it what to do next.

### Things to know

- **Quality depends on your assistant's model.** Pick a strong model in Copilot's or Claude's model picker for the best requirement extraction and evidence judgement. Scoring and ranking are deterministic either way.
- **Tool calls scale with candidates:** about 4 + 2 × candidates calls. For large batches, an API key (server mode) is faster.
- **Hallucinated evidence is caught.** If the assistant quotes something that isn't in the resume, `submit_candidate_assessment` reports it under `unverified_quotes`, downgrades the claim, and the assistant can resubmit.
- The REST API, Streamlit "New evaluation" tab and CLI `evaluate` need a server-side LLM. Without a key they reply with a clear message (HTTP 503) pointing to MCP. Reports created through MCP are visible in the UI and the API either way.

---

## Connecting to Claude

The agent runs as an MCP server, so Claude can call its tools directly. Make sure `.env` is configured and
`init-db` has run, then pick your client.

### Claude Desktop

1. Open **Settings → Developer → Edit Config**. This opens `claude_desktop_config.json`:
   - Windows: `%APPDATA%\Claude\claude_desktop_config.json`
   - macOS: `~/Library/Application Support/Claude/claude_desktop_config.json`
2. Add the server. Use an **absolute path** to this project, with forward slashes on Windows:

   ```json
   {
     "mcpServers": {
       "talent-agent": {
         "command": "uv",
         "args": ["--directory", "D:/path/to/recruit-manager", "run", "talent-agent", "mcp"]
       }
     }
   }
   ```
   (Template: [`integrations/claude_desktop_config.example.json`](integrations/claude_desktop_config.example.json).
   If Claude can't find `uv`, use its full path. Find it with `where uv` on Windows or `which uv` on macOS/Linux.)
3. Fully quit and restart Claude Desktop. The `talent-agent` tools then appear under the tools (🔨) menu.
4. Ask, for example:
   > Evaluate the resumes in `D:/path/to/recruit-manager/sample_data/resumes` against the job description in
   > `sample_data/job_descriptions/senior_backend_engineer.md`. Then tell me who to shortlist and why.

   Claude reads the job description, calls `evaluate_candidates`, and can follow up with
   `search_resumes` or `get_evaluation(format="json")`.

### Claude Code (CLI / VS Code / JetBrains)

The repository ships a project-scoped [`.mcp.json`](.mcp.json). Open Claude Code in this folder and approve the
`talent-agent` server when prompted. To register the server yourself:

```bash
claude mcp add talent-agent -- uv --directory /absolute/path/to/recruit-manager run talent-agent mcp
# or, against the remote endpoint:
claude mcp add --transport http talent-agent http://localhost:8765/mcp --header "Authorization: Bearer $AUTH_TOKEN"
```

Run `/mcp` inside Claude Code to check that the server is connected.

### claude.ai (web) and Claude mobile

These clients connect to *remote* MCP servers through **custom connectors**:

1. Run the HTTP transport (`talent-agent mcp --transport http`, or `docker compose --profile mcp up`).
2. Expose it over HTTPS, for example `cloudflared tunnel --url http://localhost:8765` or `ngrok http 8765`.
3. In claude.ai open **Settings → Connectors → Add custom connector** and enter `https://<your-tunnel>/mcp`.
   On Team/Enterprise plans an owner may need to add the connector first.

See the [security notes](#security-notes-for-remote-mcp) before exposing the server.

---

## Connecting to ChatGPT

You can connect in two ways.

### Option A: MCP connector (recommended)

ChatGPT can use remote MCP servers as connectors/apps. The server already provides the `search` and `fetch` tools
ChatGPT expects for data sources, as well as the full tool set.

1. Start the remote server and expose it publicly over HTTPS:
   ```bash
   uv run talent-agent mcp --transport http --port 8765 --allow-dir ./sample_data
   cloudflared tunnel --url http://localhost:8765        # or: ngrok http 8765
   ```
2. In ChatGPT open **Settings → Apps & Connectors → Advanced settings** and enable **Developer mode**.
   The available plans and menu names change over time; see OpenAI's documentation on connectors and developer mode.
3. **Create** a connector. Name it `Talent Agent` and set the MCP server URL to `https://<your-tunnel>/mcp`.
   - ChatGPT's connector UI supports OAuth or no authentication, not custom headers. If `AUTH_TOKEN` is set,
     use `https://<your-tunnel>/mcp?token=<AUTH_TOKEN>`. Tokens in URLs can show up in logs, so rotate the token regularly.
4. In a chat, enable the connector from the **+ / Tools** menu and ask:
   > Using Talent Agent, evaluate these resumes against this job description: … (paste them)

   Resume files on your computer are not visible to a remote server. Paste the text into the chat (ChatGPT
   passes it through the `resumes` argument), or put the files in the `--allow-dir` folder on the server
   and refer to them by relative path.

### Option B: Custom GPT with Actions (REST API)

1. Run the API with a public URL:
   ```bash
   # .env: AUTH_TOKEN=<long random string>   PUBLIC_API_URL=https://<your-tunnel>
   uv run talent-agent api
   cloudflared tunnel --url http://localhost:8000
   ```
2. In ChatGPT go to **Explore GPTs → Create → Configure → Actions → Create new action**, then
   **Import from URL** `https://<your-tunnel>/openapi.json`.
3. Set **Authentication** to **API Key**, auth type **Bearer**, value = `AUTH_TOKEN`.
4. Paste the instructions from [`integrations/chatgpt_gpt_instructions.md`](integrations/chatgpt_gpt_instructions.md).
   The GPT calls `evaluateCandidates` (JSON, plain-text resumes), `searchResumes`, `getEvaluation` and the other endpoints.

---

## Connecting to GitHub Copilot

GitHub Copilot's **agent mode** can use MCP servers.

### VS Code

1. The repository includes [`.vscode/mcp.json`](.vscode/mcp.json):
   ```json
   {
     "servers": {
       "talent-agent": {
         "type": "stdio",
         "command": "uv",
         "args": ["--directory", "${workspaceFolder}", "run", "talent-agent", "mcp"]
       }
     }
   }
   ```
2. Open the folder in VS Code. Open `.vscode/mcp.json` and click **Start** above the server entry, or run
   **MCP: List Servers** from the Command Palette.
3. Open **Copilot Chat**, switch the mode to **Agent**, and click the **tools** icon to check that the
   `talent-agent` tools are enabled.
4. Ask:
   > #evaluate_candidates using sample_data/job_descriptions/senior_backend_engineer.md and the resumes in sample_data/resumes

   Copilot asks for confirmation before each tool call.
   With no API key configured, Copilot's own model does the reasoning. Use the `/screen-candidates`
   prompt file; see [Using it without an API key](#using-it-without-an-api-key-copilot--claude-as-the-reasoning-engine).

To make the server available in every workspace, add the same entry to your user-level MCP configuration
(**MCP: Open User Configuration**). For the remote endpoint, use
`{"type": "http", "url": "http://localhost:8765/mcp", "headers": {"Authorization": "Bearer ${input:talentToken}"}}`.
Your organisation may need to allow MCP servers in its Copilot policy.

### Other Copilot surfaces

Visual Studio, JetBrains IDEs and the Copilot CLI also read MCP configuration. Use the same command
(`uv --directory <path> run talent-agent mcp`) or the HTTP URL in each tool's MCP settings.

### Security notes for remote MCP

- Always set `AUTH_TOKEN` before exposing the HTTP endpoint. The server logs a warning when it runs without one.
- Over HTTP, `resume_paths` are **disabled** unless you pass `--allow-dir`, and then only paths inside that folder are read.
  The stdio transport runs as your own user and can read anything you can.
- Resumes contain personal data. Use synthetic data for public demos, and follow your organisation's retention policy.
  Evaluations and candidates live in your PostgreSQL database.

---

## MCP tools reference

| Tool | Purpose |
|---|---|
| `evaluate_candidates(job_description, resume_paths?, resumes?, wait=True)` | Full workflow, with the reasoning mode picked automatically. Returns a Markdown report, or the first host-driven step when there is no server LLM. `wait=False` (server mode) returns an id immediately |
| `start_screening(job_description, resume_paths?, resumes?)` | Host-driven step 1: parse and index the resumes, no LLM needed |
| `submit_job_requirements(evaluation_id, job)` | Host-driven step 2: the requirements the assistant extracted (validated `JobRequirements`) |
| `get_candidate_evidence(evaluation_id, candidate_id)` | Host-driven step 3a: resume text + hybrid-retrieved evidence for each requirement |
| `submit_candidate_assessment(evaluation_id, candidate_id, assessment, profile?)` | Host-driven step 3b: the assistant's judgement. Quotes are verified and the candidate is scored |
| `get_ranking(evaluation_id)` | Host-driven step 4: deterministic ranking + matrix + guidelines |
| `finalize_screening(evaluation_id, narrative?, interview_kits?)` | Host-driven step 5: store and return the report |
| `get_evaluation(evaluation_id, format="markdown"\|"json")` | Status and report |
| `list_evaluations(limit)` | Recent runs |
| `search_resumes(query, k, candidate_ids?)` | Hybrid semantic search over resume passages |
| `list_candidates(limit)` | Indexed candidates with extracted profiles |
| `generate_interview_questions(job_description, n)` | Role-level questions from a job description alone. Without a server LLM, returns guidelines so the assistant writes them |
| `parse_resume_document(path)` | Document intelligence only (no LLM) |
| `search(query)` / `fetch(id)` | ChatGPT-compatible data-source pair |
| Prompt `screen_candidates(job_title)` | Guided screening conversation |

## REST API reference

The API's OpenAPI schema is at `http://localhost:8000/openapi.json`. The interactive `/docs` and `/redoc` pages
are turned off, because they make the browser load files from the internet (cdn.jsdelivr.net, Google Fonts).

| Method & path | Description |
|---|---|
| `POST /api/v1/evaluations` | Multipart: `job_description`, `files[]`, `wait` (default false → `202`-style `{evaluation_id, status_url}`) |
| `POST /api/v1/evaluations/text` | JSON: `{job_description, resumes:[{name,text}], wait}` |
| `GET /api/v1/evaluations` | List evaluations |
| `GET /api/v1/evaluations/{id}` | `{summary, report}` |
| `GET /api/v1/evaluations/{id}/report.md` | Markdown report |
| `POST /api/v1/search` | `{query, k, candidate_ids?}` → resume passages |
| `GET /api/v1/candidates` | Indexed candidates |
| `POST /api/v1/interview-questions` | `{job_description, n}` → role-level interview kit |
| `GET /api/v1/roles` · `POST /api/v1/roles/refresh` | Open roles (inbox folders) and rescan |
| `POST /api/v1/roles/{role}/close` · `GET /api/v1/closed-roles` · `POST /api/v1/closed-roles/{id}/reopen` | Close, list and reopen roles |
| `GET /api/v1/upcoming-roles` · `POST /api/v1/upcoming-roles` | Upcoming roles: list (soonest first) and add `{role, job_description, planned_start, note}` |
| `GET /api/v1/upcoming-roles/{role}/job` · `PATCH /api/v1/upcoming-roles/{role}` | Its job description; change `{planned_start, note}` |
| `POST /api/v1/upcoming-roles/{role}/activate` | Move it to the open roles |
| `POST /api/v1/evaluations/{id}/candidates/{candidate_id}/forward` | `{reviewer, reason, include_contacts, forwarded_by}` → creates a PDF review pack (nothing is sent) |
| `GET /api/v1/forwards` · `GET /api/v1/forwards/{id}/pack.pdf` | List review packs; download one |
| `GET /health` | Liveness |

The web page also uses three internal endpoints, not shown in the schema: `GET /api/v1/session`,
`POST /api/v1/session/heartbeat` and `POST /api/v1/session/stop`. They let the launcher stop everything when
the page is closed or **Stop Talentenza** is pressed. All `/api/v1` endpoints require `AUTH_TOKEN` when it is set.

```bash
curl -X POST http://localhost:8000/api/v1/evaluations \
  -F "job_description=<sample_data/job_descriptions/senior_backend_engineer.md" \
  -F "files=@sample_data/resumes/priya_raman.txt" \
  -F "files=@sample_data/resumes/marcus_okafor.txt" \
  -F "wait=true"
```

---

## How matching and scoring work

1. **Requirement extraction.** Each requirement gets an id (`R1`…), category, importance, optional `min_years`, and search keywords with synonyms. It also gets a subject, an **experience type** (hands-on, operational, building, design, leadership, knowledge, other), and examples of activities that count and don't count. The report shows these under *How the job was understood*.
2. **Retrieval.** For every (candidate, requirement) pair, the query `description + keywords + activities that count` runs against that candidate's chunks only:
   - pgvector cosine ranking and PostgreSQL `ts_rank_cd` full-text ranking,
   - merged with **Reciprocal Rank Fusion** (k=60).

   Hybrid retrieval catches exact technology names (`k8s`, `RDS`) that embeddings can miss, as well as paraphrases that keywords miss.
3. **Assessment.** One structured LLM call per candidate receives every requirement with its retrieved passages. It returns the candidate's involvement (what they actually did), the answers to three questions, a confidence, up to 3 verbatim quotes, and its reasoning, plus strengths, gaps and risks.

   1. *Subject:* is the work about the same subject, a comparable one, or neither?
   2. *Activity:* is it the same kind of work, work near it, only a mention, or nothing?
   3. *Depth:* are the scope, depth and years asked for all shown?

   Fixed code turns the answers into an evidence level, so the same answers always give the same level:

   | Level | Meaning | Credit | Status |
   |---|---|---|---|
   | 5 | Direct match: same kind of work, at the depth and years asked for | 100% | met |
   | 4 | Same kind of work, smaller scope or fewer years | 80% | met |
   | 3 | Same kind of work with a comparable subject | 50% | partial |
   | 2 | Worked near it, but not the required work (e.g. taking notes or keeping records for others) | 25% | not_met |
   | 1 | Incidental mention: unrelated activity (e.g. billing), or only listed as a skill | 10% | not_met |
   | 0 | No evidence | 0% | not_met |

   For knowledge requirements (e.g. "knowledge of employment law") a relevant certificate or course counts as
   level 4; level 5 also needs the knowledge being used.

   The model judges **the work described, not job titles**: the same work under another title counts, and a
   matching title without matching work is not evidence. When a requirement asks for experience "as a [role]",
   the job-description step adds equivalent titles to its search keywords. See the [title fairness check](#title-fairness-check).
4. **Verification**, in two steps. First, each quote is fuzzy-matched against the full resume (rapidfuzz `partial_ratio ≥ 90`). If a level 4-5 rating has only unverified quotes, it drops to level 3 with confidence ≤ 0.4.
   Then a separate LLM call ([`support.py`](src/talent_agent/matching/support.py)) gets the quotes behind each remaining level 4-5 rating, without the
   rating or the reasoning, and answers whether each one shows the experience asked for. If none does, the level drops to 2 and the report
   flags it. Turn this off with `EVIDENCE_SUPPORT_CHECK=false`. In host-driven MCP mode the client's model does the judging, so this
   second call isn't made.
5. **Scoring** ([`ScoringPolicy`](src/talent_agent/matching/scoring.py)):
   - **Weights:** must-have = 3, nice-to-have = 1.
   - **Credit per evidence level:** see the table above. `unclear` (too vague to judge) earns 15%.
   - **Score** = 100 × earned / possible.
   - **Must-have coverage** = average credit of the must-haves (`unclear` counts as 0).
   - **Recommendation:**
     - `strong_yes`: score ≥ 80 and must-have coverage ≥ 90%
     - `yes`: score ≥ 65 and must-have coverage ≥ 75%
     - `maybe`: score ≥ 45
     - `no`: anything lower
   - **Ranking:** by recommendation tier, then score.
6. **Possible duplicates** ([`duplicates.py`](src/talent_agent/matching/duplicates.py)). Resumes in one ranking that share
   an email, a phone number (last 9 digits) or a full name (ignoring case, accents, punctuation and word order) are
   flagged on the page and in the report. Nothing is merged or removed, because two people can share a name, so a
   person decides. In folder screening, an identical copy of a file counts once.
7. **Comparison and interview kits.** The LLM explains the ranking without changing it. It then writes a role-level kit, plus tailored kits for the top-N candidates. Tailored kits contain technical, verification and gap-probe questions, plus behavioral and situational ones, each with "strong answer" signals.

### Title fairness check

The same work often has different job titles at different employers ("DevOps Engineer", "Platform Engineer",
"Site Reliability Engineer"). The check makes sure a candidate isn't scored down for their title:

- [`sample_data/title_fairness/devops-title-check/`](sample_data/title_fairness/devops-title-check) is a role
  with two **pairs of made-up resumes**. In each pair the work history is identical, and only the name,
  contact details and job title differ.
- [`pairs.json`](sample_data/title_fairness/devops-title-check/pairs.json) lists the pairs and the allowed
  score difference (5 points).
- `talent-agent check-titles` reads a report that was already produced (no AI calls). A pair passes when its
  scores are within the allowed difference and the recommendation is the same. It also lists the
  requirements judged differently, to explain any gap.

To run it in [Claude test mode](#claude-test-mode-macos-personal-testing) (this sends the 4 made-up resumes to Anthropic):

```bash
cp -R sample_data/title_fairness/devops-title-check cloud_test_inputs/
# start Talentenza, click Refresh on Open roles, wait until the role is evaluated, then:
source scripts/env.sh
uv run talent-agent check-titles reports/_claude/devops-title-check/report.json \
  sample_data/title_fairness/devops-title-check/pairs.json
```

The model's judgement can vary between runs, so one run can't tell a title bias from chance. After changing a
prompt, evaluate the role several times and look at the direction too: a gap that always favours the same title
is a warning even when it is within the limit.

### Meaning check

Mentioning a skill is not the same as doing the work. This check uses
[`sample_data/semantic_check/kubernetes-operations/`](sample_data/semantic_check/kubernetes-operations): a role
that asks for "operational experience on Kubernetes" and 5 made-up resumes that are identical except for the
name, contact details and the Kubernetes line:

| Kubernetes line | Expected level |
|---|---|
| Operated production clusters | 5 |
| Deployed services to clusters | 4 |
| Developed applications that another team ran on Kubernetes | 2 |
| Calculated the billing for clusters | 1 |
| No mention | 0 |

It passes when the levels fall in that order and the billing line stays at level 1 or lower. The command makes
no AI calls; evaluating the role first does (in Claude test mode it sends the 5 made-up resumes to Anthropic):

```bash
cp -R sample_data/semantic_check/kubernetes-operations cloud_test_inputs/
# click Refresh on Open roles, wait until the role is evaluated, then:
uv run talent-agent check-semantics reports/_claude/kubernetes-operations/report.json \
  sample_data/semantic_check/kubernetes-operations/expectations.json
```

## Testing

```bash
uv run pytest                 # offline: fake LLM, in-memory store, hashing embedder (231 tests)
uv run pytest --cov=talent_agent
uv run ruff check src tests
```

The suite covers parsing (TXT and generated PDFs), section and contact extraction, chunking, BM25/RRF hybrid search,
evidence verification, scoring, the full LangGraph run (fan-out, error isolation, deduplication), and the REST API (including auth).
It also covers LLM mode selection and the no-key paths over the real MCP protocol, with an in-memory client:
- a host-driven screening driven entirely through the step tools;
- legacy MCP sampling running the full workflow on the "client's model";
- a current-protocol client falling back to host-driven mode.

The Talentenza features are covered too:
- folder-based screening: saved reports, incremental re-evaluation, identical copies counted once;
- possible duplicates and phone numbers in many country formats;
- PDF review packs (contact hiding, the log, the download);
- close, reopen and the retention reminder; upcoming roles and activation;
- the web pages, rendered in memory: login and logout, Overview, Open, Closed and Upcoming roles, About;
- Claude test mode (sandbox, token handling and error handling, without calling Claude) and the page session used by the launcher;
- the title fairness check: the sample pairs really differ only in title, and the pass/fail rules;
- evidence levels, the support check (including missing answers and older reports) and the meaning check.

The S3 source has no tests yet; see [docs/s3-prerequisites.md](docs/s3-prerequisites.md).

## Troubleshooting

| Symptom | Fix |
|---|---|
| `ANTHROPIC_API_KEY is not set` | Fill in `.env`, or use `LLM_PROVIDER=auto` / `host` |
| `No server-side LLM is configured` (API 503 / CLI) | Expected in host mode: add a key, or run the screening from Copilot or Claude via MCP |
| Assistant stops after `evaluate_candidates` returns JSON | Ask it to "follow next_step", or use `/screen-candidates`, which walks the whole host-driven flow |
| `could not connect to server` | `docker compose up -d db`; check `DATABASE_URL` |
| `extension "vector" is not available` | Use the `pgvector/pgvector` image or install pgvector |
| `resume_chunks.embedding has dimension …` | You changed the embedding model; run `talent-agent reset-index` |
| PDF gives "may be scanned" warning | Run OCR first, e.g. `ocrmypdf in.pdf out.pdf` |
| Rate-limit errors | Lower `MAX_PARALLEL_LLM_CALLS` |
| MCP server not showing in Claude Desktop | Use absolute paths, the full path to `uv`, and restart the app fully. Logs are in `%APPDATA%\Claude\logs` / `~/Library/Logs/Claude` |
| Copilot doesn't list the tools | Make sure Chat is in **Agent** mode, start the server from `mcp.json`, and check **MCP: List Servers → Show Output** |

## Extending

- **Another LLM:** add a branch in [`llm/factory.py`](src/talent_agent/llm/factory.py), or point `OPENAI_BASE_URL` at any OpenAI-compatible server.
- **Custom scoring:** pass a `ScoringPolicy` (weights, thresholds) to `build_workflow`.
- **Human-in-the-loop:** compile the graph with a LangGraph checkpointer and `interrupt_before=["compare"]` so a recruiter can review assessments before the report is finalised.
- **Scanned PDFs:** add an OCR step in [`ingestion/loaders.py`](src/talent_agent/ingestion/loaders.py).
- **Observability:** set `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` to trace each graph run.

## Claude test mode (macOS, personal testing)

Runs the full agent and web UI on your own Claude plan, without an API key, by calling the Claude Code
program bundled with the VS Code extension in the background. **Not private:** job descriptions and full
resumes are sent to Anthropic, so use made-up resumes only.

```bash
source scripts/env.sh
ta_claude_login     # once: creates a separate token, stored only in .env
ta_api_claude       # reads roles only from cloud_test_inputs/, never my_inputs/
ta_ui               # in a second terminal
```

The Claude process has no tools and runs in a macOS sandbox (`scripts/claude_sandbox.sb`): it cannot read
user files, start other programs, or write outside `.local-env/claude/`. For real products use an API key.

### Web page login

The web page shows nothing until you log in. Set the username and password once (the password is typed
hidden and saved in `.env` only as a salted hash), then restart the web page:

```bash
source scripts/env.sh
ta_ui_login
```

**Log out** is on the About page. Reloading the browser tab asks for the login again. The login protects
the web page; the API itself is protected separately by `AUTH_TOKEN`.

### Talentenza app (Claude test mode)

Build the app once (uses macOS's built-in `osacompile`, nothing is downloaded):

```bash
bash scripts/build_app.sh                               # creates Talentenza.app in this folder
ln -s "$PWD/Talentenza.app" ~/Desktop/Talentenza        # optional Desktop shortcut
```

Double-click **Talentenza**. It checks the setup (an alert explains any problem), then opens a Terminal
window that starts the API and web page and opens http://localhost:8501 (no Enter key needed). It stops
everything when that window is closed, when **Stop Talentenza** is pressed, or when the page has been
closed for about two minutes (a running evaluation finishes first). Double-clicking while it runs opens
the page. Logs: `.local-env/logs/` (`api.log`, `ui.log`). Timing can be changed with
`TALENTENZA_IDLE_SECONDS` and `TALENTENZA_FIRST_PAGE_SECONDS`. Without the app:
`bash scripts/launcher.sh` (Ctrl+C stops it).
