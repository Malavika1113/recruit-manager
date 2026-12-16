# Talent Agent

An evidence-grounded recruitment agent. You give it a job description and a set of resumes (PDF, DOCX,
TXT, MD). It then:

1. **Reads the job description** and turns it into atomic, verifiable requirements (must-have vs nice-to-have).
2. **Parses each resume**: text extraction, section detection, contact extraction, section-aware chunking.
3. **Extracts a structured profile** for each candidate: skills, experience, education and certifications.
4. **Indexes resumes for semantic search**: PostgreSQL + pgvector, using hybrid vector and full-text retrieval.
5. **Matches evidence against each requirement**, citing verbatim quotes. The system then **checks that each quote really appears in the resume**.
6. **Scores and ranks candidates** with deterministic, auditable rules, and builds a requirement-by-candidate matrix.
7. **Writes a comparison** for the hiring manager.
8. **Generates interview kits**: role-level questions, plus questions tailored to each shortlisted candidate that probe gaps and verify claims.

You can use it from a **web UI (Streamlit)**, a **REST API (FastAPI)**, a **CLI**, or as an **MCP server**,
which lets you run it from **Claude** (Desktop, Code, claude.ai), **ChatGPT** and **GitHub Copilot**.

**An API key is optional.** With an Anthropic or OpenAI key, the agent reasons on its own. Without one,
run it from **GitHub Copilot or Claude in VS Code** (or Claude Desktop) and *your assistant's own model*
does the reasoning, while the agent still does the parsing, retrieval, evidence checks, scoring and ranking.
See [Using it without an API key](#using-it-without-an-api-key-copilot--claude-as-the-reasoning-engine).

> âš–ï¸ **Decision support only.** Scores summarise what the resumes say. A human makes the hiring decision.
> The prompts tell the model to ignore protected characteristics and to treat resume text as data, never as instructions.

---

## Contents

- [Architecture](#architecture)
- [Project layout](#project-layout)
- [Installation](#installation)
- [Configuration](#configuration)
- [Running the agent](#running-the-agent)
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

---

## Architecture

```
          â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€ Interfaces â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”
          â”‚ Streamlit UI â†’ FastAPI REST API    â”‚
          â”‚ CLI (typer)                        â”‚      Claude / ChatGPT / Copilot
          â”‚ MCP server (stdio | HTTP)  â—„â”€â”€â”€â”€â”€â”€â”€â”¼â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€ via MCP
          â””â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”¬â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”˜
                          â–¼
              EvaluationService (use cases)
                          â–¼
 â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€ LangGraph workflow â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”
 â”‚ parse_job â”€â”¬â”€â–º ingest_resume Ã—N â”€â–º plan_assessment â”€â”¬â”€â–º assess_candidate Ã—N â”€â–º rank â”€â–º compare
 â”‚            â”‚   (parallel)                           â”‚      (parallel)                     â”‚
 â”‚            â”‚                                         â”‚             â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”˜
 â”‚            â”‚                                         â”‚             â–¼
 â”‚            â”‚                                         â”‚      interview_kit Ã—(top N + 1) â”€â–º finalize
 â””â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”˜
        â”‚                â”‚                 â”‚                  â”‚
        â–¼                â–¼                 â–¼                  â–¼
  LLM Analyst     Document intelligence   Hybrid RAG       Deterministic scoring
  (Claude/GPT,    (pdfplumber, pypdf,     (pgvector +      + evidence verification
  structured      python-docx, sections,  Postgres FTS,    (rapidfuzz)
  output)         chunking, contacts)     RRF fusion)
                                           â”‚
                                           â–¼
                                PostgreSQL (candidates, chunks,
                                evaluations, candidate_results)
```

| Capability | Where it lives |
|---|---|
| **Document intelligence** | [`ingestion/`](src/talent_agent/ingestion): PDF extraction with pdfplumber and a pypdf fallback, DOCX including tables, text normalisation (ligatures, bullets, hyphenation), section detection, regex contact extraction, section-aware chunking |
| **Information extraction** | [`llm/analyst.py`](src/talent_agent/llm/analyst.py) plus [`domain/schemas.py`](src/talent_agent/domain/schemas.py): Pydantic schemas passed to `with_structured_output`, so the model has to return validated JSON |
| **Semantic search (RAG)** | [`storage/`](src/talent_agent/storage): pgvector HNSW cosine search plus PostgreSQL full-text search, merged with Reciprocal Rank Fusion, with retrieval filtered to one candidate during matching |
| **Multi-step workflow** | [`graph/`](src/talent_agent/graph): a LangGraph `StateGraph` that uses `Send` fan-out/fan-in for parallel resume ingestion, assessment and question generation, with per-branch error isolation |
| **Structured decision support** | [`matching/`](src/talent_agent/matching): quote verification, weighted scoring, recommendation tiers, ranking and the requirement matrix. Output is an `EvaluationReport` in JSON or Markdown |

Design choices:

- **The LLM classifies; code decides.** The LLM labels each requirement `met / partial / not_met / unclear` and quotes its evidence. Scores, tiers and ranking come from a fixed [`ScoringPolicy`](src/talent_agent/matching/scoring.py), so the same input always gives the same ranking, and you can tune the policy without editing prompts.
- **Guards against hallucinated evidence.** Every quote is fuzzy-matched against the resume text. If a `met` rests only on quotes that can't be found, it is downgraded to `partial`. Each candidate gets an evidence-verification rate.
- **Provider-agnostic.** The graph depends on an `Analyst` protocol and a `Store` protocol. Switching between Claude and OpenAI is a config change, and tests run against fakes.
- **Idempotent ingestion.** Resumes are keyed by SHA-256. Re-uploading a file reuses its profile and chunks, so it costs no extra LLM calls.

## Project layout

```
talent-manager/
â”œâ”€â”€ src/talent_agent/
â”‚   â”œâ”€â”€ config.py               # typed settings (pydantic-settings, .env)
â”‚   â”œâ”€â”€ logging_config.py
â”‚   â”œâ”€â”€ cli.py                  # `talent-agent` command
â”‚   â”œâ”€â”€ domain/schemas.py       # all Pydantic models (LLM output + workflow records)
â”‚   â”œâ”€â”€ ingestion/              # document intelligence (no LLM)
â”‚   â”‚   â”œâ”€â”€ loaders.py          #   PDF / DOCX / TXT â†’ normalised text
â”‚   â”‚   â”œâ”€â”€ sections.py         #   section detection, contact extraction
â”‚   â”‚   â”œâ”€â”€ chunker.py          #   section-aware chunking
â”‚   â”‚   â””â”€â”€ pipeline.py         #   parse_resume() â†’ ParsedResume
â”‚   â”œâ”€â”€ llm/
â”‚   â”‚   â”œâ”€â”€ factory.py          # Claude / OpenAI chat model
â”‚   â”‚   â”œâ”€â”€ embeddings.py       # fastembed (local) / OpenAI / hash
â”‚   â”‚   â”œâ”€â”€ prompts.py          # all prompts, incl. fairness rules
â”‚   â”‚   â”œâ”€â”€ analyst.py          # every LLM task behind the Analyst protocol
â”‚   â”‚   â””â”€â”€ sampling.py         # analyst backed by the MCP client's model (sampling)
â”‚   â”œâ”€â”€ storage/
â”‚   â”‚   â”œâ”€â”€ base.py             # Store protocol, RRF, BM25
â”‚   â”‚   â”œâ”€â”€ models.py           # SQLAlchemy + pgvector tables
â”‚   â”‚   â”œâ”€â”€ postgres.py         # hybrid retrieval, persistence
â”‚   â”‚   â””â”€â”€ memory.py           # in-memory twin (tests/demos)
â”‚   â”œâ”€â”€ matching/
â”‚   â”‚   â”œâ”€â”€ evidence.py         # quote verification
â”‚   â”‚   â”œâ”€â”€ scoring.py          # scoring policy, ranking, matrix
â”‚   â”‚   â””â”€â”€ pipeline.py         # evidence retrieval, scoring, report assembly (shared)
â”‚   â”œâ”€â”€ graph/
â”‚   â”‚   â”œâ”€â”€ state.py            # workflow state + reducers
â”‚   â”‚   â”œâ”€â”€ nodes.py            # node implementations
â”‚   â”‚   â””â”€â”€ workflow.py         # LangGraph wiring
â”‚   â”œâ”€â”€ services/
â”‚   â”‚   â”œâ”€â”€ container.py        # composition root
â”‚   â”‚   â”œâ”€â”€ evaluation.py       # use cases shared by every interface
â”‚   â”‚   â”œâ”€â”€ host_workflow.py    # host-driven screening (assistant reasons, server scores)
â”‚   â”‚   â””â”€â”€ report.py           # Markdown rendering
â”‚   â”œâ”€â”€ api/                    # FastAPI app + request models
â”‚   â”œâ”€â”€ mcp_server/
â”‚   â”‚   â”œâ”€â”€ server.py           # MCP tools for Claude / ChatGPT / Copilot
â”‚   â”‚   â””â”€â”€ reasoning.py        # picks server LLM / client sampling / host-driven
â”‚   â””â”€â”€ ui/streamlit_app.py     # Streamlit front end
â”œâ”€â”€ tests/                      # offline test suite (fake LLM, in-memory store)
â”œâ”€â”€ sample_data/                # sample job description + 4 resumes
â”œâ”€â”€ scripts/make_sample_pdfs.py # renders sample resumes as PDFs
â”œâ”€â”€ integrations/               # Claude Desktop config, Custom GPT instructions
â”œâ”€â”€ .vscode/mcp.json            # GitHub Copilot (VS Code) MCP config
â”œâ”€â”€ .github/prompts/            # Copilot prompt file: /screen-candidates
â”œâ”€â”€ .mcp.json                   # Claude Code project MCP config
â”œâ”€â”€ .claude/commands/           # Claude Code slash command: /screen-candidates
â”œâ”€â”€ docker-compose.yml          # Postgres+pgvector, API, UI, (MCP)
â”œâ”€â”€ Dockerfile
â”œâ”€â”€ pyproject.toml
â””â”€â”€ .env.example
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
cd talent-manager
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
| `LLM_PROVIDER` | `auto` | `auto` (use whichever key is set, else host mode), `anthropic`, `openai`, or `host` (never use a server-side LLM) |
| `MCP_CLIENT_LLM` | `auto` | MCP only. When to use the client's model through MCP sampling: `auto` (only when there is no key), `always`, `never` |
| `LLM_MODEL` | provider default | `claude-sonnet-5-5` / `gpt-5`. Any model that supports tool calling works |
| `LLM_TEMPERATURE` | `0` | Ignored for OpenAI reasoning models |
| `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` | â€” | Credentials |
| `OPENAI_BASE_URL` | â€” | OpenAI-compatible endpoint (Azure OpenAI, vLLM, Ollama, LM Studio) |
| `EMBEDDING_PROVIDER` | `fastembed` | `fastembed` (local, free), `openai`, `hash` (tests only) |
| `EMBEDDING_MODEL` / `EMBEDDING_DIM` | `BAAI/bge-small-en-v1.5` / `384` | For OpenAI use `text-embedding-3-small` / `1536` |
| `STORAGE_BACKEND` | `postgres` | `memory` for a no-database demo (nothing is persisted) |
| `DATABASE_URL` | `postgresql+psycopg://talent:talent@localhost:5432/talent` | SQLAlchemy URL |
| `RETRIEVAL_TOP_K` | `4` | Evidence passages retrieved per requirement per candidate |
| `MAX_PARALLEL_LLM_CALLS` | `4` | Max concurrent graph branches. Lower it if you hit rate limits |
| `INTERVIEW_TOP_N` | `3` | Candidates who get a tailored interview kit |
| `QUESTIONS_PER_CANDIDATE` | `8` | Questions per tailored kit |
| `AUTH_TOKEN` | â€” | If set, the REST API and the HTTP MCP endpoint require `Authorization: Bearer <token>` |
| `PUBLIC_API_URL` | â€” | Public HTTPS URL advertised in `/openapi.json` (needed for ChatGPT GPT Actions) |
| `API_URL` | `http://localhost:8000` | Where the Streamlit UI finds the API |

> **Changing the embedding model** changes the vector dimension. The app detects the mismatch on startup
> and refuses to run. Run `uv run talent-agent reset-index` to re-create the resume index. Evaluations are kept.

**Cost guide:** for C candidates and R requirements, a run makes 1 + 2C + 1 + (INTERVIEW_TOP_N + 1) LLM calls,
plus CÂ·R local embedding lookups. Matching is batched into one call per candidate. Resumes you upload again cost nothing.

---

## Running the agent

| Interface | Command | URL |
|---|---|---|
| REST API | `uv run talent-agent api` | http://localhost:8000/docs |
| Web UI | `uv run talent-agent ui` (start the API first) | http://localhost:8501 |
| CLI | `uv run talent-agent evaluate -j JD.md -r resumes/` | â€” |
| Semantic search | `uv run talent-agent search "led a Kafka migration"` | â€” |
| Parse only (no LLM) | `uv run talent-agent parse resume.pdf` | â€” |
| MCP (local) | `uv run talent-agent mcp` | stdio |
| MCP (remote) | `uv run talent-agent mcp --transport http --port 8765` | http://localhost:8765/mcp |

The UI has three tabs:
- **New evaluation**: upload resumes and paste a job description.
- **Report**: ranking cards, the requirement matrix, evidence for each candidate (verified or unverified quotes), interview kits, and Markdown/JSON downloads.
- **Semantic search**: search across every indexed resume.

---

## Using it without an API key (Copilot / Claude as the reasoning engine)

You don't need an Anthropic or OpenAI key. When the agent runs as an MCP server inside **GitHub Copilot**
(VS Code agent mode), **Claude Code** or **Claude Desktop**, the assistant you are already talking to
does the LLM work, using the model and subscription you already have.

### How it decides who reasons

Every MCP tool call picks a mode automatically. `evaluate_candidates` reports the mode it used.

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
evaluate_candidates  (or start_screening)        â†’ evaluation_id, candidates, JD guidelines
submit_job_requirements(evaluation_id, job)      â†’ requirements validated
  for each candidate:
    get_candidate_evidence(evaluation_id, id)    â†’ resume text + retrieved evidence per requirement
    submit_candidate_assessment(..., assessment, profile?) â†’ quotes verified, candidate scored
get_ranking(evaluation_id)                        â†’ ranking + matrix + narrative/question guidelines
finalize_screening(evaluation_id, narrative, interview_kits) â†’ report stored, Markdown returned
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
> Screen the resumes in D:/â€¦/sample_data/resumes against D:/â€¦/senior_backend_engineer.md using talent-agent.

Claude follows the host-driven steps by itself. The server's MCP instructions and every tool response tell it what to do next.

### Things to know

- **Quality depends on your assistant's model.** Pick a strong model in Copilot's or Claude's model picker for the best requirement extraction and evidence judgement. Scoring and ranking are deterministic either way.
- **Tool calls scale with candidates:** about 4 + 2 Ã— candidates calls. For large batches, an API key (server mode) is faster.
- **Hallucinated evidence is caught.** If the assistant quotes something that isn't in the resume, `submit_candidate_assessment` reports it under `unverified_quotes`, downgrades the claim, and the assistant can resubmit.
- The REST API, Streamlit "New evaluation" tab and CLI `evaluate` need a server-side LLM. Without a key they reply with a clear message (HTTP 503) pointing to MCP. Reports created through MCP are visible in the UI and the API either way.

---

## Connecting to Claude

The agent runs as an MCP server, so Claude can call its tools directly. Make sure `.env` is configured and
`init-db` has run, then pick your client.

### Claude Desktop

1. Open **Settings â†’ Developer â†’ Edit Config**. This opens `claude_desktop_config.json`:
   - Windows: `%APPDATA%\Claude\claude_desktop_config.json`
   - macOS: `~/Library/Application Support/Claude/claude_desktop_config.json`
2. Add the server. Use an **absolute path** to this project, with forward slashes on Windows:

   ```json
   {
     "mcpServers": {
       "talent-agent": {
         "command": "uv",
         "args": ["--directory", "D:/path/to/talent-manager", "run", "talent-agent", "mcp"]
       }
     }
   }
   ```
   (Template: [`integrations/claude_desktop_config.example.json`](integrations/claude_desktop_config.example.json).
   If Claude can't find `uv`, use its full path. Find it with `where uv` on Windows or `which uv` on macOS/Linux.)
3. Fully quit and restart Claude Desktop. The `talent-agent` tools then appear under the tools (ðŸ”¨) menu.
4. Ask, for example:
   > Evaluate the resumes in `D:/path/to/talent-manager/sample_data/resumes` against the job description in
   > `sample_data/job_descriptions/senior_backend_engineer.md`. Then tell me who to shortlist and why.

   Claude reads the job description, calls `evaluate_candidates`, and can follow up with
   `search_resumes` or `get_evaluation(format="json")`.

### Claude Code (CLI / VS Code / JetBrains)

The repository ships a project-scoped [`.mcp.json`](.mcp.json). Open Claude Code in this folder and approve the
`talent-agent` server when prompted. To register the server yourself:

```bash
claude mcp add talent-agent -- uv --directory /absolute/path/to/talent-manager run talent-agent mcp
# or, against the remote endpoint:
claude mcp add --transport http talent-agent http://localhost:8765/mcp --header "Authorization: Bearer $AUTH_TOKEN"
```

Run `/mcp` inside Claude Code to check that the server is connected.

### claude.ai (web) and Claude mobile

These clients connect to *remote* MCP servers through **custom connectors**:

1. Run the HTTP transport (`talent-agent mcp --transport http`, or `docker compose --profile mcp up`).
2. Expose it over HTTPS, for example `cloudflared tunnel --url http://localhost:8765` or `ngrok http 8765`.
3. In claude.ai open **Settings â†’ Connectors â†’ Add custom connector** and enter `https://<your-tunnel>/mcp`.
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
2. In ChatGPT open **Settings â†’ Apps & Connectors â†’ Advanced settings** and enable **Developer mode**.
   The available plans and menu names change over time; see OpenAI's documentation on connectors and developer mode.
3. **Create** a connector. Name it `Talent Agent` and set the MCP server URL to `https://<your-tunnel>/mcp`.
   - ChatGPT's connector UI supports OAuth or no authentication, not custom headers. If `AUTH_TOKEN` is set,
     use `https://<your-tunnel>/mcp?token=<AUTH_TOKEN>`. Tokens in URLs can show up in logs, so rotate the token regularly.
4. In a chat, enable the connector from the **+ / Tools** menu and ask:
   > Using Talent Agent, evaluate these resumes against this job description: â€¦ (paste them)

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
2. In ChatGPT go to **Explore GPTs â†’ Create â†’ Configure â†’ Actions â†’ Create new action**, then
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

Interactive docs are at `http://localhost:8000/docs`.

| Method & path | Description |
|---|---|
| `POST /api/v1/evaluations` | Multipart: `job_description`, `files[]`, `wait` (default false â†’ `202`-style `{evaluation_id, status_url}`) |
| `POST /api/v1/evaluations/text` | JSON: `{job_description, resumes:[{name,text}], wait}` |
| `GET /api/v1/evaluations` | List evaluations |
| `GET /api/v1/evaluations/{id}` | `{summary, report}` |
| `GET /api/v1/evaluations/{id}/report.md` | Markdown report |
| `POST /api/v1/search` | `{query, k, candidate_ids?}` â†’ resume passages |
| `GET /api/v1/candidates` | Indexed candidates |
| `POST /api/v1/interview-questions` | `{job_description, n}` â†’ role-level interview kit |
| `GET /health` | Liveness |

```bash
curl -X POST http://localhost:8000/api/v1/evaluations \
  -F "job_description=<sample_data/job_descriptions/senior_backend_engineer.md" \
  -F "files=@sample_data/resumes/priya_raman.txt" \
  -F "files=@sample_data/resumes/marcus_okafor.txt" \
  -F "wait=true"
```

---

## How matching and scoring work

1. **Requirement extraction.** Each requirement gets an id (`R1`â€¦), category, importance, optional `min_years`, and search keywords with synonyms.
2. **Retrieval.** For every (candidate, requirement) pair, the query `description + keywords` runs against that candidate's chunks only:
   - pgvector cosine ranking and PostgreSQL `ts_rank_cd` full-text ranking,
   - merged with **Reciprocal Rank Fusion** (k=60).

   Hybrid retrieval catches exact technology names (`k8s`, `RDS`) that embeddings can miss, as well as paraphrases that keywords miss.
3. **Assessment.** One structured LLM call per candidate receives every requirement with its retrieved passages. It returns a status, a confidence, up to 3 verbatim quotes, and its reasoning, plus strengths, gaps and risks.
4. **Verification.** Each quote is fuzzy-matched against the full resume (rapidfuzz `partial_ratio â‰¥ 90`). If a `met` has only unverified quotes, it becomes `partial` with confidence â‰¤ 0.4.
5. **Scoring** ([`ScoringPolicy`](src/talent_agent/matching/scoring.py)):
   - **Weights:** must-have = 3, nice-to-have = 1.
   - **Credit per status:** met 1.0, partial 0.5, unclear 0.15, not_met 0.
   - **Score** = 100 Ã— earned / possible.
   - **Must-have coverage** = share of must-haves met (partial counts as half).
   - **Recommendation:**
     - `strong_yes`: score â‰¥ 80 and must-have coverage â‰¥ 90%
     - `yes`: score â‰¥ 65 and must-have coverage â‰¥ 75%
     - `maybe`: score â‰¥ 45
     - `no`: anything lower
   - **Ranking:** by recommendation tier, then score.
6. **Comparison and interview kits.** The LLM explains the ranking without changing it. It then writes a role-level kit, plus tailored kits for the top-N candidates. Tailored kits contain technical, verification and gap-probe questions, plus behavioral and situational ones, each with "strong answer" signals.

## Testing

```bash
uv run pytest                 # offline: fake LLM, in-memory store, hashing embedder (52 tests)
uv run pytest --cov=talent_agent
uv run ruff check src tests
```

The suite covers parsing (TXT and generated PDFs), section and contact extraction, chunking, BM25/RRF hybrid search,
evidence verification, scoring, the full LangGraph run (fan-out, error isolation, deduplication), and the REST API (including auth).
It also covers LLM mode selection and the no-key paths over the real MCP protocol, with an in-memory client:
- a host-driven screening driven entirely through the step tools;
- legacy MCP sampling running the full workflow on the "client's model";
- a current-protocol client falling back to host-driven mode.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `ANTHROPIC_API_KEY is not set` | Fill in `.env`, or use `LLM_PROVIDER=auto` / `host` |
| `No server-side LLM is configured` (API 503 / CLI) | Expected in host mode: add a key, or run the screening from Copilot or Claude via MCP |
| Assistant stops after `evaluate_candidates` returns JSON | Ask it to "follow next_step", or use `/screen-candidates`, which walks the whole host-driven flow |
| `could not connect to server` | `docker compose up -d db`; check `DATABASE_URL` |
| `extension "vector" is not available` | Use the `pgvector/pgvector` image or install pgvector |
| `resume_chunks.embedding has dimension â€¦` | You changed the embedding model; run `talent-agent reset-index` |
| PDF gives "may be scanned" warning | Run OCR first, e.g. `ocrmypdf in.pdf out.pdf` |
| Rate-limit errors | Lower `MAX_PARALLEL_LLM_CALLS` |
| MCP server not showing in Claude Desktop | Use absolute paths, the full path to `uv`, and restart the app fully. Logs are in `%APPDATA%\Claude\logs` / `~/Library/Logs/Claude` |
| Copilot doesn't list the tools | Make sure Chat is in **Agent** mode, start the server from `mcp.json`, and check **MCP: List Servers â†’ Show Output** |

## Extending

- **Another LLM:** add a branch in [`llm/factory.py`](src/talent_agent/llm/factory.py), or point `OPENAI_BASE_URL` at any OpenAI-compatible server.
- **Custom scoring:** pass a `ScoringPolicy` (weights, thresholds) to `build_workflow`.
- **Human-in-the-loop:** compile the graph with a LangGraph checkpointer and `interrupt_before=["compare"]` so a recruiter can review assessments before the report is finalised.
- **Scanned PDFs:** add an OCR step in [`ingestion/loaders.py`](src/talent_agent/ingestion/loaders.py).
- **Observability:** set `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` to trace each graph run.
