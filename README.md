# MWI Enterprise Investigation

The cloud configuration uses ChatGroq with `openai/gpt-oss-20b` for
LangGraph planning, CRAG review and query rewriting, answer drafting, and
semantic verification. Gemini `gemini-embedding-001` supplies dense vectors
for indexed passages and search queries.

Phase 1 provides a reproducible project setup, a pinned dataset manifest, a
read-only dataset profiler, and starter evaluation cases. The profiler recreates
the [dataset profile](docs/dataset_profile.md) from the published MWI files. The
[starter cases](evals/starter_cases.json) record expected answers and source
locators for future retrieval and answer evaluation.

Phase 2 builds a [derived evidence catalog](data/derived/mwi_evidence.sqlite)
with original source locators, message threads, normalized logs, and the
source database schema. See the [ingestion guide](docs/ingestion.md) for the
catalog schema and a query you can run on the real MWI records.

Phases 3–5 provide persistent text indexes, hybrid text search, and structured
retrieval for SQLite and logs. The [retrieval guide](docs/retrieval.md) documents
the commands, model configuration, and validated SQL plans.

Phases 6–7 add a typed investigation planner and a bounded executor that
follows identifiers across those tools. See the [investigation guide](docs/investigation.md)
for `plan`, `investigate`, and a real gateway-to-creator trace.

Phase 8 adds per-part evidence coverage, scoped contradiction checks, and
bounded internal retries to `investigate`. The [corrective retrieval guide](docs/correction.md)
shows how to inspect the initial and final states and reproduce a recovery.

Phases 9–10 run the investigation as a LangGraph workflow and add cited
answers to `investigate`. The [workflow and answer guide](docs/workflow.md)
covers local and hosted drafting, citation checks, and evidence-only runs.

## Setup

Use Python 3.12 or newer. From this project directory, run these commands
in PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
```

The project ZIP ships with the pinned dataset in `data/raw/mwi_dataset` and
its generated catalog and BM25/exact-ID index. Build the Gemini vectors with
your credentials. If you have a source-only copy, use Git to populate the dataset:

```powershell
git clone https://github.com/Application-Club-MNNIT/mwi_dataset.git data/raw/mwi_dataset
git -C data/raw/mwi_dataset checkout --detach 3cfed5eebc228d1e5873160a139c9e3eee271046
```

On macOS or Linux, use `python3` to create the environment and
`./.venv/bin/python` for the virtual environment commands.

An existing dataset checkout can be selected with `--dataset PATH` or the
`MWI_DATASET_PATH` environment variable. The flag takes precedence. Relative
paths are resolved from the current directory. For example, in the original
Codex workspace, from this project directory, use
`--dataset ../../work/mwi_dataset`. The supplied `.env.example` documents the
environment variable. Export it through your shell if you use it.

## Run with Groq, Gemini and Qdrant Cloud

In PowerShell 7, create a cluster at https://cloud.qdrant.io/ and copy its HTTPS URL and API key. Enter the keys into masked prompts and build the dense index.
On other shells, set the same environment variables using your shell's
credential mechanism.

```powershell
$env:GROQ_API_KEY = Read-Host "Groq key" -MaskInput
$env:GEMINI_API_KEY = Read-Host "Gemini key" -MaskInput
$env:QDRANT_URL = Read-Host "Qdrant cluster HTTPS URL"
$env:QDRANT_API_KEY = Read-Host "Qdrant key" -MaskInput
.\.venv\Scripts\python.exe -m mwi_rag index
.\.venv\Scripts\python.exe -m mwi_rag investigate 'Who led PRJ-05, and how many qualified Partner upgrades did the team target?'
```

The index command batches evidence passages through Gemini and caches
successful vectors. Dense vectors are uploaded to a generation-specific Qdrant Cloud collection. SQLite evidence, lexical indexes, and the embedding cache remain local. No local Qdrant server or database is used. Share the generated `data/index/current.json` and matching generation directory (and matching evidence catalog) with other authorized computers to reuse the same cloud collection. Old collections are retained on rebuild so existing manifests remain valid; delete unused collections manually in the cloud console. If a provider rejects the call, check API access on that
provider's project and then rerun it. The bundled lexical index supports
keyword search while credentials are being configured:

```powershell
.\.venv\Scripts\python.exe -m mwi_rag search 'copyright strikes' --mode sparse --source document
```

## Verify and regenerate

```powershell
.\.venv\Scripts\python.exe -m mwi_rag verify
.\.venv\Scripts\python.exe -m mwi_rag profile --output docs/dataset_profile.md
.\.venv\Scripts\python.exe -m mwi_rag profile --format json --output data/dataset_profile.json
.\.venv\Scripts\python.exe -m mwi_rag ingest
.\.venv\Scripts\python.exe -m mwi_rag index --lexical-only
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The first command compares all 44 files with the canonical SHA-256 manifest.
It accepts Git's CRLF checkout conversion for text files. It reports missing,
unexpected, or changed files and returns a failing exit code on a mismatch.
The snapshot does not need Git metadata to pass this check.

The profiler opens SQLite read-only and inspects the other files in place.
Outputs go to stdout or an explicit path outside the dataset. It produces the
same report for a matching snapshot whether Git uses LF or CRLF line endings.
Profiles, lexical indexing, and automated tests run without API credentials.
Hybrid search uses Gemini at query time, and the default investigation workflow
uses ChatGroq. Provider requests send the evidence needed by their respective stages.

The evaluation cases are a development set for checks against this snapshot.
They include a transaction timeline, payout arithmetic, policy, cross-source
investigations, and an unanswerable relationship. The competition README
defines the citation syntax, and any official scoring rubric should be
incorporated when it becomes available.

## Project map

| Path | Purpose |
|---|---|
| `src/mwi_rag/config.py` | Selects the raw dataset directory. |
| `src/mwi_rag/dataset_manifest.json` | Pins the dataset commit and each source file's canonical hash. |
| `src/mwi_rag/snapshot.py` | Checks that the dataset matches the pin. |
| `src/mwi_rag/profile.py` | Computes schemas, counts, coverage, and relationship checks. |
| `src/mwi_rag/report.py` | Renders the Markdown profile from structured results. |
| `src/mwi_rag/ingest/` | Parses each source and publishes the derived evidence catalog. |
| `src/mwi_rag/index/` | Builds persistent Qdrant, BM25, and exact-ID indexes with an embedding cache. |
| `src/mwi_rag/retrieval/` | Retrieves text evidence, executes validated SQL plans, and queries logs. |
| `src/mwi_rag/investigation/` | Resolves identifiers, plans and traces retrieval, assesses evidence, and runs corrections. |
| `src/mwi_rag/workflow/` | Compiles the LangGraph routes and bounded repair branches. |
| `src/mwi_rag/answer/` | Builds observations, drafts claims, and validates original source locators. |
| `tests/` | Validates the snapshot, profile, starter cases, and evidence provenance. |
