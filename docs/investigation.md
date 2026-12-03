# Phases 6–7 investigation planning and evidence retrieval

Use the [project setup](../README.md) to prepare the pinned source snapshot,
the evidence catalog, and the indexes. Run these examples from the project
directory with the virtual environment active.

```powershell
python -m mwi_rag plan 'Who led PRJ-05, and how many qualified Partner upgrades did the team target?'
python -m mwi_rag investigate 'Trace gateway reference PGW-0000001 back to the transaction and identify the creator.'
python -m mwi_rag investigate 'Who filed the notice behind STR-022, and which creator was it issued against?' --planner local --crag rules --answer-mode local --search-mode sparse
```

`plan` shows the proposed steps without running their retrieval tools.
`investigate` verifies the source snapshot and executes the plan. Both
commands return JSON. The investigation output can feed later evidence
evaluation and answer generation. See the [Phase 8 guide](correction.md) for
the coverage check and correction rounds. See the [workflow and answer guide](workflow.md)
for the LangGraph run and validated answer that `investigate` now returns.

## Phase 6. Query analysis and source routing

The planner resolves exact identifiers and aliases from the source directory.
Creator handles, employee names and email addresses, Slack user IDs, project
names, and agency names can resolve to canonical IDs. A shared alias returns
its candidate set instead of picking a single identity. Explicit identifiers
without a directory entry remain available for evidence lookup.

Each typed task declares its tool, expected evidence, scope, and dependencies.
A direct gateway capture lookup needs one log task. A question about both
the project lead and the target for Partner upgrades uses an independent
SQL lookup and communication search. Date filters accept ISO calendar dates
and timestamps with timezone offsets. The planner normalizes times to UTC
and applies a window to the tasks that request it.

ChatGroq is the default planner. Set `GROQ_API_KEY` and optionally
`MWI_PLANNER_MODEL`. The provider receives the question, resolved
candidates, and schema. The executor accepts only validated tasks with known
tools and dependencies. Use `--planner local` for dataset-specific rules
or `--planner auto` to give those rules priority.

## Phase 7. Multi-hop execution and provenance

Independent SQL and log tasks can run concurrently. Text tasks share
one access lock for text retrieval. Dependent tasks wait for
prerequisites, bind only identifiers of the declared kind, and record each
source citation that supplied a value. The executor reuses identical requests
and stops a dependent task when the required ID is missing.

The trace includes:

| Field | Contents |
|---|---|
| `task_results` | Task status, inputs from earlier tasks, evidence IDs, and structured outputs. |
| `binding_links` | The precise ID passed between tasks, the supplying field, and supporting citations. |
| `foreign_key_links` | Relationships confirmed by declared SQLite keys or documented logical joins. |
| `entity_mentions` | Evidence that mentions an identifier. Useful for following a reference while keeping its original context. |
| `timeline` | Timestamped evidence in UTC with its time role, such as log event time or email send time. |
| `evidence` | Deduplicated records, original locators, and content. |
| `unresolved_tasks` | Steps that were empty, unsupported, blocked, or failed. |

Use `--max-requests` and `--max-evidence` to tune the default budgets
of 24 tool requests and 100 records. `--search-mode sparse` runs the text
steps through the existing BM25 index without loading an embedding model.

### Verified example

The question uses gateway reference `PGW-0000001`. The log tool finds
`TXN-00001`, including the capture at `[LOG: payment_gateway.csv:3]`.
The transaction row supplies `CR-194` `[SQL: transactions:TXN-00001]`.
The creator lookup then identifies `TurboArena` `[SQL: creators:CR-194]`.
The trace carries citations from the gateway into the transaction task and
from the transaction into the creator task.

The local retrieval run recovered every expected citation from the seven starter
cases. For the payout-to-transaction attribution case, it returned the
payout row and left the attribution step unresolved because the schema has
no direct key for that relationship. Hosted plan generation and validation
were tested with simulated ChatGroq responses.
