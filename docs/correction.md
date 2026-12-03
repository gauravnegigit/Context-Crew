# Phase 8 corrective retrieval

`investigate` evaluates the first retrieval pass, makes targeted follow-up
requests within the pinned MWI dataset, and returns the resulting evidence
and gaps. It allows three corrective rounds by default. Those rounds share
the original tool-request budget. Set `--max-corrections 0` to inspect only
the initial assessment.

ChatGroq is the default reviewer. It examines bounded excerpts by task and
can propose a rewritten internal search. Each returned evidence ID must come
from that task's original candidate list. The executor keeps source, time,
join, and request constraints. An explicit `--crag rules` switch runs the
local checks independently of Groq. [ChatGroq integration](https://docs.langchain.com/oss/python/integrations/chat/groq)

## Coverage states

| State | Basis |
|---|---|
| `CORRECT` | Each planned or explicitly identified part has supporting evidence under the configured coverage rules. |
| `AMBIGUOUS` | Some parts have useful evidence while another part is missing, weak, unsupported, or disputed. |
| `INCORRECT` | The retrieved records provide insufficient support for all assessed parts. |

Coverage checks the expected source and explicit IDs. Dataset-specific checks
also look for the requested fact, such as KYC status at disbursement, the
number of targeted Partner upgrades, or the three-strike suspension rule.
ChatGroq adds a semantic review of the scoped evidence and flags possible
disputes with evidence IDs. The states describe
retrieval coverage and serve as input for later claim-level validation.

The contradiction check compares normalized claims about the same identifier,
field, and scope. It covers payout net amount, explicitly reported KYC status
at disbursement, and capture amounts at the same gateway timestamp. For
example, a payout-time report and a creator directory snapshot describe
different times. A scoped discrepancy retains both values and citations.

## What a retry does

The correction planner can rewrite a text query using relevant IDs and
dataset terminology, switch search mode, narrow the permitted text sources,
or retry a log lookup using the raw-line identifier. It keeps useful evidence
from prior passes and can resume a blocked dependent task when a prerequisite
supplies its ID. It deduplicates requests across rounds. A missing schema
relationship such as transaction-to-payout attribution remains explicit.

Inspect these output fields:

| Field | Contents |
|---|---|
| `initial_state` | Coverage before any follow-up. |
| `coverage` | Final state, supported and unresolved parts, reasons, citations, and contradictions. |
| `correction_rounds` | Each follow-up's target, rationale, mode or filter, execution status, and new evidence IDs. |
| `correction_stop` | Sufficient evidence, a budget or round limit, duplicate searches, a disabled correction loop, or no eligible follow-up. |
| `task_results` | Results from the initial plan. Corrective task results appear under `correction_rounds`. |
| `evidence` | Combined evidence, with records relevant to the final assessment first. |

## Reproduce the verified recovery

From the project directory after [setup](../README.md), run:

```powershell
python -m mwi_rag investigate 'Under the copyright SOP, what suspension follows three active strikes in the rolling 90-day window?' --planner local --crag rules --answer-mode local --search-mode exact
```

The exact search has no identifier to look up. The evaluator classifies that
pass as `INCORRECT`. One targeted BM25 lookup finds the rule and changes the
state to `CORRECT` with `[DOC: Copyright_and_DMCA_Compliance_SOP.pdf#p2]`.

The test suite deliberately withheld the Finance email for PAY-8801. The
correction recovered it and retained the payout row that was already available.
A deliberately conflicting fixture verified that discrepancies retain both
citations. A separate test recovered a missing gateway result and resumed
the dependent transaction and creator lookups.
