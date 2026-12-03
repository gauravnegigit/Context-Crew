# Phases 9–10 LangGraph and cited answers

Run `investigate` from the project directory after [setup](../README.md).
Its JSON output includes the retrieval trace, coverage assessment, executed
workflow stages, and answer object. For a retrieval trace alone, pass
`--evidence-only`.

```powershell
python -m mwi_rag investigate 'Who led PRJ-05, and how many qualified Partner upgrades did the team target?'
python -m mwi_rag investigate 'Which exact transaction IDs funded PAY-8801?' --planner local --crag rules --answer-mode local --search-mode sparse
```

## Phase 9. Workflow

```mermaid
flowchart TD
    Start["Question"] --> Plan["Plan source tasks"]
    Plan --> Route["Route retrieval"]
    Route --> Tools["Run SQL, text, and log tools"]
    Tools --> Merge["Merge evidence and trace bindings"]
    Merge --> Assess["Assess coverage"]
    Assess -->|"Retry budget available"| Correct["Plan targeted correction"]
    Correct -->|"Follow-up available"| Route
    Correct -->|"No eligible follow-up"| Packet["Assemble evidence packet"]
    Assess -->|"Coverage sufficient or budget reached"| Packet
    Packet -->|"Evidence-only request"| End["Return trace"]
    Packet --> Draft["Draft observed claims"]
    Draft --> Check["Verify claim support and citations"]
    Check -->|"First validation failure"| Repair["Rebuild from local observations"]
    Repair --> Check
    Check -->|"Validated or repair used"| Output["Return answer and trace"]
```

The graph retains the investigation plan, resolved entities, evidence pool,
executed search signatures, relationship provenance, remaining budgets,
coverage, and answer validation state. The retrieval stage uses the existing
parallel executor for independent tasks and waits for upstream results before
dispatching dependent tasks. Correction uses the same request budget across
the initial pass and all retries. `workflow.stages` and `workflow.routes`
show the actual path through the graph. [LangGraph Graph API](https://docs.langchain.com/oss/python/langgraph/graph-api)

## Phase 10. Cited drafting and validation

Local drafting uses deterministic observations for recognized MWI questions,
structured query results for computations, and attributed excerpts for
other retrieved text. An answer can report `complete`, `partial`, or
`insufficient` within the assessed scope. Its gaps describe the missing,
unsupported, or disputed information.

Each emitted claim has supporting evidence IDs and validator-rendered citations.
The validator checks that the evidence was retrieved and matches the original
snapshot. It verifies the exact PDF page or document section, SQL table and
primary key, physical log line, email ID, or Slack ID. Attachments retain their
local locator and cite their parent email. For large aggregates, the answer
labels sampled citations and the full contributing references stay in the
structured execution trace. Small payout totals can cite every contributing row.

ChatGroq is the default drafting and semantic verification service. Set
`GROQ_API_KEY`; the default model is `openai/gpt-oss-20b`. Override the global
model with `MWI_GROQ_MODEL`, or set `MWI_ANSWER_MODEL` and `MWI_VERIFY_MODEL`
for individual stages. The service receives the question and bounded observations.
Free-form wording checks references, numbers, and identifiers before semantic
verification. Inferences retain an explicit label and supplement the factual
answer. A failed draft or citation validation gets one local repair pass.
Claims that still fail remain in validation diagnostics and stay out of the
rendered answer.

## Verified examples

- The project question names Siddharth Kapoor as lead and gives the target
  of 25 qualified Partner upgrades with SQL and Slack citations.
- The aggregate question returns INR 1,336,500 with all three payout
  primary-key citations.
- The payout attribution question cites the payout's creator and reports
  the missing transaction-to-payout relationship.
- Hosted draft and verifier behavior were tested with simulated responses.
