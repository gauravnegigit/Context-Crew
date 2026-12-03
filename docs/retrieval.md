# Phases 3–5 indexing and retrieval

Use the [project setup](../README.md) first. The bundled lexical index covers 1,140
text records from documents, attachments, email, and Slack. SQLite and logs
remain structured and have their own query commands.

## Phase 3. Persistent text indexes

From the project directory:

```powershell
python -m mwi_rag index
python -m mwi_rag index --lexical-only
```

The default output is `data/index`. Dense generations reference a generation-specific Qdrant Cloud collection
and contain local SQLite FTS5 for BM25, exact IDs, and metadata. A lexical-only
generation supports BM25 and exact-ID retrieval.
The command records the catalog hash, embedding provider and model, dimension,
and item count. An unchanged build reuses the current generation. A rebuild
publishes a new generation and reuses unchanged vectors from the local
embedding cache. Search checks the catalog hash before serving results.

Set `GEMINI_API_KEY`, `QDRANT_URL` and `QDRANT_API_KEY` and run `mwi-rag index` to generate 768-dimensional
vectors with `gemini-embedding-001`. The adapter uses `RETRIEVAL_DOCUMENT`
for indexed passages and `RETRIEVAL_QUERY` for searches. Gemini receives the
embedding text through the official API. [Gemini embeddings guide](https://ai.google.dev/gemini-api/docs/embeddings)

Qdrant Cloud stores the dense collection remotely. The manifest records the cluster URL and collection name, never the API key. Keep the matching local lexical index and catalog on each computer. Rebuilds publish new collections; remove unused collections manually.

## Phase 4. Hybrid retrieval

```powershell
python -m mwi_rag search 'How long is a broadcaster suspended for three recent copyright strikes?' --source document --top 5
python -m mwi_rag search 'EM-0018' --mode exact --top 1
python -m mwi_rag search 'PRJ-05 qualified partner upgrades' --source slack --channel creator-partnerships
```

The engine queries dense search and BM25 with the same source and date filters,
fuses ranks using reciprocal rank fusion, and prioritizes exact IDs. It keeps
verified direct IDs ahead of references and preserves exact matches through
optional reranking. It returns original citations, per-branch ranks, and
chronological thread context within the active filters. Relevant email hits
can include chunks from their attached files.

- Use `--mode dense`, `sparse`, `exact`, or `hybrid` for comparisons.
- Use repeated `--source`, `--channel`, `--sender`, `--start`, and `--end`
  to restrict the search. `--public-only` suppresses Slack records marked private.
- A date-only end includes that UTC calendar date. A timestamp end is exclusive.
  Document date filters use effective dates where present. Other dated text
  records use their event or message time.
- The defaults are 20 candidates per branch, 8 hits, reciprocal rank fusion
  with (k = 60), and up to 6 context items per hit. Use `--no-context` to
  inspect only the ranked hits.
- Install `pip install -e '.[rerank]'` and use `--reranker Xenova/ms-marco-MiniLM-L-6-v2`
  for the optional local cross-encoder. It downloads a separate reranking model. An existing
  copy can be selected with `MWI_RERANK_MODEL_PATH`.

## Phase 5. Text-to-SQL and structured log retrieval

```powershell
python -m mwi_rag sql 'Who led PRJ-05?'
python -m mwi_rag sql 'What was the combined net INR amount of PAY-9101, PAY-9102, and PAY-9103?'
python -m mwi_rag logs --where txn_id=TXN-00001 --where event_type=PAYMENT_CAPTURED --sum-amounts
python -m mwi_rag logs --where source_file=moderation_audit.log --id STR-022
```

The SQL tool verifies the raw snapshot and matches it to the evidence catalog.
Built-in templates cover selected ID lookups, joins, counts, and payout sums.
Use `--plan PATH` to run a declarative JSON query plan. For broader
natural-language coverage, set `GROQ_API_KEY`. ChatGroq receives the original
question and the schema, and
gets one correction attempt after validation failure.

The compiler accepts schema-checked projection, filtering, declared and
documented foreign-key joins, grouping, sorting, and aggregation. It binds
values as parameters. SQLite opens read-only with authorizer and execution
limits. Each result includes primary-key citations for the matched rows
behind it. A result preview limit applies after aggregation. Monetary
`SUM` and `AVG` calculate using paise and return INR.

For example, save this plan to a file and pass it with `--plan` to count
payouts grouped by status.

```json
{
  "from": "payouts",
  "select": [
    {"column": "payouts.status", "alias": "status"},
    {"column": "*", "aggregate": "count", "alias": "payout_count"}
  ],
  "group_by": ["payouts.status"],
  "order_by": [{"column": "payout_count", "direction": "desc"}]
}
```

The log tool accepts exact identifiers, allowlisted `FIELD=VALUE` filters,
UTC ranges, group counts, and event amounts. It returns physical-line citations,
raw lines, normalized fields, and coverage dates. A preview limit affects
the returned event list. Counts, amounts, and contributing line references
use all matching events. Select an event type or group by it before summing
amounts, because a transaction can generate several monetary gateway events.

## Verification on the pinned MWI snapshot

The packaged lexical index has 1,140 records. Gemini request shapes and
response validation were tested with simulated responses. The live build
requires API access, and Gemini ranking has yet to be measured on MWI.
The verified local SQL aggregate returned INR 1,336,500 with three payout
primary-key citations. The structured log query returned the INR 199 capture
at `[LOG: payment_gateway.csv:3]`. Hosted SQL validation and correction were
tested with simulated responses.
