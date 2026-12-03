# Phase 2 source ingestion

Phase 2 converts the pinned MWI snapshot into a single SQLite evidence catalog
at `data/derived/mwi_evidence.sqlite`. Each record pairs its searchable content
with a source locator. Logs also have structured columns for exact filters and
calculations. The catalog records the source commit and fingerprint in
`ingestion_info`.

## Rebuild the catalog

From the project directory with the [environment set up](../README.md), run
`python -m mwi_rag ingest`. Pass `--dataset PATH` to choose a dataset directory
and `--output PATH` to choose a database path. In the original Codex workspace,
you can use `--dataset ../../work/mwi_dataset`.

The command verifies the pinned files, reads the dataset, builds the catalog in
a temporary directory beside the destination, checks SQLite integrity, and
publishes the database atomically. A rerun can replace a compatible catalog.
Close SQLite viewers before rebuilding on Windows so the file can be replaced.
The command prints the build summary as JSON.

The delivered catalog has 52,439 evidence rows. It covers 30 documents
(282 chunks, 63 PDF pages, and 17 DOCX tables), 200 emails, two attachments
(8 chunks), 650 Slack messages, 48,000 log events, and 3,299 source SQLite
rows across 11 tables.

## Catalog contents

| Table | What it contains |
|---|---|
| `evidence` | Stable evidence ID, source type, source path, source ID, locator, searchable content, citation, optional time and title, conversation position, parent, source metadata, and observed ID and email mentions. |
| `document_tables` | DOCX table rows and cells in source order, keyed by filename and one-based body-block position. |
| `slack_users`, `slack_channels` | Original metadata, including channel privacy and membership. |
| `log_events` | One row per original event, keyed by filename and physical line. Includes normalized timestamps, actor and creator identifiers, event types, transaction fields, paise, and original parsed fields. |
| `sql_schema` | Source DDL, table descriptions, primary keys, declared foreign keys, logical joins, and constraints. |
| `ingestion_info` | Source snapshot fingerprint, schema version, and per-source counts. |

## Provenance choices

- **Documents** use physical PDF pages and section locators tied to original
  Markdown or TXT lines or DOCX body-block numbers. The catalog keeps the
  heading text separately. PDFs retain layout spacing for tables, Markdown
  retains the source pipes, and DOCX tables also have structured cell records.
  Long sections use a word-and-punctuation estimate capped at 650 tokens with
  up to 75 tokens of whole-line overlap. Short sections retain their natural
  bounds.
- **Emails and Slack** keep each original message intact. Emails are ordered by
  timestamp within `thread_id`. The first email serves as the thread anchor.
  Slack replies point to the original root message. The eight Slack messages
  with null `thread_ts` each keep their own thread key.
- **Attachments** carry the exact source path and physical line range. The
  rendered citation uses the parent email because the competition README
  gives no attachment-specific format.
- **Logs** preserve the raw text and use one-based physical line citations.
  CSV data starts at line 2. Exact INR-to-paise conversion applies to the
  monetary CSV fields. Some narrative lines have recognizable identifiers
  but leave other normalized fields null. The original line stays available
  as evidence for those cases.
- **SQLite** is read in read-only mode. Row evidence carries the original
  table and primary key. The catalog copies rows as citation-bearing evidence
  and exposes their schema. The source database remains the target for future
  relational calculations.

## Query a real transaction timeline

```sql
SELECT l.line_number, l.event_type, l.timestamp_utc, l.amount_paise, e.citation
FROM log_events AS l
JOIN evidence AS e USING (evidence_id)
WHERE l.txn_id = 'TXN-00001'
ORDER BY l.timestamp_utc;
```

| Line | Event | UTC time | Paise | Citation |
|---:|---|---|---:|---|
| 2 | AUTH_INIT | 2026-10-01T01:08:32Z | 19900 | `[LOG: payment_gateway.csv:2]` |
| 3 | PAYMENT_CAPTURED | 2026-10-01T01:08:50Z | 19900 | `[LOG: payment_gateway.csv:3]` |
| 4 | WEBHOOK_CONFIRMED | 2026-10-01T01:08:59Z | 19900 | `[LOG: payment_gateway.csv:4]` |
| 24 | SETTLEMENT_POSTED | 2026-10-01T01:59:50Z | 19900 | `[LOG: payment_gateway.csv:24]` |

The lines describe one INR 199 transaction at four stages. Aggregate by
transaction ID for transaction totals and by line for event counts.
