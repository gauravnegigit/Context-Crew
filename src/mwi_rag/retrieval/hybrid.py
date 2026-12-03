"""Filtered dense and BM25 retrieval with exact IDs, RRF, and thread context."""

import json
import os
import re
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from qdrant_client import models
from ..index.cloud import cloud_client

from ..index.embeddings import Embedder, EmbeddingSpec
from ..index.store import TEXT_SOURCES, load_generation
from ..ingest.models import EMAIL_PATTERN, ID_PATTERN
from .common import open_readonly, utc_window


TOKEN = re.compile(r"[^\W_]+", re.UNICODE)
FILENAME = re.compile(r"[\w.-]+\.(?:pdf|docx|md|txt)\b", re.IGNORECASE)
STOP = frozenset("a an and are as at be by did do for from had has how i in is it of on or "
                 "should the their this to was were what when where which who with would".split())


@dataclass(frozen=True)
class SearchFilters:
    sources: tuple[str, ...] = ()
    start: str | None = None
    end: str | None = None
    channel: str | None = None
    sender: str | None = None
    public_only: bool = False

    def clauses(self) -> tuple[str, list, models.Filter | None]:
        if any(source not in TEXT_SOURCES for source in self.sources):
            raise ValueError("Search sources must be document, attachment, email, or slack.")
        sql, values, must = [], [], []
        if self.sources:
            sql.append("i.source_type IN (" + ",".join("?" for _ in self.sources) + ")")
            values.extend(self.sources)
            must.append(models.FieldCondition(
                key="source_type", match=models.MatchAny(any=list(self.sources)),
            ))
        start, end = utc_window(self.start, self.end)
        if start is not None:
            sql.append("i.event_epoch >= ?")
            values.append(start)
        if end is not None:
            sql.append("i.event_epoch < ?")
            values.append(end)
        if start is not None or end is not None:
            must.append(models.FieldCondition(key="event_epoch", range=models.Range(gte=start, lt=end)))
        for key, value in (("channel", self.channel), ("sender", self.sender),
                           ("private", 0 if self.public_only else None)):
            if value is not None:
                value = value.casefold() if isinstance(value, str) else value
                if key == "channel" and not value.startswith("#"):
                    value = "#" + value
                sql.append(f"i.{key} = ?")
                values.append(value)
                must.append(models.FieldCondition(key=key, match=models.MatchValue(value=value)))
        return (" AND " + " AND ".join(sql) if sql else ""), values, (
            models.Filter(must=must) if must else None
        )


def _exact_terms(query: str) -> list[str]:
    return sorted({
        *(item.casefold() for item in ID_PATTERN.findall(query.upper())),
        *(item.casefold() for item in EMAIL_PATTERN.findall(query)),
        *(item.casefold() for item in FILENAME.findall(query)),
    })[:32]


def _fts_query(query: str) -> str:
    words = list(dict.fromkeys(word for word in TOKEN.findall(query.casefold()) if word not in STOP))
    return " OR ".join(f'"{word}"' for word in words[:32])


def _ranking(lists: dict[str, list[int]], k: int) -> tuple[dict[int, float], dict[int, dict]]:
    combined: dict[int, float] = {}
    ranks: dict[int, dict] = {}
    for branch, ids in lists.items():
        for rank, identifier in enumerate(ids, 1):
            combined[identifier] = combined.get(identifier, 0.0) + 1 / (k + rank)
            ranks.setdefault(identifier, {})[branch] = rank
    return combined, ranks


def _record(row) -> dict:
    result = dict(row)
    for field in ("id", "event_epoch", "channel", "sender", "private"):
        result.pop(field, None)
    for field in ("metadata", "entities"):
        result[field] = json.loads(result.pop(f"{field}_json"))
    return result


def _rerank(query: str, rows: list, name: str) -> list:
    try:
        from fastembed.rerank.cross_encoder import TextCrossEncoder
    except ImportError as error:
        raise ValueError("Install the rerank extra to use cross-encoder reranking.") from error
    path = os.getenv("MWI_RERANK_MODEL_PATH")
    model = TextCrossEncoder(
        name, cache_dir=os.getenv("MWI_MODEL_CACHE", "data/model-cache"),
        **({"specific_model_path": path} if path else {}),
    )
    documents = [f"{row['title'] or ''}\n{row['content']}" for row in rows]
    scores = list(model.rerank(query, documents))
    return [row for _, row in sorted(zip(scores, rows, strict=True), key=lambda pair: -pair[0])]


def search_text(
    query: str,
    catalog: Path,
    root: Path,
    *,
    filters: SearchFilters = SearchFilters(),
    mode: str = "hybrid",
    top: int = 8,
    candidates: int = 20,
    rrf_k: int = 60,
    expand: bool = True,
    context_limit: int = 6,
    reranker: str | None = None,
) -> dict:
    if not query.strip() or len(query) > 12000:
        raise ValueError("Provide a nonempty search query of at most 12,000 characters.")
    if not 1 <= top <= candidates <= 200 or rrf_k < 1 or not 0 <= context_limit <= 30:
        raise ValueError("Use 1 <= top <= candidates <= 200, positive RRF k, and context 0–30.")
    if mode not in ("hybrid", "sparse", "dense", "exact"):
        raise ValueError("Search mode must be hybrid, sparse, dense, or exact.")
    generation, manifest = load_generation(root, catalog)
    if mode in ("dense", "hybrid") and not manifest.get("dense_ready"):
        raise ValueError("Set GEMINI_API_KEY, QDRANT_URL and QDRANT_API_KEY and run mwi-rag index to build Gemini vectors, or use sparse mode.")
    where, args, dense_filter = filters.clauses()
    lists = {}
    direct = set()
    with closing(open_readonly(generation / "lexical.sqlite")) as lexical:
        terms = _exact_terms(query)
        if mode in ("exact", "hybrid") and terms:
            placeholders = ",".join("?" for _ in terms)
            matches = lexical.execute(
                f"""SELECT i.id, max(e.direct), count(*) FROM exact_terms e JOIN items i USING(id)
                    WHERE e.term IN ({placeholders}) {where}
                    GROUP BY i.id ORDER BY max(e.direct) DESC, count(*) DESC, i.id LIMIT ?""",
                [*terms, *args, candidates],
            ).fetchall()
            lists["exact"] = [row[0] for row in matches]
            direct = {row[0] for row in matches if row[1]}
        if mode in ("sparse", "hybrid") and (fts := _fts_query(query)):
            lists["sparse"] = [
                row[0] for row in lexical.execute(
                    f"""SELECT i.id FROM evidence_fts JOIN items i ON i.id=evidence_fts.rowid
                        WHERE evidence_fts MATCH ? {where}
                        ORDER BY bm25(evidence_fts, 2.0, 1.0), i.id LIMIT ?""",
                    [fts, *args, candidates],
                )
            ]
        if mode in ("dense", "hybrid"):
            spec = EmbeddingSpec(**manifest["embedding"])
            vector, = Embedder(spec).encode([query], query=True)
            if len(vector) != manifest["dimension"]:
                raise ValueError("Query embedding dimension differs from the index.")
            with closing(cloud_client(manifest["qdrant_url"])) as dense:
                points = dense.query_points(
                    manifest["collection"], query=vector, query_filter=dense_filter,
                    limit=candidates, with_payload=False,
                ).points
            lists["dense"] = [point.id for point in points]
        scores, ranks = _ranking(lists, rrf_k)
        exact = set(lists.get("exact", ()))
        ordered = sorted(scores, key=lambda key: (key not in direct, key not in exact, -scores[key], key))
        if not ordered:
            return {"query": query, "mode": mode, "index_generation": manifest["generation"], "hits": []}
        placeholders = ",".join("?" for _ in ordered)
        by_id = {row["id"]: row for row in lexical.execute(
            f"SELECT * FROM items WHERE id IN ({placeholders})", ordered,
        )}
        rows = [by_id[identifier] for identifier in ordered]
        if reranker and mode == "hybrid":
            pinned = [row for row in rows if row["id"] in exact]
            other = [row for row in rows if row["id"] not in exact]
            rows = pinned + (_rerank(query, other[:24], reranker) if other else []) + other[24:]

        hits = []
        seen = set()
        for row in rows:
            key = (row["source_path"], row["locator"], row["content"])
            if key in seen:
                continue
            seen.add(key)
            hits.append({
                **_record(row), "rrf_score": scores[row["id"]], "ranks": ranks[row["id"]],
                "exact": row["id"] in exact, "context": [],
            })
            if len(hits) == top:
                break
        if expand and context_limit:
            expanded = {hit["evidence_id"] for hit in hits}
            for hit in hits:
                if hit["thread_key"]:
                    candidates = lexical.execute(
                        f"""SELECT * FROM items i WHERE i.thread_key=? {where}
                            ORDER BY i.thread_position""", [hit["thread_key"], *args],
                    ).fetchall()
                    position = hit["thread_position"]
                    candidates = sorted(candidates, key=lambda row: (
                        abs(row["thread_position"] - position), row["thread_position"]
                    ))
                    if hit["source_type"] == "email":
                        attachments = lexical.execute(
                            f"""SELECT * FROM items i WHERE i.source_type='attachment'
                                AND i.parent_evidence_id=? {where} ORDER BY i.id""",
                            [hit["evidence_id"], *args],
                        ).fetchall()
                        candidates = attachments[:1] + candidates + attachments[1:]
                elif hit["parent_evidence_id"]:
                    candidates = lexical.execute(
                        f"SELECT * FROM items i WHERE i.evidence_id=? {where}",
                        [hit["parent_evidence_id"], *args],
                    ).fetchall()
                else:
                    continue
                selected = [row for row in candidates if row["evidence_id"] not in expanded][:context_limit]
                selected.sort(key=lambda row: (row["thread_position"] is None, row["thread_position"] or 0))
                hit["context"] = [_record(row) for row in selected]
                expanded.update(row["evidence_id"] for row in selected)
    return {"query": query, "mode": mode, "index_generation": manifest["generation"], "hits": hits}
