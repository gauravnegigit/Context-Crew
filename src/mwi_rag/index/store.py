"""Build a reproducible search generation and cache embeddings across builds."""

import hashlib
import json
import os
import sqlite3
from contextlib import closing, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from qdrant_client import models

from .cloud import cloud_client, cloud_url

from ..retrieval.common import open_catalog, utc_bound
from .embeddings import Embedder, EmbeddingSpec


COLLECTION = "mwi_text"
INDEX_VERSION = 3
TEXT_SOURCES = ("document", "attachment", "email", "slack")
LEXICAL_SCHEMA = """
CREATE TABLE items (
    id INTEGER PRIMARY KEY, evidence_id TEXT NOT NULL UNIQUE, source_type TEXT NOT NULL,
    source_path TEXT NOT NULL, source_id TEXT NOT NULL, locator TEXT NOT NULL,
    content TEXT NOT NULL, citation TEXT NOT NULL, title TEXT, timestamp_utc TEXT,
    event_epoch INTEGER, channel TEXT, sender TEXT, private INTEGER NOT NULL,
    thread_key TEXT, thread_position INTEGER, parent_evidence_id TEXT,
    metadata_json TEXT NOT NULL, entities_json TEXT NOT NULL
);
CREATE INDEX item_filters ON items (source_type, event_epoch);
CREATE INDEX item_threads ON items (thread_key, thread_position);
CREATE VIRTUAL TABLE evidence_fts USING fts5(title, content, tokenize='unicode61');
CREATE TABLE exact_terms (term TEXT NOT NULL, id INTEGER NOT NULL, direct INTEGER NOT NULL,
    PRIMARY KEY (term, id)) WITHOUT ROWID;
"""


def digest_file(path: Path) -> str:
    if not path.is_file():
        raise ValueError(f"File not found: {path}")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_generation(root: Path, catalog: Path) -> tuple[Path, dict]:
    if not (root / "current.json").is_file():
        raise ValueError(f"No search index at {root}. Run mwi-rag index first.")
    manifest = json.loads((root / "current.json").read_text(encoding="utf-8"))
    name = manifest.get("generation", "")
    if not isinstance(name, str) or len(name) != 32 or any(c not in "0123456789abcdef" for c in name):
        raise ValueError("Invalid index generation. Rebuild the index.")
    if manifest.get("version") != INDEX_VERSION or manifest.get("catalog_sha256") != digest_file(catalog):
        raise ValueError("The search index does not match the evidence catalog. Rebuild the index.")
    path = root / name
    if not (path / "lexical.sqlite").is_file() or (
        manifest.get("dense_ready") and (
            manifest.get("vector_backend") != "qdrant_cloud"
            or manifest.get("collection") != f"{COLLECTION}_{name}"
            or not manifest.get("qdrant_url")
        )
    ):
        raise ValueError("Incomplete index generation. Rebuild the index.")
    return path, manifest


def _indexed_records(source: sqlite3.Connection) -> list[dict]:
    rows = source.execute(
        """SELECT evidence_id, source_type, source_path, source_id, locator, content, citation,
                  title, timestamp_utc, thread_key, thread_position, parent_evidence_id,
                  metadata_json, entities_json FROM evidence
           WHERE source_type IN ('document','attachment','email','slack') ORDER BY evidence_id"""
    )
    records = []
    for index, row in enumerate(rows, 1):
        result = dict(row)
        meta = json.loads(result["metadata_json"])
        heading = result["title"] or ""
        filename = result["source_id"] if result["source_type"] in ("document", "attachment") else ""
        search_title = " ".join(part for part in (filename, heading) if part)
        result.update(
            id=index, event_epoch=utc_bound(result["timestamp_utc"] or meta.get("effective_date")),
            channel=(meta.get("channel_name") or "").casefold() or None,
            sender=(meta.get("sender") or "").casefold() or None,
            private=int(meta.get("is_private", False)),
            search_title=search_title,
            passage="\n".join(part for part in (search_title, result["content"]) if part),
        )
        records.append(result)
    return records


def _cache_key(spec: str, text: str) -> str:
    return hashlib.sha256((spec + "\0" + text).encode("utf-8")).hexdigest()


def _batch_vectors(cache, embedder, spec: str, records: list[dict]):
    keyed = [(record, _cache_key(spec, record["passage"])) for record in records]
    vectors = {}
    for _, key in keyed:
        saved = cache.execute("SELECT vector FROM embeddings WHERE cache_key=?", (key,)).fetchone()
        if saved:
            vectors[key] = json.loads(saved[0])
    misses = {key: record["passage"] for record, key in keyed if key not in vectors}
    if misses:
        fresh = embedder.encode(list(misses.values()))
        vectors.update(zip(misses, fresh, strict=True))
        with cache:
            cache.executemany(
                "INSERT OR IGNORE INTO embeddings VALUES (?, ?)",
                ((key, json.dumps(vector, separators=(",", ":"))) for key, vector in zip(misses, fresh)),
            )
    return [vectors[key] for _, key in keyed], len(misses)


def _write_lexical(connection, batch: list[dict]) -> None:
    connection.executemany(
        """INSERT INTO items VALUES (
               :id, :evidence_id, :source_type, :source_path, :source_id, :locator,
               :content, :citation, :title, :timestamp_utc, :event_epoch, :channel,
               :sender, :private, :thread_key, :thread_position, :parent_evidence_id,
               :metadata_json, :entities_json
           )""", batch,
    )
    connection.executemany(
        "INSERT INTO evidence_fts(rowid, title, content) VALUES (?, ?, ?)",
        ((r["id"], r["search_title"], r["content"]) for r in batch),
    )
    keys = []
    for record in batch:
        direct = record["source_id"].casefold()
        terms = {entity.casefold() for entity in json.loads(record["entities_json"])}
        terms.add(direct)
        keys.extend((term, record["id"], int(term == direct)) for term in sorted(terms))
    connection.executemany("INSERT INTO exact_terms VALUES (?, ?, ?)", keys)


def _make_generation(directory: Path, records: list[dict], cache, embedder: Embedder, collection: str, url: str) -> tuple[int, int]:
    dimension = 0
    new_embeddings = 0
    spec_key = json.dumps({"embedding": embedder.spec.manifest(), "index_version": INDEX_VERSION},
                          sort_keys=True)
    with (
        closing(sqlite3.connect(directory / "lexical.sqlite")) as lexical,
        closing(cloud_client(url)) as dense,
    ):
        lexical.executescript(LEXICAL_SCHEMA)
        with lexical:
            for offset in range(0, len(records), 32):
                batch = records[offset:offset + 32]
                vectors, generated = _batch_vectors(cache, embedder, spec_key, batch)
                new_embeddings += generated
                if not dimension:
                    dimension = len(vectors[0])
                    dense.create_collection(
                        collection,
                        vectors_config=models.VectorParams(size=dimension, distance=models.Distance.COSINE),
                    )
                    for field in ("source_type", "channel", "sender", "event_epoch", "private"):
                        dense.create_payload_index(
                            collection, field_name=field, wait=True,
                            field_schema=(models.PayloadSchemaType.INTEGER if field in ("event_epoch", "private")
                                          else models.PayloadSchemaType.KEYWORD),
                        )
                if any(len(vector) != dimension for vector in vectors):
                    raise ValueError("Embedding dimension changed within the same index build.")
                dense.upsert(
                    collection, wait=True,
                    points=[
                        models.PointStruct(
                            id=record["id"], vector=vector,
                            payload={key: record[key] for key in (
                                "source_type", "event_epoch", "channel", "sender", "private"
                            ) if record[key] is not None},
                        )
                        for record, vector in zip(batch, vectors, strict=True)
                    ],
                )
                _write_lexical(lexical, batch)
        if dense.count(collection, exact=True).count != len(records):
            raise ValueError("Dense index count failed verification.")
        if lexical.execute("SELECT count(*) FROM evidence_fts").fetchone()[0] != len(records):
            raise ValueError("Lexical index count failed verification.")
    return dimension, new_embeddings


def build_index(
    catalog: Path, root: Path, spec: EmbeddingSpec, *, rebuild: bool = False,
    lexical_only: bool = False,
) -> dict:
    root = root.resolve()
    before = digest_file(catalog)
    if not rebuild and (root / "current.json").is_file():
        try:
            _, manifest = load_generation(root, catalog)
        except (ValueError, OSError):
            pass
        else:
            if manifest["embedding"] == spec.manifest() and (
                lexical_only or manifest.get("dense_ready")
            ):
                if lexical_only:
                    return {**manifest, "reused_generation": True, "embeddings_generated": 0}
                if manifest.get("qdrant_url") == cloud_url():
                    with closing(cloud_client(manifest["qdrant_url"])) as dense:
                        if dense.collection_exists(manifest["collection"]) and dense.count(manifest["collection"], exact=True).count == manifest["text_records"]:
                            return {**manifest, "reused_generation": True, "embeddings_generated": 0}
    with closing(open_catalog(catalog)) as source:
        records = _indexed_records(source)
    if not records:
        raise ValueError("The evidence catalog has no text records to index.")
    root.mkdir(parents=True, exist_ok=True)
    generation = uuid4().hex
    url = None if lexical_only else cloud_url()
    collection = f"{COLLECTION}_{generation}"
    cache_store = (nullcontext() if lexical_only else
                   closing(sqlite3.connect(root / "embedding_cache.sqlite", timeout=30)))
    with cache_store as cache:
        if cache is not None:
            cache.execute(
                "CREATE TABLE IF NOT EXISTS embeddings (cache_key TEXT PRIMARY KEY, vector TEXT NOT NULL)"
            )
        with TemporaryDirectory(prefix=".build-", dir=root) as temporary:
            directory = Path(temporary) / generation
            directory.mkdir()
            if lexical_only:
                with closing(sqlite3.connect(directory / "lexical.sqlite")) as lexical:
                    lexical.executescript(LEXICAL_SCHEMA)
                    with lexical:
                        _write_lexical(lexical, records)
                dimension, generated = None, 0
            else:
                try:
                    dimension, generated = _make_generation(directory, records, cache, Embedder(spec), collection, url)
                except Exception:
                    # A failed build must not affect the previously published collection.
                    try:
                        with closing(cloud_client(url)) as dense:
                            if dense.collection_exists(collection):
                                dense.delete_collection(collection)
                    except Exception:
                        pass
                    raise
            if digest_file(catalog) != before:
                raise ValueError("Evidence catalog changed while building the index. Run the build again.")
            manifest = {
                "version": INDEX_VERSION, "generation": generation, "catalog_sha256": before,
                "embedding": spec.manifest(), "dimension": dimension, "text_records": len(records),
                "dense_ready": not lexical_only,
                **({"vector_backend": "qdrant_cloud", "collection": collection, "qdrant_url": url} if not lexical_only else {}),
            }
            metadata = Path(temporary) / "current.json"
            metadata.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            os.replace(directory, root / generation)
            os.replace(metadata, root / "current.json")
    return {**manifest, "reused_generation": False, "embeddings_generated": generated}
