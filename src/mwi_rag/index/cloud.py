"""Qdrant Cloud connection settings (credentials are never persisted)."""
import os
from urllib.parse import urlsplit

from qdrant_client import QdrantClient


def cloud_url() -> str:
    url = os.getenv("QDRANT_URL", "").strip().rstrip("/")
    parsed = urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("Set QDRANT_URL to your HTTPS Qdrant Cloud cluster URL.")
    return url


def cloud_client(expected_url: str | None = None) -> QdrantClient:
    url = cloud_url()
    if expected_url is not None and url != expected_url:
        raise ValueError("Qdrant cluster differs from the index manifest. Use the original cluster or rebuild.")
    key = os.getenv("QDRANT_API_KEY", "").strip()
    if not key:
        raise ValueError("Set QDRANT_API_KEY to your Qdrant Cloud API key.")
    return QdrantClient(url=url, api_key=key, timeout=60)
