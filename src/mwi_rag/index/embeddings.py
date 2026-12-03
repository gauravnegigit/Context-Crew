"""Generate document and query embeddings using the Gemini API."""

import json
import math
import os
import re
import time
from dataclasses import asdict, dataclass
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener


GEMINI_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta"
GEMINI_MODEL = "gemini-embedding-001"
GEMINI_DIMENSION = 768


@dataclass(frozen=True)
class EmbeddingSpec:
    provider: str
    model: str
    endpoint: str = GEMINI_ENDPOINT
    dimension: int = GEMINI_DIMENSION

    @classmethod
    def configured(cls):
        return cls("gemini", GEMINI_MODEL)

    def manifest(self) -> dict:
        return asdict(self)


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _gemini_request(url: str, payload: dict) -> dict:
    key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not key:
        raise ValueError("Set GEMINI_API_KEY to generate Gemini embeddings.")
    request = Request(
        url, data=json.dumps(payload).encode("utf-8"), method="POST",
        headers={"Content-Type": "application/json", "x-goog-api-key": key},
    )
    opener = build_opener(_NoRedirect())
    for attempt in range(4):
        delay = 2 ** attempt
        try:
            with opener.open(request, timeout=40) as response:
                result = json.load(response)
            if not isinstance(result, dict):
                raise ValueError("Gemini returned an unexpected response.")
            return result
        except HTTPError as error:
            if attempt == 3 or error.code not in (408, 429, 500, 502, 503, 504):
                raise ValueError(f"Gemini rejected the embedding request (HTTP {error.code}).") from None
            if (retry := error.headers.get("Retry-After", "")).isdigit():
                delay = min(60, max(delay, int(retry)))
        except (URLError, TimeoutError):
            if attempt == 3:
                raise ValueError("Could not reach the Gemini API.") from None
        time.sleep(delay)


class Embedder:
    def __init__(self, spec: EmbeddingSpec):
        self.spec = spec

    def encode(self, texts: list[str], *, query: bool = False) -> list[list[float]]:
        if not texts:
            return []
        if self.spec.provider != "gemini" or self.spec.endpoint != GEMINI_ENDPOINT:
            raise ValueError("Build the dense index with the Gemini embedding provider.")
        if not re.fullmatch(r"gemini-embedding-001", self.spec.model):
            raise ValueError("This retrieval adapter uses gemini-embedding-001.")
        target = f"models/{self.spec.model}"
        task = "RETRIEVAL_QUERY" if query else "RETRIEVAL_DOCUMENT"
        requests = [{
            "model": target, "content": {"parts": [{"text": text}]},
            "taskType": task, "outputDimensionality": self.spec.dimension,
        } for text in texts]
        try:
            if len(requests) == 1:
                result = _gemini_request(f"{self.spec.endpoint}/{target}:embedContent", requests[0])
                vectors = [result["embedding"]["values"]]
            else:
                result = _gemini_request(
                    f"{self.spec.endpoint}/{target}:batchEmbedContents", {"requests": requests},
                )
                vectors = [row["values"] for row in result["embeddings"]]
        except (KeyError, TypeError):
            raise ValueError("Gemini returned an invalid embedding response.") from None
        if len(vectors) != len(texts) or any(
            not isinstance(vector, list) or len(vector) != self.spec.dimension
            or any(type(item) not in (int, float) or not math.isfinite(item) for item in vector)
            for vector in vectors
        ):
            raise ValueError("Gemini returned invalid or mismatched embedding vectors.")
        normalized = []
        for vector in vectors:
            magnitude = math.sqrt(sum(value * value for value in vector))
            if not magnitude:
                raise ValueError("Gemini returned a zero embedding.")
            normalized.append([value / magnitude for value in vector])
        return normalized
