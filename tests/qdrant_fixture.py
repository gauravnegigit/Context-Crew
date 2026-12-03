"""Offline stand-in for Qdrant Cloud; never used by production code."""
from unittest.mock import patch
from qdrant_client import QdrantClient


def install_cloud_fixture(case, directory):
    def client(*args, **kwargs):
        return QdrantClient(path=str(directory / 'test-qdrant'))
    for target, replacement in (
        ('mwi_rag.index.store.cloud_url', lambda: 'https://fixture.example'),
        ('mwi_rag.index.store.cloud_client', client),
        ('mwi_rag.retrieval.hybrid.cloud_client', client),
    ):
        p = patch(target, replacement)
        p.start()
        case.addClassCleanup(p.stop)
