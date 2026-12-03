"""Verify production cloud connection configuration without network access."""
import unittest
from unittest.mock import patch

from mwi_rag.index.cloud import cloud_client


class QdrantConfigTests(unittest.TestCase):
    def test_requires_cloud_url_and_key(self):
        with patch.dict('os.environ', {}, clear=True):
            with self.assertRaisesRegex(ValueError, 'QDRANT_URL'):
                cloud_client()
        with patch.dict('os.environ', {'QDRANT_URL': 'https://cluster.example'}, clear=True):
            with self.assertRaisesRegex(ValueError, 'QDRANT_API_KEY'):
                cloud_client()

    def test_passes_remote_credentials_and_rejects_wrong_cluster(self):
        with patch.dict('os.environ', {'QDRANT_URL': 'https://cluster.example/', 'QDRANT_API_KEY': 'fixture'}, clear=True):
            with patch('mwi_rag.index.cloud.QdrantClient') as constructor:
                cloud_client('https://cluster.example')
                constructor.assert_called_once_with(url='https://cluster.example', api_key='fixture', timeout=60)
            with self.assertRaisesRegex(ValueError, 'differs'):
                cloud_client('https://other.example')
