import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

from sportsfinder.indexing.chunk import Chunk, chunk_article
from sportsfinder.retrieval.vector import VectorRetriever

VOCAB = ["salah", "injury", "liverpool", "arsenal", "striker", "transfer", "chelsea", "manager"]


class BagOfWordsEmbedder:
    """Deterministic stand-in for a real model: one dimension per known word."""

    name = "fake-bow"

    def _vec(self, text):
        words = text.lower().split()
        v = np.array([words.count(w) for w in VOCAB], dtype=np.float32) + 1e-3
        return v / np.linalg.norm(v)

    def embed_documents(self, texts):
        return np.stack([self._vec(t) for t in texts])

    def embed_query(self, text):
        return self._vec(text)


ARTICLES = [
    (1, "Salah injury", "salah injury liverpool " * 3),
    (2, "Arsenal striker", "arsenal striker transfer " * 3),
    (3, "Long Salah piece", ("chelsea manager " * 200) + ("salah injury " * 20)),
]


def items(articles):
    for article_id, title, content in articles:
        yield article_id, chunk_article(article_id, title, content), {"source": "test"}


class VectorTest(unittest.TestCase):
    def setUp(self):
        # Windows can hold the closed database file for a moment; a leftover temp folder is not a test failure.
        self.temp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.directory = Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)  # cleanups run last to first, so the databases close before this
        self.retriever = self.open()

    def open(self, embedder=None):
        retriever = VectorRetriever(self.directory, embedder or BagOfWordsEmbedder())
        self.addCleanup(retriever.client.close)  # Windows cannot delete files ChromaDB still has open
        return retriever

    def test_search_groups_chunks_by_article(self):
        manifest = self.retriever.add(items(ARTICLES))
        self.assertEqual(manifest["count"], 3)
        self.assertGreater(manifest["chunks"], 3)  # article 3 is split
        hits = self.retriever.search("salah injury", k=10)
        ids = [h.article_id for h in hits]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(ids[0], 1)
        self.assertIn(3, ids[:2])  # found through its best chunk, not its first
        self.assertTrue(all(-1 <= h.score <= 1.0001 for h in hits))

    def test_resume_skips_done_articles(self):
        self.retriever.add(items(ARTICLES[:2]))
        again = self.open(BagOfWordsEmbedder())
        manifest = again.add(items(ARTICLES))
        self.assertEqual(manifest["count"], 3)
        self.assertEqual(manifest["max_article_id"], 3)
        self.assertEqual(again.collection.count(), manifest["chunks"])

    def test_model_mismatch_rejected(self):
        self.retriever.add(items(ARTICLES[:1]))
        other = BagOfWordsEmbedder()
        other.name = "another-model"
        with self.assertRaises(ValueError):
            self.open(other).add(items(ARTICLES))

    def test_empty(self):
        self.assertEqual(self.retriever.search("salah"), [])


# Run in a second process, like `python -m sportsfinder.indexing update` while the app is up.
ADD_ARTICLE = """
import sys
from pathlib import Path
from sportsfinder.indexing.chunk import Chunk
from sportsfinder.retrieval.vector import VectorRetriever
from tests.test_vector import HashEmbedder
VectorRetriever(Path(sys.argv[1]), HashEmbedder()).add([(2, [Chunk(2, 0, "second")], {"source": "GOAL"})])
"""


class HashEmbedder:
    """Every text gets its own direction, so a query finds exactly the same text."""

    name = "hash"

    def embed_documents(self, texts):
        return np.array([self.embed_query(t) for t in texts])

    def embed_query(self, text):
        vector = np.random.default_rng(list(text.encode())).normal(size=8)
        return vector / np.linalg.norm(vector)


class ReloadTest(unittest.TestCase):
    def test_reloaded_engine_sees_articles_added_by_another_process(self):
        from sportsfinder.api import app
        from sportsfinder.retrieval import __main__ as retrieval

        temp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)  # ChromaDB keeps its files open on Windows
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        directory = root / "vector"

        def load(method, path):
            return VectorRetriever(path, HashEmbedder()) if method == "vector" else MagicMock()

        with patch.object(app, "INDEX_DIR", root), patch.object(retrieval, "load", load):
            running = app.load_engine().retrievers["vector"]
            running.add([(1, [Chunk(1, 0, "first")], {"source": "GOAL"})])
            self.assertEqual([h.article_id for h in running.search("first", 1)], [1])
            subprocess.run([sys.executable, "-c", ADD_ARTICLE, str(directory)], check=True, timeout=60,
                           cwd=Path(__file__).resolve().parents[1])
            reloaded = app.load_engine().retrievers["vector"]
        self.assertEqual([h.article_id for h in reloaded.search("second", 1)], [2])
        self.assertEqual(reloaded.best_passages("second", [2]), {2: "second"})
        self.assertEqual([h.article_id for h in running.search("first", 1)], [1])  # still serves requests meanwhile


if __name__ == "__main__":
    unittest.main()
