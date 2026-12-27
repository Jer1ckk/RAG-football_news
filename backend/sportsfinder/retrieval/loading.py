"""Open the local index files, and look up publication dates. Used by the app, the command line and the evaluation."""

from pathlib import Path

from sportsfinder.config import INDEX_DIR
from sportsfinder.indexing import corpus


def load(method: str, directory: Path):
    if method == "hybrid":
        from sportsfinder.retrieval.hybrid import HybridRetriever
        return HybridRetriever([load("bm25", INDEX_DIR / "bm25"), load("vector", INDEX_DIR / "vector")])
    if method == "tfidf":
        from sportsfinder.retrieval.tfidf import TfidfRetriever
        return TfidfRetriever.load(directory)
    if method == "bm25":
        from sportsfinder.retrieval.bm25 import Bm25Retriever
        return Bm25Retriever.load(directory)
    if method == "vector":
        from sportsfinder.retrieval.vector import SentenceTransformerEmbedder, VectorRetriever
        return VectorRetriever(directory, SentenceTransformerEmbedder())
    raise ValueError(f"Unknown method {method}")


def published_lookup(article_ids: list[int]):
    connection = corpus.connect()
    try:
        return {i: a.published_at for i, a in corpus.fetch_articles(connection, article_ids).items()}
    finally:
        connection.close()
