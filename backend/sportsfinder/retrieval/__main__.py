"""Search an index from the command line.

    python -m sportsfinder.retrieval search --method {tfidf,bm25,vector,hybrid} "salah injury" [-k 10] [--recency]
"""

import argparse
import time
from pathlib import Path

from sportsfinder.config import INDEX_DIR
from sportsfinder.indexing import corpus
from sportsfinder.retrieval.loading import load, published_lookup


METHODS = ["tfidf", "bm25", "vector", "hybrid"]


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m sportsfinder.retrieval")
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("search", help="Run a query")
    s.add_argument("query")
    s.add_argument("--method", choices=METHODS, required=True)
    s.add_argument("-k", type=int, default=10)
    s.add_argument("--index", type=Path, help="Index directory (default: indexes/<method>)")
    s.add_argument("--recency", action="store_true", help="Boost newer articles (30-day half-life)")
    args = parser.parse_args()

    retriever = load(args.method, args.index or INDEX_DIR / args.method)
    if args.recency:
        from sportsfinder.retrieval.recency import RecencyRetriever
        retriever = RecencyRetriever(retriever, published_lookup)
    started = time.perf_counter()
    hits = retriever.search(args.query, args.k)
    elapsed_ms = (time.perf_counter() - started) * 1000

    connection = corpus.connect()
    try:
        articles = corpus.fetch_articles(connection, [h.article_id for h in hits])
    finally:
        connection.close()
    print(f'{retriever.name} "{args.query}": {len(hits)} hits in {elapsed_ms:.0f} ms')
    for hit in hits:
        a = articles.get(hit.article_id)
        date = a.published_at.date() if a and a.published_at else "no date"
        title = a.title if a else "(missing from MySQL)"
        print(f"{hit.rank:>3}. {hit.score:.4f}  [{hit.article_id}] {date}  {title[:90]}")


if __name__ == "__main__":
    main()
