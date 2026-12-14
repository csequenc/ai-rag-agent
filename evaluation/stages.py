"""Compare top-five retrieval before and after reranking a common pool."""

import argparse
import json

from chunker import Chunker
from utils import load_documents
from .evaluate import DATA, HERE, evaluate_retrieval, load_gold_dataset, summary


def local_search(chunks, rerank=None):
    """Dense latent semantic analysis followed by character TF-IDF scoring."""
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import normalize

    texts = [item["text"] for item in chunks]
    words = TfidfVectorizer(stop_words="english", sublinear_tf=True)
    space = TruncatedSVD(n_components=64, random_state=42)
    vectors = normalize(space.fit_transform(words.fit_transform(texts)))
    chars = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    features = chars.fit_transform(texts) if rerank is not False else None

    def search(question):
        query = normalize(space.transform(words.transform([question])))[0]
        scores = vectors @ query
        candidates = (-scores).argsort(kind="stable")[:20]
        before = [chunks[i] for i in candidates[:5]]
        if rerank is False:
            return before
        second = (features[candidates] @ chars.transform([question]).T).toarray().ravel()
        order = (-second).argsort(kind="stable")
        after = [chunks[candidates[i]] for i in order[:5]]
        return after if rerank else (before, after)

    return search


def neural_search(chunks):
    from retriever import Retriever
    from reranker import Reranker

    retriever = Retriever()
    retriever.build_index(chunks)
    reranker = Reranker()

    def search(question):
        pool = retriever.search(question, 20)
        before = [dict(item) for item in pool[:5]]
        return before, reranker.rerank(question, pool)[:5]

    return search


def benchmark(search, records):
    stages = {"dense": [], "reranked": []}
    for record in records:
        before, after = search(record["question"])
        for name, ranked in (("dense", before), ("reranked", after)):
            row = {"id": record["id"], "category": record["category"],
                   "retrieved_chunks": ranked}
            evaluate_retrieval(row, record)
            stages[name].append(row)
    return {name: {"summary": summary(rows), "cases": rows,
                   "by_category": {key: summary([r for r in rows if r["category"] == key])
                                   for key in sorted({r["category"] for r in rows})}}
            for name, rows in stages.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", choices=["lsa", "neural"], default="lsa")
    args = parser.parse_args()
    records = load_gold_dataset()
    chunks = load_documents(DATA, Chunker(400, 80))
    build = neural_search if args.engine == "neural" else local_search
    report = benchmark(build(chunks), records)
    path = HERE / f"{args.engine}_results.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    for stage, values in report.items():
        print(stage, values["summary"])


if __name__ == "__main__":
    main()
