"""One-shot API lookup benchmark on real CPython documentation."""

import hashlib
import importlib
import inspect
import json
import platform
import random
from math import ceil
from statistics import mean, median
from time import perf_counter_ns

from .evaluate import HERE
from .stages import local_search

MODULES = ("collections", "functools", "itertools", "math", "shutil", "statistics")


def corpus():
    docs = []
    for name in MODULES:
        module = importlib.import_module(name)
        for key in sorted(getattr(module, "__all__", dir(module))):
            obj = getattr(module, key)
            if key.startswith("_") or not callable(obj):
                continue
            body = inspect.getdoc(obj)
            if body:
                symbol = f"{name}.{key}"
                docs.append({"source": symbol, "text": symbol + "\n" + body})
    return docs


def cases(docs):
    rows = json.loads((HERE / "stdlib_questions.json").read_text(encoding="utf-8"))
    symbols = {d["source"] for d in docs}
    if len(rows) != 30 or len({r["question"] for r in rows}) != len(rows):
        raise ValueError("Expected 30 unique questions")
    if len({r["answer"] for r in rows}) != 30:
        raise ValueError("Expected unique targets")
    missing = {r["answer"] for r in rows} - symbols
    if missing:
        raise ValueError(f"Missing documentation for {sorted(missing)}")
    return rows


def lexical(docs):
    from sklearn.feature_extraction.text import TfidfVectorizer

    encoder = TfidfVectorizer(stop_words="english", sublinear_tf=True)
    matrix = encoder.fit_transform(d["text"] for d in docs)

    def search(question):
        scores = (matrix @ encoder.transform([question]).T).toarray().ravel()
        return [docs[i] for i in (-scores).argsort(kind="stable")[:5]]

    return search


def score(expected, results):
    names = [d["source"] for d in results[:5]]
    rank = names.index(expected) + 1 if expected in names else None
    return {"prediction": names[0], "rank": rank, "correct": rank == 1,
            "rr": 1 / rank if rank else 0.0}


def measure(build, docs, rows, repeats=5):
    start = perf_counter_ns()
    search = build(docs)
    build_ms = (perf_counter_ns() - start) / 1e6
    search("Find a documented function")
    durations = []
    predictions = {}
    rng = random.Random(42)
    for _ in range(repeats):
        for row in rng.sample(rows, len(rows)):
            start = perf_counter_ns()
            result = search(row["question"])
            durations.append((perf_counter_ns() - start) / 1e6)
            predictions[row["answer"]] = score(row["answer"], result)
    ordered = [predictions[r["answer"]] for r in rows]
    return {
        "exact": sum(r["correct"] for r in ordered),
        "hits_at_5": sum(r["rank"] is not None for r in ordered),
        "mrr_at_5": mean(r["rr"] for r in ordered),
        "build_ms": build_ms,
        "p50_ms": median(durations),
        "p95_ms": sorted(durations)[ceil(.95 * len(durations)) - 1],
        "api_calls": 0,
        "predictions": predictions,
    }


def main():
    import sklearn
    docs = corpus()
    rows = cases(docs)
    report = {"python": platform.python_version(), "sklearn": sklearn.__version__,
              "documents": len(docs), "questions": len(rows), "repeats": 5,
              "sha256": hashlib.sha256(json.dumps([docs, rows]).encode()).hexdigest()}
    methods = {"word_tfidf": lexical, "lsa": lambda ds: local_search(ds, rerank=False),
               "lsa_char": lambda ds: local_search(ds, rerank=True)}
    for name, build in methods.items():
        report[name] = measure(build, docs, rows)
        print(name, {k: v for k, v in report[name].items() if k != "predictions"})
    print("Documents:", len(docs))
    (HERE / "stdlib_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
