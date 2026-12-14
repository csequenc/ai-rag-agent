"""Evaluate evidence retrieval separately from answer quality."""

import argparse
import json
import re
from collections import Counter
from math import log
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"


def normalize(text):
    return " ".join(text.casefold().split())


def load_gold_dataset():
    records = json.loads((HERE / "gold_dataset.json").read_text(encoding="utf-8"))
    corpus = {p.name: normalize(p.read_text(encoding="utf-8")) for p in DATA.glob("*.txt")}
    if not records:
        raise ValueError("Empty dataset")
    for key in ("id", "question"):
        values = {normalize(row[key]) for row in records}
        if "" in values or len(values) != len(records):
            raise ValueError(f"Duplicate or empty {key}")
    for row in records:
        evidence = row["evidence"]
        sources = {item["source"] for item in evidence}
        if sources != set(row["expected_source_documents"]) or not row["expected_answer"].strip():
            raise ValueError(row["id"])
        if (row["category"] == "unanswerable") != (not evidence):
            raise ValueError(row["id"])
        for item in evidence:
            quote = normalize(item["quote"])
            if not quote or quote not in corpus[item["source"]]:
                raise ValueError(f"Missing evidence in {row['id']}: {quote}")
    return records


def evaluate_retrieval(result, record):
    chunks = result["retrieved_chunks"][:5]
    expected = set(record["expected_source_documents"])
    retrieved = {chunk["source"] for chunk in chunks}
    result["matched_documents"] = sorted(expected & retrieved)
    result["missed_documents"] = sorted(expected - retrieved)
    result["unexpected_documents"] = sorted(retrieved - expected)
    if not expected:
        return
    ranks = []
    for item in record["evidence"]:
        rank = next((i for i, chunk in enumerate(chunks, 1)
                     if item["source"] == chunk["source"]
                     and normalize(item["quote"]) in normalize(chunk["text"])), None)
        ranks.append(rank)
    hits = [rank for rank in ranks if rank]
    result.update(evidence_ranks=ranks, evidence_recall=len(hits) / len(ranks),
                  reciprocal_rank=1 / min(hits) if hits else 0,
                  source_recall=len(expected & retrieved) / len(expected))


def baseline(size=100):
    from chunker import Chunker
    from utils import load_documents

    chunks = load_documents(DATA, Chunker(size, size // 5))

    def tokens(text):
        return set(re.findall(r"\w+", text.casefold()))

    terms = [tokens(chunk["text"]) for chunk in chunks]
    counts = Counter(word for words in terms for word in words)
    weights = {w: log((1 + len(chunks)) / (1 + n)) for w, n in counts.items()}

    def search(question):
        query = tokens(question)
        scores = [sum(weights[w] for w in sorted(query & words)) for words in terms]
        order = sorted(range(len(chunks)), key=scores.__getitem__, reverse=True)
        return {"question": question, "retrieved_chunks": [chunks[i] for i in order[:5]]}

    return search


def validate_judge(data):
    if not isinstance(data, dict):
        raise ValueError("Expected judge object")
    for key in ("correct", "grounded", "hallucination"):
        if type(data.get(key)) is not bool:
            raise ValueError(key)
    for key in ("overall_score", "completeness_score"):
        if type(data.get(key)) not in (int, float) or not 0 <= data[key] <= 10:
            raise ValueError(key)
    return data


def summary(rows):
    def avg(values):
        return mean(values) if values else None

    answered = [r for r in rows if "source_recall" in r]
    judged = [r["judge"] for r in rows if "judge" in r]
    return {
        "cases": len(rows),
        "retrieval_cases": len(answered),
        "source_recall@5": avg([r["source_recall"] for r in answered]),
        "evidence_recall@5": avg([r["evidence_recall"] for r in answered]),
        "all_evidence@5": avg([r["evidence_recall"] == 1 for r in answered]),
        "mrr@5": avg([r["reciprocal_rank"] for r in answered]),
        "exact_abstention": avg([r["abstained"] for r in rows if "abstained" in r]),
        "judge_failures": sum("judge_error" in r for r in rows),
        "judged": len(judged),
        **{key: avg([j[key] for j in judged]) for key in
           ("correct", "grounded", "hallucination", "overall_score", "completeness_score")},
    }


def oracle_context(record):
    """Select real passages containing gold spans, without using the reference answer."""
    chunks = []
    for item in record["evidence"]:
        text = normalize((DATA / item["source"]).read_text(encoding="utf-8"))
        quote = normalize(item["quote"])
        offset = text.index(quote)
        snippet = text[max(0, offset - 160):offset + len(quote) + 160]
        chunk = {"source": item["source"], "text": snippet}
        if chunk not in chunks:
            chunks.append(chunk)
    return chunks


def evaluate(mode="offline"):
    records = load_gold_dataset()
    if mode == "offline":
        run = baseline()
    else:
        from .judge import judge_generation
        if mode == "live":
            from rag import initialize_rag, run_rag
            initialize_rag()
            run = run_rag
        else:
            import os
            from generator import Generator
            generator = Generator(api_key=os.environ["GROQ_API_KEY"])

    rows = []
    for record in records:
        if mode == "oracle":
            chunks = oracle_context(record)
            row = {"question": record["question"], "retrieved_chunks": chunks,
                   "answer": generator.generate(record["question"], chunks)}
        else:
            row = run(record["question"])
        row.update(id=record["id"], category=record["category"])
        evaluate_retrieval(row, record)
        if mode != "offline":
            if not record["evidence"]:
                row["abstained"] = normalize(row["answer"]) == normalize(record["expected_answer"])
            else:
                try:
                    row["judge"] = validate_judge(judge_generation(row, record))
                except Exception as error:
                    row["judge_error"] = type(error).__name__
        rows.append(row)

    report = {"mode": mode, "summary": summary(rows), "by_category": {
        name: summary([r for r in rows if r["category"] == name])
        for name in sorted({r["category"] for r in rows})
    }, "cases": rows}
    path = HERE / f"{mode}_results.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
    if report["summary"]["judge_failures"]:
        raise SystemExit("Incomplete judge coverage. See the report.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["offline", "live", "oracle"], default="offline")
    evaluate(parser.parse_args().mode)
