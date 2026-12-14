"""Compare lexical retrieval at fixed top-k and 20% character overlap."""

from .evaluate import baseline, evaluate_retrieval, load_gold_dataset, summary


def compare():
    records = load_gold_dataset()
    print("Window   Source recall   Evidence recall   All evidence   MRR@5")
    for size in (100, 200, 400, 800):
        search = baseline(size)
        rows = []
        for record in records:
            row = search(record["question"])
            evaluate_retrieval(row, record)
            rows.append(row)
        stats = summary(rows)
        print(f"{size:6}   {stats['source_recall@5']:13.1%}   "
              f"{stats['evidence_recall@5']:15.1%}   "
              f"{stats['all_evidence@5']:12.1%}   {stats['mrr@5']:.3f}")


if __name__ == "__main__":
    compare()
