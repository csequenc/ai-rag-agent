import unittest

from .evaluate import evaluate_retrieval, load_gold_dataset, summary, validate_judge


class MetricsTests(unittest.TestCase):
    def test_dataset(self):
        self.assertEqual(len(load_gold_dataset()), 60)

    def test_right_document_wrong_passage(self):
        record = load_gold_dataset()[0]
        row = {"retrieved_chunks": [{"source": record["expected_source_documents"][0],
                                     "text": "unrelated"}]}
        evaluate_retrieval(row, record)
        self.assertEqual(row["source_recall"], 1)
        self.assertEqual(row["evidence_recall"], 0)

    def test_partial_retrieval_and_rank(self):
        record = next(r for r in load_gold_dataset() if r["category"] == "cross_document")
        item = record["evidence"][0]
        hit = {"text": item["quote"], "source": item["source"]}
        row = {"retrieved_chunks": [dict(hit, text="other"), hit, hit]}
        evaluate_retrieval(row, record)
        self.assertEqual(row["reciprocal_rank"], .5)
        self.assertEqual(row["evidence_recall"], .5)

    def test_abstention_is_separate(self):
        row = {"retrieved_chunks": [], "abstained": True}
        evaluate_retrieval(row, load_gold_dataset()[-1])
        self.assertIsNone(summary([row])["mrr@5"])
        self.assertEqual(summary([row])["exact_abstention"], 1)

    def test_bad_judgment_is_missing(self):
        with self.assertRaises(ValueError):
            validate_judge({"correct": "yes"})
        report = summary([{"judge_error": "ValueError"}])
        self.assertIsNone(report["overall_score"])
        self.assertEqual(report["judge_failures"], 1)
