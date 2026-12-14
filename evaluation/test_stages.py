import unittest

from .evaluate import load_gold_dataset, oracle_context
from .stages import benchmark


class StageTests(unittest.TestCase):
    def test_all_oracle_contexts(self):
        records = load_gold_dataset()
        self.assertEqual(sum(bool(r["evidence"]) for r in records), 52)
        for record in records:
            contexts = oracle_context(record)
            self.assertEqual(bool(contexts), bool(record["evidence"]))
            for item in record["evidence"]:
                self.assertTrue(any(c["source"] == item["source"] and
                                    item["quote"].casefold() in c["text"] for c in contexts))

    def test_reranking_can_change_membership(self):
        record = load_gold_dataset()[0]
        report = benchmark(lambda _: ([], oracle_context(record)), [record])
        self.assertEqual(report["dense"]["summary"]["all_evidence@5"], 0)
        self.assertEqual(report["reranked"]["summary"]["all_evidence@5"], 1)

    def test_neural_reranking_preserves_raw_order(self):
        import sys
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        from .stages import neural_search

        pool = [{"source": str(i), "text": "sample"} for i in range(20)]
        retriever = Mock()
        retriever.search.return_value = pool

        def reverse(question, chunks):
            chunks.reverse()
            return chunks

        reranker = Mock()
        reranker.rerank.side_effect = reverse
        modules = {
            "retriever": SimpleNamespace(Retriever=lambda: retriever),
            "reranker": SimpleNamespace(Reranker=lambda: reranker),
        }
        with patch.dict(sys.modules, modules):
            before, after = neural_search(pool)("sample")
        retriever.search.assert_called_once_with("sample", 20)
        self.assertEqual(before[0]["source"], "0")
        self.assertEqual(after[0]["source"], "19")
        self.assertEqual(len(after), 5)
