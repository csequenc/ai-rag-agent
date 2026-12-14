import unittest

from .stdlib import cases, corpus, score


class LookupTests(unittest.TestCase):
    def test_corpus_and_targets(self):
        docs = corpus()
        self.assertGreater(len(docs), 64)
        self.assertEqual(len(cases(docs)), 30)

    def test_hit_is_not_an_exact_answer(self):
        result = score("b", [{"source": "a"}, {"source": "b"}])
        self.assertFalse(result["correct"])
        self.assertEqual(result["rr"], .5)

    def test_cutoff(self):
        result = score("5", [{"source": str(i)} for i in range(6)])
        self.assertIsNone(result["rank"])
        self.assertEqual(result["rr"], 0)
