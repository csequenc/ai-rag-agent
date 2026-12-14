import unittest

from chunker import Chunker


class ChunkTests(unittest.TestCase):
    def test_invalid_windows(self):
        for size, overlap in [(0, 0), (4, -1), (4, 4), (4, 5), (4, 1.5)]:
            with self.subTest(size=size, overlap=overlap), self.assertRaises(ValueError):
                Chunker(size, overlap)

    def test_overlap_and_short_tail(self):
        split = Chunker(4, 1).chunk_text
        self.assertEqual(split("", "a"), [])
        self.assertEqual(split("abcdefgh", "a"), [
            {"text": "abcd", "source": "a"},
            {"text": "defgh", "source": "a"},
        ])
