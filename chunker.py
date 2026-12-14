class Chunker:
    """Split by character count, folding a short final tail into its neighbour."""

    def __init__(self, chunk_size=400, overlap=80):
        if type(chunk_size) is not int or chunk_size < 1:
            raise ValueError("chunk_size must be a positive integer")
        if type(overlap) is not int or not 0 <= overlap < chunk_size:
            raise ValueError("overlap must be an integer in [0, chunk_size)")
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk_text(self, text, source):
        chunks = []
        for start in range(0, len(text), self.chunk_size - self.overlap):
            end = start + self.chunk_size
            if len(text) - end < self.chunk_size / 2:
                chunks.append({"text": text[start:], "source": source})
                break
            chunks.append({"text": text[start:end], "source": source})
        return chunks
