"""TF-IDF index built from scratch (no sklearn needed).

TF  = how often a word appears in a chunk
IDF = rare words across all chunks get more weight
Cosine similarity compares a question vector with chunk vectors.
"""
import math
from collections import Counter

from .text import tokenize


class TfidfIndex:
    def __init__(self, chunks):
        self.chunks = chunks
        self.idf = {}
        self.vectors = []  # one sparse vector (dict) per chunk
        self._build()

    def _build(self):
        token_lists = [tokenize(c["text"]) for c in self.chunks]
        total = len(token_lists)
        # document frequency: in how many chunks does a word appear?
        doc_freq = Counter()
        for tokens in token_lists:
            for word in set(tokens):
                doc_freq[word] += 1
        # +1 smoothing avoids division by zero / negative weights
        self.idf = {
            word: math.log((total + 1) / (count + 1)) + 1
            for word, count in doc_freq.items()
        }
        for tokens in token_lists:
            self.vectors.append(self._vectorize(tokens))

    def _vectorize(self, tokens):
        counts = Counter(tokens)
        vector = {}
        for word, count in counts.items():
            if word in self.idf:
                vector[word] = (1 + math.log(count)) * self.idf[word]
        # normalise to unit length so cosine = dot product
        norm = math.sqrt(sum(v * v for v in vector.values()))
        if norm:
            vector = {w: v / norm for w, v in vector.items()}
        return vector

    def search(self, query, top_k=3):
        """Return [(chunk, score)] best first."""
        query_vector = self._vectorize(tokenize(query))
        if not query_vector:
            return []
        scored = []
        for chunk, vector in zip(self.chunks, self.vectors):
            score = sum(query_vector.get(w, 0) * v for w, v in vector.items())
            scored.append((chunk, round(score, 4)))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]
