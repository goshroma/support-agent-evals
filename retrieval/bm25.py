import math
from collections import Counter

from retrieval.text import tokenize


class BM25:
    def __init__(self, documents: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.docs = [Counter(tokenize(d)) for d in documents]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg_length = sum(self.lengths) / len(self.lengths) if self.lengths else 0.0
        document_frequency = Counter(term for d in self.docs for term in d)
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - df + 0.5) / (df + 0.5)) for t, df in document_frequency.items()}

    def score(self, query_terms: list[str], index: int) -> float:
        doc = self.docs[index]
        norm = self.k1 * (1 - self.b + self.b * self.lengths[index] / self.avg_length) if self.avg_length else self.k1
        total = 0.0
        for term in query_terms:
            tf = doc.get(term, 0)
            if tf:
                total += self.idf[term] * tf * (self.k1 + 1) / (tf + norm)
        return total

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        terms = tokenize(query)
        scored = [(i, self.score(terms, i)) for i in range(len(self.docs))]
        hits = [(i, s) for i, s in scored if s > 0]
        hits.sort(key=lambda pair: (-pair[1], pair[0]))
        return hits[:k]
