import math


class BruteForce:
    def __init__(self):
        self.store = []   # list of (label, vector)

    def insert(self, vector: list, label: str):
        self.store.append((label, vector))

    def _cosine(self, a, b):
        dot = sum(x * y for x, y in zip(a, b))
        na  = math.sqrt(sum(x * x for x in a))
        nb  = math.sqrt(sum(x * x for x in b))
        return 1.0 - dot / (na * nb + 1e-9)

    def _euclidean(self, a, b):
        return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))

    def _manhattan(self, a, b):
        return sum(abs(x - y) for x, y in zip(a, b))

    def search(self, query: list, k: int, metric: str = "cosine"):
        fn = {"cosine": self._cosine,
              "euclidean": self._euclidean,
              "manhattan": self._manhattan}.get(metric, self._cosine)

        scores = [(label, round(fn(query, vec), 6))
                  for label, vec in self.store]
        scores.sort(key=lambda x: x[1])
        return scores[:k]

    def delete(self, label: str):
        self.store = [(l, v) for l, v in self.store if l != label]