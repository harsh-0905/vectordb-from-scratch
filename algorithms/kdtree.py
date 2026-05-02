import math


class KDNode:
    def __init__(self, point, label, left=None, right=None):
        self.point = point
        self.label = label
        self.left  = left
        self.right = right


class KDTreeIndex:
    def __init__(self):
        self.root = None
        self._data = []   # store all points for rebuild

    def insert(self, vector: list, label: str):
        self._data.append((vector, label))
        self.root = self._build(self._data, depth=0)

    def _build(self, points, depth):
        if not points:
            return None
        k    = len(points[0][0])
        axis = depth % k
        points.sort(key=lambda x: x[0][axis])
        mid  = len(points) // 2
        return KDNode(
            point=points[mid][0],
            label=points[mid][1],
            left =self._build(points[:mid], depth + 1),
            right=self._build(points[mid + 1:], depth + 1)
        )

    def _euclidean(self, a, b):
        return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))

    def _search(self, node, query, depth, best):
        if node is None:
            return best
        dist = self._euclidean(query, node.point)
        if dist < best[0]:
            best = (dist, node.label)

        k    = len(query)
        axis = depth % k
        diff = query[axis] - node.point[axis]

        close, away = (node.left, node.right) if diff <= 0 \
                      else (node.right, node.left)

        best = self._search(close, query, depth + 1, best)
        if abs(diff) < best[0]:
            best = self._search(away, query, depth + 1, best)
        return best

    def search(self, query: list, k: int):
        # KD-Tree single nearest neighbor; for k results we do k passes
        results = []
        excluded = set()
        data_backup = self._data[:]

        for _ in range(min(k, len(self._data))):
            best = (float('inf'), None)
            for vec, label in self._data:
                if label in excluded:
                    continue
                d = self._euclidean(query, vec)
                if d < best[0]:
                    best = (d, label)
            if best[1] is not None:
                results.append((best[1], round(best[0], 6)))
                excluded.add(best[1])
        return results