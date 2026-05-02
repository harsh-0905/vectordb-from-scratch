import heapq
import random
import math


class HNSWIndex:
    def __init__(self, dim, M=16, ef_construction=200):
        self.dim = dim
        self.M = M
        self.ef_construction = ef_construction
        self.nodes = {}        # id -> vector
        self.labels = {}       # id -> label
        self.layers = []       # list of dicts: {id -> [neighbor_ids]}
        self.entry_point = None
        self.max_layer = -1
        self._id_counter = 0

    def _cosine_distance(self, a, b):
        dot = sum(x * y for x, y in zip(a, b))
        na  = math.sqrt(sum(x * x for x in a))
        nb  = math.sqrt(sum(x * x for x in b))
        return 1.0 - dot / (na * nb + 1e-9)

    def _random_level(self):
        level = 0
        while random.random() < 0.5 and level < 16:
            level += 1
        return level

    def _search_layer(self, query, entry_id, ef, layer_idx):
        visited = {entry_id}
        d = self._cosine_distance(query, self.nodes[entry_id])
        candidates = [(d, entry_id)]
        results    = [(d, entry_id)]

        while candidates:
            dist, curr = heapq.heappop(candidates)
            worst = max(r[0] for r in results)
            if dist > worst and len(results) >= ef:
                break
            layer_graph = self.layers[layer_idx]
            for neighbor in layer_graph.get(curr, []):
                if neighbor not in visited:
                    visited.add(neighbor)
                    nd = self._cosine_distance(query, self.nodes[neighbor])
                    if nd < worst or len(results) < ef:
                        heapq.heappush(candidates, (nd, neighbor))
                        results.append((nd, neighbor))
                        results.sort()
                        if len(results) > ef:
                            results.pop()
        return results

    def insert(self, vector: list, label: str):
        node_id = self._id_counter
        self._id_counter += 1
        self.nodes[node_id] = vector
        self.labels[node_id] = label
        level = self._random_level()

        while len(self.layers) <= level:
            self.layers.append({})

        if self.entry_point is None:
            self.entry_point = node_id
            self.max_layer = level
            for l in range(level + 1):
                self.layers[l][node_id] = []
            return

        ep = self.entry_point
        for lc in range(self.max_layer, level, -1):
            results = self._search_layer(vector, ep, ef=1, layer_idx=lc)
            ep = min(results, key=lambda x: x[0])[1]

        for lc in range(min(level, self.max_layer), -1, -1):
            results = self._search_layer(vector, ep, self.ef_construction, lc)
            neighbors = [r[1] for r in sorted(results)[:self.M]]
            self.layers[lc][node_id] = neighbors
            for nb in neighbors:
                self.layers[lc].setdefault(nb, []).append(node_id)
            ep = neighbors[0] if neighbors else ep

        if level > self.max_layer:
            self.max_layer = level
            self.entry_point = node_id

    def search(self, query: list, k: int):
        if self.entry_point is None:
            return []
        ep = self.entry_point
        for lc in range(self.max_layer, 0, -1):
            results = self._search_layer(query, ep, ef=1, layer_idx=lc)
            ep = min(results, key=lambda x: x[0])[1]
        results = self._search_layer(query, ep, ef=max(k * 2, 50), layer_idx=0)
        results.sort()
        return [(self.labels[r[1]], round(r[0], 6)) for r in results[:k]]

    def info(self):
        return {
            "total_nodes": len(self.nodes),
            "max_layer": self.max_layer,
            "M": self.M,
            "ef_construction": self.ef_construction,
            "layers": [
                {"layer": i, "nodes": len(layer)}
                for i, layer in enumerate(self.layers)
            ]
        }