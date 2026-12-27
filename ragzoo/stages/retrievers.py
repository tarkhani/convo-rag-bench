"""Retrievers: query -> ranked candidates."""
from __future__ import annotations


class Single:
    """One index, top-k. Fetches at least `depth` so recall@20 and the reranker have candidates."""

    def __init__(self, k: int = 10, depth: int = 20):
        self.k, self.depth = k, max(k, depth)

    def retrieve(self, index, question, filters=None):
        return index.search(question, k=self.depth, filters=filters)


def rrf_fuse(ranked_lists: dict, k: int, rrf_k: int = 60, weights: dict | None = None):
    scores, units = {}, {}
    for name, ranked in ranked_lists.items():
        w = (weights or {}).get(name, 1.0)
        for r, (u, _) in enumerate(ranked, 1):
            scores[u.unit_id] = scores.get(u.unit_id, 0.0) + w / (rrf_k + r)
            units[u.unit_id] = u
    top = sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:k]
    return [(units[i], s) for i, s in top]


class RRF:
    """Search every sub-index of a hybrid index `per_index` deep, fuse with weighted reciprocal rank fusion."""

    def __init__(self, k: int = 10, depth: int = 20, per_index: int = 100, rrf_k: int = 60, weights: dict | None = None):
        self.k, self.depth = k, max(k, depth)
        self.per_index, self.rrf_k, self.weights = per_index, rrf_k, weights or {}

    @staticmethod
    def unavailable_reason(conf, cfg):
        return None

    def retrieve(self, index, question, filters=None):
        subs = getattr(index, "indexes", None)
        if not subs:
            raise SystemExit("retriever 'rrf' needs index type 'hybrid'")
        lists = {n: ix.search(question, self.per_index, filters) for n, ix in subs.items()}
        return rrf_fuse(lists, self.depth, self.rrf_k, self.weights)


class Oracle:
    """Upper bound: the units that hold the gold evidence turns, in conversation order (needs gold evidence).
    Use it with one turn per chunk, so the answer model sees exactly the evidence."""
    is_upper_bound = True   # does not rank anything, so it gets no retrieval metrics
    needs_gold = True

    def __init__(self, k: int = 50, depth: int = 50):
        self.k, self.depth = k, max(k, depth)

    def retrieve(self, index, question, filters=None, gold=None):
        g = set(gold or [])
        return [(u, 1.0) for u in index.units if g.intersection(u.turn_ids)][: self.depth]


RETRIEVERS = {"single": Single, "rrf": RRF, "oracle": Oracle}
