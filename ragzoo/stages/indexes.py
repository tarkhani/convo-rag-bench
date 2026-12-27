"""Indexes: BM25 (pure Python), dense, and hybrid (both)."""
from __future__ import annotations

import math
from collections import Counter, defaultdict

from ragzoo.compat import embedder_to_legacy
from ragzoo.util import tokenize

STOPWORDS = set("""a an and are as at be been but by did do does for from had has have he her his how i if in into is it
its me my no not of on or our she so than that the their them then there these they this to was we were what when where
which who whom why will with you your yes yeah oh ok okay um uh""".split())


class BM25:
    def __init__(self, k1: float = 1.5, b: float = 0.75, stopwords: bool = True):
        self.k1, self.b, self.stop = k1, b, stopwords
        self.units = []

    def _tok(self, text):
        toks = tokenize(text)
        return [t for t in toks if t not in STOPWORDS] if self.stop else toks

    def build(self, units):
        self.units = units
        self.postings = defaultdict(list)   # term -> [(doc, tf)]
        self.dl = []
        for d, u in enumerate(units):
            tf = Counter(self._tok(u.index_text))
            self.dl.append(sum(tf.values()))
            for t, c in tf.items():
                self.postings[t].append((d, c))
        n = len(units)
        self.avgdl = (sum(self.dl) / n) if n else 0.0
        self.idf = {t: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self.postings.items()}
        self.postings = dict(self.postings)
        return self

    def search(self, query: str, k: int = 10, filters=None):
        scores = defaultdict(float)
        for t in set(self._tok(query)):
            idf = self.idf.get(t)
            if idf is None:
                continue
            for d, tf in self.postings[t]:
                norm = tf + self.k1 * (1 - self.b + self.b * self.dl[d] / (self.avgdl or 1))
                scores[d] += idf * tf * (self.k1 + 1) / norm
        if filters:
            scores = {d: s for d, s in scores.items() if all(f(self.units[d]) for f in filters)}
        top = sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:k]
        return [(self.units[d], s) for d, s in top]


class Dense:
    """Dense vectors, brute-force cosine (a conversation is a few thousand units at most, so no ANN needed).
    Document embeddings are cached on disk by (embedder config, texts), so dense and hybrid share them."""

    def __init__(self, embedder: dict | None = None):
        self.embedder_conf = embedder or {"type": "fastembed"}
        self._emb = None
        self.units = []

    @staticmethod
    def unavailable_reason(conf, cfg):
        from ragzoo.stages.embedders import embedder_unavailable
        return embedder_unavailable(conf.get("embedder") or {"type": "fastembed"}, cfg)

    def embedder(self):
        if self._emb is None:
            from ragzoo.stages.embedders import build_embedder
            self._emb = build_embedder(self.embedder_conf)
        return self._emb

    def __getstate__(self):
        d = dict(self.__dict__)
        d["_emb"] = None
        return d

    def build(self, units):
        import numpy as np
        from ragzoo.stages.runtime import RUNTIME
        from ragzoo.util import sha
        self.units = units
        texts = [u.index_text for u in units]
        path = None
        if RUNTIME["cfg"]:
            path = RUNTIME["cfg"]["paths"]["cache"] / "emb" / f"{sha([embedder_to_legacy(self.embedder_conf), texts], 16)}.npy"
        if path is not None and path.exists():
            self.mat = np.load(path)
        else:
            self.mat = self.embedder().embed(texts, kind="doc") if texts else np.zeros((0, 1), "float32")
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                np.save(path, self.mat)
        return self

    def search(self, query: str, k: int = 10, filters=None):
        import numpy as np
        if not self.units:
            return []
        q = self.embedder().embed([query], kind="query")[0]
        sims = self.mat @ q
        order = np.argsort(-sims, kind="stable")
        out = []
        for d in order:
            u = self.units[int(d)]
            if filters and not all(f(u) for f in filters):
                continue
            out.append((u, float(sims[d])))
            if len(out) >= k:
                break
        return out


class Hybrid:
    """BM25 + dense over the same units. Fusion happens in the retriever (type: rrf), so changing fusion
    weights or rrf_k reuses this cached index."""

    def __init__(self, embedder: dict | None = None, k1: float = 1.5, b: float = 0.75, stopwords: bool = True):
        self.indexes = {"bm25": BM25(k1, b, stopwords), "dense": Dense(embedder)}

    @staticmethod
    def unavailable_reason(conf, cfg):
        return Dense.unavailable_reason(conf, cfg)

    @property
    def units(self):
        return self.indexes["bm25"].units

    def build(self, units):
        for ix in self.indexes.values():
            ix.build(units)
        return self

    def search(self, query, k=10, filters=None):   # plain search = RRF with defaults
        from ragzoo.stages.retrievers import rrf_fuse
        return rrf_fuse({n: ix.search(query, 100, filters) for n, ix in self.indexes.items()}, k)


class AllUnits:
    """No search: every unit of the conversation, in conversation order. Used by the oracle baseline."""

    def __init__(self, **_):
        self.units = []

    def build(self, units):
        self.units = units
        return self

    def search(self, query: str, k: int = 10, filters=None):
        us = [u for u in self.units if not filters or all(f(u) for f in filters)]
        return [(u, 0.0) for u in us[:k]]


INDEXES = {"bm25": BM25, "dense": Dense, "hybrid": Hybrid, "all": AllUnits}


def _memory_index(name):
    """mem0 / graphiti live in ragzoo.stages.memory and import their packages only when used."""
    def make(**kw):
        from ragzoo.stages import memory
        return memory.INDEXES[name](**kw)

    def unavailable_reason(conf, cfg):
        from ragzoo.stages import memory
        return memory.INDEXES[name].unavailable_reason(conf, cfg)
    make.unavailable_reason = unavailable_reason
    return make


INDEXES.update({n: _memory_index(n) for n in ("mem0", "graphiti")})
