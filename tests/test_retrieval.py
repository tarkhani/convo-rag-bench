"""Indexes, rank fusion and reranking on a synthetic corpus."""
from ragzoo.metrics import retrieval_metrics
from ragzoo.stages import build
from sample_data import corpus


def test_bm25_finds_planted_fact():
    units = build("segmenter", {"type": "turns"}).split(corpus())
    idx = build("index", {"type": "bm25"}).build(units)
    top = idx.search("when is the zebra launch", k=3)
    assert "D1:11" in top[0][0].turn_ids
    m = retrieval_metrics([u for u, _ in top], ["D1:11"], ["S1"], 3)
    assert m["recall@1"] == 1.0 and m["mrr"] == 1.0 and 0 <= m["ndcg@10"] <= 1


def test_rrf_fuses_and_reranker_reorders():
    from ragzoo.stages.retrievers import rrf_fuse
    from ragzoo.stages.rerankers import _Base
    units = build("segmenter", {"type": "turns"}).split(corpus())
    a = [(u, 1.0) for u in units[:5]]
    b = [(u, 1.0) for u in reversed(units[:5])]
    fused = rrf_fuse({"a": a, "b": b}, 5)
    assert len(fused) == 5 and len({u.unit_id for u, _ in fused}) == 5

    class Rev(_Base):
        def score(self, q, texts):
            return list(range(len(texts)))
    out = Rev(candidates=3).rerank("q", a)
    assert [u.unit_id for u, _ in out[:3]] == [u.unit_id for u, _ in a[:3]][::-1] and out[3:] == a[3:]
