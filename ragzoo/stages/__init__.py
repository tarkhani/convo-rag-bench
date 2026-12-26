"""Stage registries (type name -> class) for each pipeline stage.

Components take their params as keyword args from the resolved strategy config and may implement
`unavailable_reason(conf, cfg) -> str | None` so the planner can say why a job is skipped.
"""
from __future__ import annotations

from ragzoo.stages.segmenters import SEGMENTERS
from ragzoo.stages.indexes import INDEXES
from ragzoo.stages.retrievers import RETRIEVERS
from ragzoo.stages.generators import GENERATORS
from ragzoo.stages.rerankers import RERANKERS


class _Context:
    """Only used to check availability; the notes are written by ragzoo.context while the index is built."""

    @staticmethod
    def unavailable_reason(conf, cfg):
        from ragzoo.stages.runtime import placeholder, backend
        b = backend(cfg)
        return f"context notes: backend '{b['name']}' base_url is still a placeholder in config.yaml" if placeholder(b) else None


# "chunk" is the only level; session/block/topic are kept so older results still load.
CONTEXTS = {"none": None, **{k: _Context for k in ("chunk", "session", "block", "topic")}}

STAGES = {
    "context": CONTEXTS,
    "segmenter": SEGMENTERS,
    "index": INDEXES,
    "retriever": RETRIEVERS,
    "reranker": RERANKERS,
    "generator": GENERATORS,
}

# Stages a strategy may leave out, and what they default to.
OPTIONAL = {"reranker": {"type": "none"}}

# Which stages decide what is in the index (changing them rebuilds it; anything else reuses the cache).
INGESTION_STAGES = ("segmenter", "context", "index")


def build(stage: str, conf: dict, **ctx):
    reg = STAGES[stage]
    conf = dict(conf)
    t = conf.pop("type")
    if t not in reg:
        raise SystemExit(f"unknown {stage} type '{t}'. Available: {', '.join(reg)}")
    return reg[t](**conf, **ctx)


def unavailable_reason(stages_cfg: dict, cfg: dict) -> str | None:
    for stage, conf in stages_cfg.items():
        if conf.get("type") not in STAGES[stage]:
            return f"unknown {stage} type '{conf.get('type')}'"
        cls = STAGES[stage][conf.get("type")]
        if cls is None:
            continue
        fn = getattr(cls, "unavailable_reason", None)
        if fn:
            r = fn(conf, cfg)
            if r:
                return f"{stage}: {r}"
    return None
