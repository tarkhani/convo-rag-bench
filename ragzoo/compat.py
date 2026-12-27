"""Conversions between the current config names and the older ones that tags, caches and stored results are hashed on.

`canonical` upgrades a stored config to the current names. `legacy_view` gives the older form that hashes are computed
from, so renaming a component or a model never invalidates existing results.
"""
from __future__ import annotations

from ragzoo.models import _HF_TO_SHORT, hf_id

# Renamed component types: old -> new. Old names keep working; tags are computed on the old names so results
# and caches from before the rename stay valid (no re-runs).
TYPE_ALIASES = {"segmenter": {"fixed_tokens": "turn_pack", "turns": "single_turn"}}


def _map_types(stages: dict, mapping_for) -> dict:
    out = {}
    for st, conf in stages.items():
        conf = dict(conf)
        m = mapping_for(st)
        if conf.get("type") in m:
            conf["type"] = m[conf["type"]]
        out[st] = conf
    return out


def _map_models(stages: dict, emb, rr) -> dict:
    out = dict(stages)
    if isinstance(out.get("index"), dict) and isinstance(out["index"].get("embedder"), dict):
        out["index"] = {**out["index"], "embedder": emb(out["index"]["embedder"])}
    if isinstance(out.get("reranker"), dict):
        out["reranker"] = rr(out["reranker"])
    return out


def canonical(stages: dict) -> dict:
    return _map_models(_map_types(stages, lambda st: TYPE_ALIASES.get(st, {})), embedder_to_canonical, reranker_to_canonical)


def legacy_view(stages: dict) -> dict:
    """The form tags are hashed on: old type names and engine-specific model configs, so old results keep their tags."""
    out = _map_types(stages, lambda st: {v: k for k, v in TYPE_ALIASES.get(st, {}).items()})
    return _map_models(out, embedder_to_legacy, reranker_to_legacy)


# A strategy's config names the model only ({model: bge-small}). Tags are hashed on the older engine-specific form
# ({type: fastembed, model: BAAI/...}), so results from before the switch keep their tags.
def embedder_to_canonical(c: dict) -> dict:
    c = dict(c)
    t = c.pop("type", None)
    if t == "wordllama":
        return {"model": "wordllama", **c}
    if t == "fastembed":
        m = c.pop("model", "BAAI/bge-small-en-v1.5")
        return {"model": _HF_TO_SHORT["embedder"].get(m, m), **c}
    return {"type": t, **c} if t else c


def embedder_to_legacy(c: dict) -> dict:
    c = dict(c)
    if "type" in c or "model" not in c:
        return c
    m = c.pop("model")
    if m == "wordllama":
        return {"type": "wordllama", **c}
    return {"type": "fastembed", "model": hf_id("embedder", m), **c}


def reranker_to_canonical(c: dict) -> dict:
    c = dict(c)
    if c.get("type") == "fastembed":
        c["type"] = "cross_encoder"
        m = c.get("model", "Xenova/ms-marco-MiniLM-L-6-v2")
        c["model"] = _HF_TO_SHORT["reranker"].get(m, m)
    return c


def reranker_to_legacy(c: dict) -> dict:
    c = dict(c)
    if c.get("type") == "cross_encoder":
        c["type"] = "fastembed"
        c["model"] = hf_id("reranker", c.get("model", "minilm"))
    return c
