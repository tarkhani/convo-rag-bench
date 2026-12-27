"""Strategy spec resolution: base stages + variant overrides + --set overrides -> resolved config and tag."""
from __future__ import annotations

from dataclasses import dataclass

from ragzoo import registry
from ragzoo.util import deep_merge, set_dotted, sha

SPEC_VERSION = 2   # bump when a stage implementation changes its behaviour (2: prompts and package pins in the tag)

# Presets that were removed in favour of flags: what to type instead.
REMOVED = {
    "static": "Use --embedder wordllama.", "minilm": "Use --embedder minilm.", "tiny": "Use --reranker jina-tiny.",
    "pod": "Models no longer decide where they run: pick models with --embedder/--reranker/--llm and run with --on pod.",
    "pod-llm": "Use -s hybrid-rerank~llm --on pod.",
    "llm-strict": "Use ~llm --prompt strict --answer-tokens 48.",
    "llm-top5": "Use ~llm --top-n 5 --evidence-tokens 1200.",
    "llm-dates": "Use ~llm --dates on.",
    "llm-best": "Use ~llm --dates on --top-n 5 --prompt strict --answer-tokens 48 --evidence-tokens 1200.",
    "chunking": "Chunking is picked with --chunk, e.g. --chunk turns:3 or --chunk fullturn:256 (zoo list chunkers).",
}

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
    from ragzoo import models as M
    return _map_models(_map_types(stages, lambda st: TYPE_ALIASES.get(st, {})), M.embedder_to_new, M.reranker_to_new)


def legacy_view(stages: dict) -> dict:
    """The form tags are hashed on: old type names and engine-specific model configs, so old results keep their tags."""
    from ragzoo import models as M
    out = _map_types(stages, lambda st: {v: k for k, v in TYPE_ALIASES.get(st, {}).items()})
    return _map_models(out, M.embedder_to_legacy, M.reranker_to_legacy)


@dataclass
class Spec:
    strategy: str
    variant: str | None
    overrides: dict
    stages: dict

    @property
    def behaviour(self) -> dict:
        """Code-side things that change results but are not settings: prompt texts and pinned packages."""
        return behaviour(self.stages)

    @property
    def config_hash(self) -> str:
        return sha({'stages': legacy_view(self.stages), 'v': SPEC_VERSION, 'b': self.behaviour})

    @property
    def identity(self) -> str:
        """strategy@hash: what makes two runs the same job, independent of what the variant is called."""
        return f"{self.strategy}@{self.config_hash}"

    @property
    def tag(self) -> str:
        v = f"~{self.variant}" if self.variant else ""
        return f"{self.strategy}{v}@{self.config_hash}"

    @property
    def name(self) -> str:
        v = f"~{self.variant}" if self.variant else ""
        special = ("segmenter.", "index.embedder", "index.model", "reranker", "generator.", "context")
        o = "".join(f" {k}={val}" for k, val in self.overrides.items() if not k.startswith(special))
        picked = {_group(k) for k in self.overrides if k.startswith(special)} | {"generator", "context", "memory"}
        lab = model_labels(self.stages, only=picked)
        return f"{self.strategy}{v}{lab}{o}"


def behaviour(stages: dict) -> dict:
    out = {}
    g = stages.get("generator") or {}
    if g.get("type") == "llm":
        from ragzoo.stages.generators import PROMPTS
        out["answer_prompt"] = sha(PROMPTS.get(g.get("prompt", "default"), ""))
    c = stages.get("context") or {}
    if c.get("type", "none") != "none":
        from ragzoo.context import CHUNK
        out["context_prompt"] = sha(CHUNK)
    ix = (stages.get("index") or {}).get("type")
    if ix in ("mem0", "graphiti"):
        from ragzoo.stages import memory as MM
        out["memory"] = ({"package": MM.MEM0_PACKAGE, "instruction": sha(MM.MEM0_INSTRUCTION),
                          "reshaper": MM.RESHAPER_VERSION} if ix == "mem0" else
                         {"package": MM.GRAPHITI_PACKAGE,
                          "max_tokens_every_call": stages["index"].get("max_tokens", MM.GRAPHITI_MAX_TOKENS),
                          "one_episode_index": stages["index"].get("one_episode_index", True)})
        from ragzoo.models import llm_thinks
        if llm_thinks(stages["index"].get("model")):   # only added for these models: older tags stay as they are
            out["memory"]["thinking"] = "off"
    return out


def resolve(ref: str, overrides: dict | None = None, lenient: bool = False) -> Spec:
    sid, _, variant = ref.partition("~")
    entry = registry.get("strategies", sid)
    stages = entry["stages"]
    if variant:
        variant = entry.get("variant_aliases", {}).get(variant, variant)
    if variant:
        variants = entry.get("variants", {})
        if variant not in variants:
            hint = REMOVED.get(variant) or REMOVED["chunking"]
            hint = f"\n'~{variant}' was removed. {hint}"
            raise SystemExit(f"strategy {sid} has no variant '{variant}'. Variants: {', '.join(variants) or 'none'}{hint}")
        stages = deep_merge(stages, variants[variant])
    stages = deep_merge(stages, {})
    from ragzoo.stages import OPTIONAL
    # a --set stage.type=X that changes the type starts that stage fresh (old params belong to the old type)
    items = sorted((overrides or {}).items(), key=lambda kv: not kv[0].endswith(".type"))
    for k, v in items:
        st = k.split(".")[0]
        if k == "index.embedder":
            if "embedder" not in stages.get("index", {}):
                if lenient:
                    overrides = {x: y for x, y in overrides.items() if x != k}
                    continue
                raise SystemExit(f"--embedder: strategy {sid} has no embedding model (index: {stages['index'].get('type')}). "
                                 f"Use dense, hybrid or hybrid-rerank.")
            stages["index"]["embedder"] = dict(v)
            continue
        if k == "index.model":   # the LLM a memory index (mem0, graphiti) builds with: --memory-llm
            if stages.get("index", {}).get("type") not in ("mem0", "graphiti"):
                if lenient:
                    overrides = {x: y for x, y in overrides.items() if x != k}
                    continue
                raise SystemExit(f"--memory-llm: strategy {sid} has no memory index (use -s mem0 or -s zep)")
            stages["index"]["model"] = v
            continue
        if k == "reranker" and isinstance(v, dict):
            old = stages.get("reranker") or {}
            stages["reranker"] = {**v, "candidates": old.get("candidates", v.get("candidates", 50))} if v.get("type") != "none" else dict(v)
            continue
        if k == "context":
            if v.get("type") == "none":
                stages.pop("context", None)
            else:
                stages["context"] = dict(v)
            continue
        if k.startswith("generator.") and k != "generator.type" and stages["generator"].get("type") == "none":
            stages["generator"] = {"type": "llm", "max_evidence_tokens": 2000}
        if k == f"{st}.type" and isinstance(stages.get(st), dict) and stages[st].get("type") != v:
            keep = {x: stages[st][x] for x in ("header", "normalize_dates") if x in stages[st]} if st == "segmenter" else {}
            stages[st] = {"type": v, **keep}
            continue
        if st not in stages and st in OPTIONAL:
            stages[st] = dict(OPTIONAL[st])
        if st not in stages:
            raise SystemExit(f"--set {k}: unknown stage '{k.split('.')[0]}'. Stages: {', '.join(stages)}")
        set_dotted(stages, k, v)
    return Spec(sid, variant or None, dict(overrides or {}), canonical(stages))


def _hash_to_variant(sid: str) -> dict:
    try:
        entry = registry.get("strategies", sid)
    except SystemExit:
        return {}
    out = {resolve(sid).config_hash: sid}
    for v in entry.get("variants", {}):
        out.setdefault(resolve(f"{sid}~{v}").config_hash, f"{sid}~{v}")
    return out


def display_name(name: str, tag: str | None = None, stages: dict | None = None) -> str:
    """Current name for a stored run: by its settings when they match a registry variant (so a run whose settings
    later became a named variant shows that name), else the stored name with old variant names updated."""
    sid = name.split("~")[0].split(" ")[0]
    if tag and "@" in tag and " " not in name:
        hit = _hash_to_variant(sid).get(tag.split("@")[1])
        if hit:
            return hit
    sid, sep, rest = name.partition("~")
    if not sep:
        return name
    var, sp, tail = rest.partition(" ")
    try:
        entry = registry.get("strategies", sid)
    except SystemExit:
        return name
    aliases = entry.get("variant_aliases", {})
    new = aliases.get(var, var)
    if new and new not in entry.get("variants", {}) and stages:
        # a removed preset: name it by what differs from the strategy's base, the way the flags would
        base, cur = resolve(sid).stages, canonical(stages)
        diff = {st for st in ("index", "reranker", "context") if cur.get(st) != base.get(st)}
        nd = lambda c: {k: v for k, v in (c or {}).items() if k != "normalize_dates"}
        if nd(cur.get("segmenter")) != nd(base.get("segmenter")):
            diff.add("segmenter")
        if (cur.get("segmenter") or {}).get("normalize_dates") != (base.get("segmenter") or {}).get("normalize_dates"):
            diff.add("dates")
        if cur.get("generator") != base.get("generator"):
            diff |= {"generator", "answer"}
        return f"{sid}{model_labels(cur, only=diff)}{sp}{tail}"
    return f"{sid}{'~' + new if new else ''}{sp}{tail}"


def model_labels(stages: dict, only=None) -> str:
    """' chunk=turns:3 embedder=bge-m3 reranker=minilm llm=qwen2.5-7b' for the stages in `only`."""
    from ragzoo.stages.segmenters import chunk_label
    from ragzoo.models import llm_short
    out = []
    seg = stages.get("segmenter") or {}
    if "segmenter" in only:
        out.append(f"chunk={chunk_label(seg)}")
    if ("dates" in only or "segmenter" in only) and seg.get("normalize_dates"):
        out.append("dates=on")
    emb = (stages.get("index") or {}).get("embedder")
    if "index" in only and emb:
        out.append(f"embedder={emb.get('model') or emb.get('type')}")
    ix = stages.get("index") or {}
    if "memory" in only and ix.get("type") in ("mem0", "graphiti") and ix.get("model"):
        out.append(f"memory_llm={llm_short(ix['model'])}")
    rr = stages.get("reranker")
    if "reranker" in only and rr:
        out.append(f"reranker={rr.get('model') or rr.get('type')}")
    c = stages.get("context")
    if "context" in only and c and c.get("type") != "none" and c.get("model"):
        from ragzoo.context import label
        out.append(f"context={label(c)}" if c["type"] == "chunk" else f"context={c['type']}/{label(c)}")
    g = stages.get("generator") or {}
    if "generator" in only and g.get("model"):
        out.append(f"llm={llm_short(g['model'])}")
    if "answer" in only and g.get("type") == "llm":
        for k, name in ANSWER_LABELS.items():
            if k in g:
                out.append(f"{name}={g[k]}")
    return "".join(" " + x for x in out)


ANSWER_LABELS = {"top_n": "top_n", "prompt": "prompt", "max_evidence_tokens": "evidence_tokens", "max_tokens": "answer_tokens"}


def _group(key: str) -> str:
    """Which label group an override key belongs to (for run names)."""
    if key == "segmenter.normalize_dates":
        return "dates"
    if key == "generator.model":
        return "generator"
    if key == "index.model":
        return "memory"
    if key.startswith("generator."):
        return "answer"
    return key.split(".")[0]
