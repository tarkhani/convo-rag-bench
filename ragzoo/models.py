"""Model catalog. Which model runs is picked with --embedder / --reranker / --llm / --context-llm / --judge-model;
where it runs depends only on --on (local | kaggle | pod | api):

  local, kaggle  in-process: fastembed (ONNX, GPU if available else CPU) when it supports the model, else
                 sentence-transformers (needs torch). LLMs through Ollama (local: this machine, kaggle: the notebook GPU).
  pod, api       the endpoint in config.yaml backends (vLLM / TEI / any OpenAI-compatible API), same model names.

Any Hugging Face id (embedder / reranker) or Ollama tag (llm) not listed here works too.
"""
from __future__ import annotations

EMBEDDERS = {   # short name: hf id, approx RAM, note
    "wordllama":  {"hf": None, "engine": "wordllama", "params": {"dim": 256}, "ram_mb": 50, "note": "static word vectors, instant, weakest"},
    "minilm":     {"hf": "sentence-transformers/all-MiniLM-L6-v2", "ram_mb": 250, "note": "small, fast"},
    "bge-small":  {"hf": "BAAI/bge-small-en-v1.5", "ram_mb": 300, "note": "default, good for its size"},
    "bge-base":   {"hf": "BAAI/bge-base-en-v1.5", "ram_mb": 600, "note": "stronger, 2-3x slower on CPU"},
    "bge-large":  {"hf": "BAAI/bge-large-en-v1.5", "ram_mb": 1500, "note": "big; GPU recommended"},
    "nomic":      {"hf": "nomic-ai/nomic-embed-text-v1.5", "ram_mb": 700, "note": "long context (8k)"},
    "qwen3-0.6b": {"hf": "Qwen/Qwen3-Embedding-0.6B", "ram_mb": 1800, "note": "strong, GPU recommended"},
    "bge-m3":     {"hf": "BAAI/bge-m3", "ram_mb": 2500, "note": "strong multilingual; needs sentence-transformers or a pod"},
}
RERANKERS = {
    "jina-tiny":  {"hf": "jinaai/jina-reranker-v1-tiny-en", "ram_mb": 150, "note": "smallest"},
    "minilm":     {"hf": "Xenova/ms-marco-MiniLM-L-6-v2", "ram_mb": 200, "note": "default, fast"},
    "minilm-12":  {"hf": "Xenova/ms-marco-MiniLM-L-12-v2", "ram_mb": 250, "note": "a bit better, 2x slower"},
    "jina-turbo": {"hf": "jinaai/jina-reranker-v1-turbo-en", "ram_mb": 200, "note": "fast"},
    "bge-base":   {"hf": "BAAI/bge-reranker-base", "ram_mb": 1100, "note": "stronger"},
    "bge-m3":     {"hf": "BAAI/bge-reranker-v2-m3", "ram_mb": 2300, "note": "strongest here; GPU recommended"},
}
LLMS = {   # ollama tag for local/kaggle, hf id for pod (vLLM)
    "qwen2.5-0.5b": {"ollama": "qwen2.5:0.5b-instruct", "hf": "Qwen/Qwen2.5-0.5B-Instruct", "ram_mb": 600},
    "qwen2.5-1.5b": {"ollama": "qwen2.5:1.5b-instruct", "hf": "Qwen/Qwen2.5-1.5B-Instruct", "ram_mb": 1500},
    "qwen2.5-3b":   {"ollama": "qwen2.5:3b-instruct", "hf": "Qwen/Qwen2.5-3B-Instruct", "ram_mb": 2500},
    "qwen2.5-7b":   {"ollama": "qwen2.5:7b-instruct", "hf": "Qwen/Qwen2.5-7B-Instruct", "ram_mb": 5500},
    "qwen2.5-14b":  {"ollama": "qwen2.5:14b-instruct", "hf": "Qwen/Qwen2.5-14B-Instruct", "ram_mb": 10000},
    "llama3.2-3b":  {"ollama": "llama3.2:3b", "hf": "meta-llama/Llama-3.2-3B-Instruct", "ram_mb": 2500},
    "llama3.1-8b":  {"ollama": "llama3.1:8b", "hf": "meta-llama/Llama-3.1-8B-Instruct", "ram_mb": 6000},
    # bigger models, mainly to build Mem0 / Zep memories (--memory-llm). Kaggle spreads them over both T4s.
    # They "think" before answering unless told not to; `thinks` makes the memory builders turn that off (see memory.py).
    "gemma4-26b":   {"ollama": "gemma4:26b", "hf": "google/gemma-4-26B-A4B-it", "ram_mb": 18000, "thinks": True},
    "qwen3.6-27b":  {"ollama": "qwen3.6:27b", "hf": "Qwen/Qwen3.6-27B", "ram_mb": 20000, "thinks": True},
    "qwen3.6-35b":  {"ollama": "qwen3.6:35b", "hf": "Qwen/Qwen3.6-35B-A3B", "ram_mb": 25000, "thinks": True},
}
ONE_GPU_MB = 14000   # LLMs above this do not fit on one 16 GB Kaggle T4 with a 16k context
HEAVY_MB = 1500   # warn when running a model this big on the local CPU

_HF_TO_SHORT = {
    "embedder": {v["hf"]: k for k, v in EMBEDDERS.items() if v["hf"]},
    "reranker": {v["hf"]: k for k, v in RERANKERS.items()},
}
_LLM_TO_SHORT = {t: k for k, v in LLMS.items() for t in (v["ollama"], v["hf"])}


def hf_id(kind: str, name: str) -> str:
    cat = EMBEDDERS if kind == "embedder" else RERANKERS
    return (cat.get(name) or {}).get("hf") or name


def ram_mb(kind: str, name: str) -> int | None:
    cat = {"embedder": EMBEDDERS, "reranker": RERANKERS, "llm": LLMS}[kind]
    return (cat.get(name) or {}).get("ram_mb")


def llm_name_for(name: str, backend_name: str) -> str:
    """Short name -> what the server expects: Ollama tag locally / on Kaggle, HF id on a pod or API."""
    e = LLMS.get(name)
    if not e:
        return name
    return e["ollama"] if backend_name == "local" else e["hf"]


def llm_short(name: str) -> str:
    return _LLM_TO_SHORT.get(name, name)


def llm_thinks(name: str | None) -> bool:
    return bool((LLMS.get(llm_short(name or "")) or {}).get("thinks"))


def embedder_conf(name: str) -> dict:
    e = EMBEDDERS.get(name, {})
    return {"model": name, **e.get("params", {})}


def reranker_conf(name: str, candidates: int = 50) -> dict:
    if name in ("none", "off"):
        return {"type": "none"}
    return {"type": "cross_encoder", "model": name, "candidates": candidates}


# A strategy's config names the model only ({model: bge-small}). Tags are hashed on the older engine-specific form
# ({type: fastembed, model: BAAI/...}), so results from before the switch keep their tags.
def embedder_to_new(c: dict) -> dict:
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


def reranker_to_new(c: dict) -> dict:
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
