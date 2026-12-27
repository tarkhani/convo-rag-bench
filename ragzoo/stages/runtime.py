"""Run-wide context the components can read (config, cache dir). Set once by the runner."""
from __future__ import annotations

import importlib.util

RUNTIME: dict = {"cfg": None}


def missing(module: str, hint: str) -> str | None:
    return None if importlib.util.find_spec(module) else f"needs `{hint}`"


def backend(cfg: dict, name: str | None = None) -> dict:
    from ragzoo.config import backend_settings
    if name:
        cfg = {**cfg, "backend": name}
    return backend_settings(cfg)


def placeholder(b: dict, url_key: str = "base_url") -> bool:
    url = b.get(url_key) or b.get("base_url", "")
    return "POD_ID" in url or "YOUR-" in url


def run_target(cfg: dict | None) -> str:
    """local | kaggle | pod | api. Set by --target; inside a Kaggle notebook RAGZOO_TARGET=kaggle."""
    import os
    return os.environ.get("RAGZOO_TARGET") or (cfg or {}).get("target") or "local"


def uses_endpoint(cfg: dict | None) -> bool:
    """pod / api: embeddings, reranking and LLM calls go to the backend server instead of running in-process."""
    return run_target(cfg) in ("pod", "api")


_FE = {}


def fastembed_supports(kind: str, hf: str) -> bool:
    if importlib.util.find_spec("fastembed") is None:
        return False
    if kind not in _FE:
        if kind == "embedder":
            from fastembed import TextEmbedding as C
        else:
            from fastembed.rerank.cross_encoder import TextCrossEncoder as C
        _FE[kind] = {m["model"].lower() for m in C.list_supported_models()}
    return hf.lower() in _FE[kind]


def inprocess_engine(kind: str, hf: str) -> tuple[str | None, str | None]:
    """(engine, reason-if-unavailable) for running `hf` on this machine: fastembed first, then sentence-transformers."""
    if fastembed_supports(kind, hf):
        return "fastembed", None
    if importlib.util.find_spec("sentence_transformers"):
        return "st", None
    if importlib.util.find_spec("fastembed") is None:
        return None, "needs `pip install fastembed`"
    return None, (f"{hf} is not available in fastembed; needs `pip install sentence-transformers` (~2 GB with torch) "
                  f"here, or run it with --target kaggle / --target pod")


def st_device() -> str:
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"
