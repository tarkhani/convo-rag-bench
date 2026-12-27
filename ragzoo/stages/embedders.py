"""Embedders. All return L2-normalised float32 numpy arrays.

A strategy names the model ({model: bge-small}, see ragzoo/models.py); the engine follows from --target:
  wordllama            static token embeddings, instant (model: wordllama)
  fastembed            ONNX, GPU if available else CPU (local / kaggle, models fastembed supports)
  sentence-transformers torch, CUDA if available (local / kaggle, any other HF model, e.g. bge-m3)
  endpoint             OpenAI-compatible /embeddings on the pod / API (--target pod | api)
"""
from __future__ import annotations

from ragzoo.stages.runtime import RUNTIME, backend, missing, placeholder
from ragzoo.util import post_json


def _norm(x):
    import numpy as np
    x = np.asarray(x, dtype="float32")
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n == 0] = 1
    return x / n


class WordLlamaEmbedder:
    def __init__(self, dim: int = 256, **_):
        self.dim = dim
        self._m = None

    @staticmethod
    def unavailable_reason(conf, cfg):
        return missing("wordllama", "pip install wordllama") or missing("numpy", "pip install numpy")

    def _model(self):
        if self._m is None:
            from pathlib import Path
            import wordllama
            from wordllama import WordLlama
            pkg = Path(wordllama.__file__).parent   # weights + tokenizer ship inside the wheel: no download
            try:
                self._m = WordLlama.load(cache_dir=pkg, dim=self.dim, disable_download=True)
            except FileNotFoundError:
                self._m = WordLlama.load(dim=self.dim)
        return self._m

    def embed(self, texts, kind="doc"):
        return _norm(self._model().embed(list(texts)))


class FastEmbedEmbedder:
    QUERY_PREFIX = {"BAAI/bge-small-en-v1.5": "Represent this sentence for searching relevant passages: ",
                    "BAAI/bge-base-en-v1.5": "Represent this sentence for searching relevant passages: "}

    def __init__(self, model: str = "BAAI/bge-small-en-v1.5", batch_size: int = 16, threads: int | None = None, **_):
        self.model, self.batch, self.threads = model, batch_size, threads
        self._m = None

    @staticmethod
    def unavailable_reason(conf, cfg):
        return missing("fastembed", "pip install fastembed")

    def _model(self):
        if self._m is None:
            from fastembed import TextEmbedding
            cache = RUNTIME["cfg"]["paths"]["cache"] / "models" if RUNTIME["cfg"] else None
            from ragzoo.device import onnx_providers
            pref = (RUNTIME["cfg"] or {}).get("compute", {}).get("device", "auto") if RUNTIME["cfg"] else "auto"
            self._m = TextEmbedding(self.model, cache_dir=str(cache) if cache else None, threads=self.threads,
                                    providers=onnx_providers(pref))
        return self._m

    def embed(self, texts, kind="doc"):
        texts = list(texts)
        if kind == "query":
            texts = [self.QUERY_PREFIX.get(self.model, "") + t for t in texts]
        return _norm(list(self._model().embed(texts, batch_size=self.batch)))


class STEmbedder:
    """sentence-transformers (torch): any HF embedding model, CUDA when available."""

    def __init__(self, model: str, batch_size: int = 16, **_):
        self.model, self.batch, self._m = model, batch_size, None

    def embed(self, texts, kind="doc"):
        if self._m is None:
            from sentence_transformers import SentenceTransformer
            from ragzoo.stages.runtime import st_device
            cache = RUNTIME["cfg"]["paths"]["cache"] / "models" if RUNTIME["cfg"] else None
            self._m = SentenceTransformer(self.model, device=st_device(), cache_folder=str(cache) if cache else None,
                                          trust_remote_code=True)
        texts = list(texts)
        if kind == "query":
            texts = [FastEmbedEmbedder.QUERY_PREFIX.get(self.model, "") + t for t in texts]
        return _norm(self._m.encode(texts, batch_size=self.batch, normalize_embeddings=True))


class EndpointEmbedder:
    def __init__(self, model: str | None = None, backend_name: str | None = None, batch_size: int = 64, **_):
        self.model_override, self.backend_name, self.batch = model, backend_name, batch_size

    @staticmethod
    def unavailable_reason(conf, cfg):
        b = backend(cfg, conf.get("backend_name"))
        if placeholder(b, "embed_base_url"):
            return f"backend '{b['name']}' base_url is still a placeholder in config.yaml"
        if not (conf.get("model") or b.get("embed")):
            return f"backend '{b['name']}' has no `embed:` model in config.yaml"
        return missing("numpy", "pip install numpy")

    def embed(self, texts, kind="doc"):
        b = backend(RUNTIME["cfg"], self.backend_name)
        url = (b.get("embed_base_url") or b["base_url"]).rstrip("/") + "/embeddings"
        out, texts = [], list(texts)
        for i in range(0, len(texts), self.batch):
            body = {"model": self.model_override or b["embed"], "input": texts[i:i + self.batch]}
            data = post_json(url, body, b.get("api_key"), RUNTIME["cfg"]["run"].get("timeout_s", 120))["data"]
            out += [d["embedding"] for d in sorted(data, key=lambda d: d["index"])]
        return _norm(out)


EMBEDDERS = {"wordllama": WordLlamaEmbedder, "fastembed": FastEmbedEmbedder, "endpoint": EndpointEmbedder}


def _engine(conf: dict, cfg: dict):
    """(class, kwargs, reason) for an embedder config, new form {model: name} or old form {type: ...}."""
    from ragzoo import models as M
    from ragzoo.stages.runtime import inprocess_engine, uses_endpoint
    conf = dict(conf)
    if "type" in conf:                                   # old form / explicit engine
        t = conf.pop("type")
        cls = EMBEDDERS.get(t)
        return cls, conf, (None if cls else f"unknown embedder '{t}'")
    name = conf.pop("model", "bge-small")
    if name == "wordllama":
        return WordLlamaEmbedder, conf, None
    hf = M.hf_id("embedder", name)
    if uses_endpoint(cfg):
        return EndpointEmbedder, {**conf, "model": hf}, None
    eng, why = inprocess_engine("embedder", hf)
    if eng == "fastembed":
        return FastEmbedEmbedder, {**conf, "model": hf}, None
    if eng == "st":
        return STEmbedder, {**conf, "model": hf}, None
    return None, conf, why


def build_embedder(conf: dict):
    cls, kw, why = _engine(conf, RUNTIME["cfg"])
    if cls is None:
        raise SystemExit(f"embedder {conf}: {why}")
    return cls(**kw)


def embedder_unavailable(conf: dict, cfg: dict) -> str | None:
    cls, kw, why = _engine(conf, cfg)
    if cls is None:
        return why
    fn = getattr(cls, "unavailable_reason", None)
    return fn({**kw, "type": "x"}, cfg) if fn else None
