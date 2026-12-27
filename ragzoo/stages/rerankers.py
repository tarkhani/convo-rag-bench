"""Rerankers: re-score the top `candidates` with a cross-encoder; the rest keep their order.

  none           pass-through (default when a strategy has no reranker stage)
  cross_encoder  a model by name (ragzoo/models.py). Runs with fastembed or sentence-transformers locally / on
                 Kaggle, or on the backend's /rerank endpoint with --target pod | api.
  fastembed, endpoint: the engines behind cross_encoder; still accepted in old configs.
"""
from __future__ import annotations

from ragzoo.stages.runtime import RUNTIME, backend, missing, placeholder
from ragzoo.util import post_json


class NoReranker:
    def __init__(self, **_):
        pass

    def rerank(self, question, ranked):
        return ranked


class _Base:
    def __init__(self, candidates: int = 50, model: str | None = None, **_):
        self.candidates, self.model = candidates, model

    def rerank(self, question, ranked):
        head, tail = ranked[: self.candidates], ranked[self.candidates:]
        if not head:
            return ranked
        scores = self.score(question, [u.index_text for u, _ in head])
        order = sorted(range(len(head)), key=lambda i: -scores[i])
        return [(head[i][0], float(scores[i])) for i in order] + tail


class FastEmbedReranker(_Base):
    def __init__(self, candidates: int = 50, model: str = "Xenova/ms-marco-MiniLM-L-6-v2", batch_size: int = 16, **kw):
        super().__init__(candidates, model)
        self.batch = batch_size
        self._m = None

    @staticmethod
    def unavailable_reason(conf, cfg):
        return missing("fastembed", "pip install fastembed")

    def score(self, question, texts):
        if self._m is None:
            from fastembed.rerank.cross_encoder import TextCrossEncoder
            cache = RUNTIME["cfg"]["paths"]["cache"] / "models" if RUNTIME["cfg"] else None
            from ragzoo.device import onnx_providers
            pref = (RUNTIME["cfg"] or {}).get("compute", {}).get("device", "auto") if RUNTIME["cfg"] else "auto"
            self._m = TextCrossEncoder(self.model, cache_dir=str(cache) if cache else None, providers=onnx_providers(pref))
        return list(self._m.rerank(question, texts, batch_size=self.batch))


class EndpointReranker(_Base):
    def __init__(self, candidates: int = 50, model: str | None = None, backend_name: str | None = None, **kw):
        super().__init__(candidates, model)
        self.backend_name = backend_name

    @staticmethod
    def unavailable_reason(conf, cfg):
        b = backend(cfg, conf.get("backend_name"))
        if placeholder(b, "rerank_base_url"):
            return f"backend '{b['name']}' base_url is still a placeholder in config.yaml"
        if not (conf.get("model") or b.get("rerank")):
            return f"backend '{b['name']}' has no `rerank:` model in config.yaml"
        return None

    def score(self, question, texts):
        b = backend(RUNTIME["cfg"], self.backend_name)
        url = (b.get("rerank_base_url") or b["base_url"]).rstrip("/") + "/rerank"
        body = {"model": self.model or b["rerank"], "query": question, "documents": texts, "texts": texts}
        data = post_json(url, body, b.get("api_key"), RUNTIME["cfg"]["run"].get("timeout_s", 120))
        rows = data.get("results", data) if isinstance(data, dict) else data   # Cohere/vLLM style or TEI style
        scores = [0.0] * len(texts)
        for row in rows:
            scores[row["index"]] = row.get("relevance_score", row.get("score", 0.0))
        return scores


class STReranker(_Base):
    """sentence-transformers CrossEncoder (torch), CUDA when available: any HF cross-encoder."""

    def __init__(self, candidates: int = 50, model: str | None = None, batch_size: int = 16, **kw):
        super().__init__(candidates, model)
        self.batch, self._m = batch_size, None

    def score(self, question, texts):
        if self._m is None:
            from sentence_transformers import CrossEncoder
            from ragzoo.stages.runtime import st_device
            self._m = CrossEncoder(self.model, device=st_device(), trust_remote_code=True)
        return [float(x) for x in self._m.predict([(question, t) for t in texts], batch_size=self.batch)]


def _engine(conf: dict, cfg: dict):
    from ragzoo import models as M
    from ragzoo.stages.runtime import inprocess_engine, uses_endpoint
    kw = {k: v for k, v in conf.items() if k != "type"}
    hf = M.hf_id("reranker", kw.get("model") or "minilm")
    kw["model"] = hf
    if uses_endpoint(cfg):
        return EndpointReranker, kw, None
    eng, why = inprocess_engine("reranker", hf)
    return {"fastembed": FastEmbedReranker, "st": STReranker}.get(eng), kw, why


class CrossEncoderReranker:
    """cross_encoder: a reranker model by name ({model: minilm}, see ragzoo/models.py). Runs in-process
    (fastembed, else sentence-transformers) locally / on Kaggle, or on the backend's /rerank with --target pod | api."""

    def __new__(cls, **conf):
        from ragzoo.stages.runtime import RUNTIME
        impl, kw, why = _engine(conf, RUNTIME["cfg"])
        if impl is None:
            raise SystemExit(f"reranker {conf.get('model')}: {why}")
        return impl(**kw)

    @staticmethod
    def unavailable_reason(conf, cfg):
        impl, kw, why = _engine(conf, cfg)
        if impl is None:
            return why
        fn = getattr(impl, "unavailable_reason", None)
        return fn(kw, cfg) if fn else None


RERANKERS = {"none": NoReranker, "cross_encoder": CrossEncoderReranker,
             "fastembed": FastEmbedReranker, "endpoint": EndpointReranker}   # last two: old configs
