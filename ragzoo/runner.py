"""Planner + resumable runner. One JSON record per job in results/runs/<date>.jsonl, per-item logs in logs/<run_id>/."""
from __future__ import annotations

import itertools
import json
import os
import pickle
import platform
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone

from ragzoo import __version__, registry, stages
from ragzoo.stages.runtime import where as stages_where
from ragzoo.config import backend_settings
from ragzoo.device import summary as device_summary
from ragzoo.datasets import adapter_for
from ragzoo.metrics import aggregate, answer_metrics, retrieval_metrics
from ragzoo.spec import Spec, resolve
from ragzoo.stages.generators import ResponseCache
from ragzoo.util import git_state, read_jsonl, sha, write_jsonl

# Bump when a metric or the way answers are scored changes: old results stop counting as done.
SCORING_VERSION = 2
KEY_VERSION = 2   # records from before 2026-12-09 have no key_version: shown as legacy, never ranked

REQUIRED = ["run_id", "job_key", "tag", "strategy", "dataset", "data_version", "limit", "n_questions",
            "stages", "metrics", "primary_metric", "per_group", "validity", "created"]


@dataclass
class Job:
    dataset: str
    spec: Spec
    limit: int | None
    seed: int = 0
    qtypes: list[str] | None = None
    status: str = "todo"
    reason: str = ""
    data_version: str = "?"
    judge: bool = False
    judge_id: str = ""
    convs: list[str] | None = None   # only these conversations / meetings (corpus ids)

    @property
    def key(self) -> str:
        parts = [self.spec.identity, self.dataset, self.data_version, self.limit, self.seed, ",".join(self.qtypes or [])]
        extra = ([f"judge={self.judge_id or '?'}"] if self.judge else []) + \
            ([f"conv={','.join(sorted(self.convs))}"] if self.convs else [])
        return "|".join(map(str, parts + extra + [f"scoring={SCORING_VERSION}"]))


def expand_sweep(base_overrides: dict, sweep: dict | None) -> list[dict]:
    if not sweep:
        return [dict(base_overrides)]
    keys = list(sweep)
    vals = [v if isinstance(v, list) else [v] for v in sweep.values()]
    return [{**base_overrides, **dict(zip(keys, combo))} for combo in itertools.product(*vals)]


def norm_key(key: str) -> str:
    """Old job keys started with the full tag (id~variant@hash); drop the variant name so renames don't matter."""
    first, sep, rest = key.partition("|")
    sid, _, h = first.partition("@")
    return f"{sid.split('~')[0]}@{h}{sep}{rest}"


def done_index(cfg) -> dict[str, dict]:
    out = {}
    for p in sorted((cfg["paths"]["results"] / "runs").glob("*.jsonl")):
        for r in read_jsonl(p):
            out[norm_key(r["job_key"])] = r
    return out


def default_llm(cfg) -> str:
    """The answer model used when a run doesn't pick one with --llm: depends on where it runs (config.yaml)."""
    from ragzoo.models import llm_short
    from ragzoo.stages.runtime import where
    if where(cfg) == "kaggle" and not os.environ.get("RAGZOO_WHERE"):
        return llm_short(cfg["remote"]["kaggle"]["llm"])
    return llm_short(backend_settings(cfg)["llm"])


def _judge_id(cfg) -> str:
    from ragzoo.judge import judge_id
    try:
        return judge_id(cfg)
    except SystemExit:
        return "?"


def plan(cfg, datasets, strategies, overrides=None, sweep=None, limit=None, seed=0, qtypes=None, force=False, judge=False,
         chunks=None, convs=None):
    jobs, done, seen = [], done_index(cfg), set()
    for ds in datasets:
        ad = adapter_for(ds, cfg)
        dv = ad.data_version() if ad.is_prepared() else "not-downloaded"
        for ref in strategies:
            for ov in [{**o, **c, **{k: o[k] for k in (sweep or {}) if k in o}}
                       for c in (chunks or [{}]) for o in expand_sweep(overrides or {}, sweep)]:
                spec = resolve(ref, ov, lenient=True)
                g = spec.stages["generator"]
                if g.get("type") == "llm" and not g.get("model"):
                    g["model"] = default_llm(cfg)   # the LLM is part of the job, so runs with different LLMs never mix
                ix = spec.stages["index"]
                if ix.get("type") in ("mem0", "graphiti") and not ix.get("model"):
                    ix["model"] = default_llm(cfg)
                c = spec.stages.get("context")
                if c and c.get("type") != "none" and not c.get("model"):
                    c["model"] = default_llm(cfg)
                jflag = judge and spec.stages["generator"]["type"] != "none"
                j = Job(ds, spec, limit, seed, qtypes, data_version=dv, judge=jflag,
                        judge_id=_judge_id(cfg) if jflag else "", convs=convs or None)
                if j.key in seen:
                    continue
                # planning a Kaggle job locally: the notebook installs what it needs, so ignore what is missing here
                remote_plan = stages_where(cfg) == "kaggle" and not os.environ.get("RAGZOO_WHERE")
                reason = None if remote_plan else stages.unavailable_reason(spec.stages, cfg)
                if reason:
                    j.status, j.reason = "skip", reason
                elif j.key in done and not force:
                    j.status, j.reason = "done", f"already in results ({done[j.key]['run_id']})"
                seen.add(j.key)
                jobs.append(j)
    return jobs


INDEX_VERSION = 2   # bump when a segmenter or index changes what it builds (2: fixed_words turn credit)


class IndexCache:
    """Index cache keyed by (dataset, data_version, corpus, ingestion-stage config)."""

    def __init__(self, cfg):
        self.root = cfg["paths"]["cache"] / "index"
        self.cfg = cfg

    def get_or_build(self, dataset, dv, corpus_id, sessions, spec: Spec):
        from ragzoo.spec import legacy_view
        ing = legacy_view({k: spec.stages[k] for k in stages.INGESTION_STAGES if k in spec.stages})
        if spec.stages["index"].get("type") == "graphiti":
            ing["memory"] = spec.behaviour["memory"]   # package and reply cap: not in the stage settings
        path = self.root / dataset / dv / sha({"ing": ing, "v": INDEX_VERSION}, 12) / f"{sha(corpus_id, 12)}.pkl"
        if path.exists():
            with open(path, "rb") as f:
                return pickle.load(f), True
        units = stages.build("segmenter", spec.stages["segmenter"]).split(sessions)
        cconf = spec.stages.get("context") or {"type": "none"}
        if cconf["type"] != "none":
            from ragzoo.context import ContextNotes
            notes = ContextNotes(self.cfg, dataset, dv, cconf, spec.stages["segmenter"])
            notes.build(notes.scopes(corpus_id, sessions, units))
            notes.apply(corpus_id, units, sessions)
        idx = stages.build("index", spec.stages["index"]).build(units)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(idx, f, protocol=pickle.HIGHEST_PROTOCOL)
        return idx, False


def _packages() -> dict:
    """Versions of the packages that can change a score, recorded with every result."""
    from importlib import metadata
    out = {}
    for n in ("numpy", "fastembed", "fastembed-gpu", "onnxruntime", "onnxruntime-gpu", "sentence-transformers", "torch", "wordllama", "mem0ai",
              "graphiti-core", "PyYAML"):
        try:
            out[n] = metadata.version(n)
        except metadata.PackageNotFoundError:
            pass
    if os.environ.get("RAGZOO_OLLAMA_VERSION_USED"):
        out["ollama"] = os.environ["RAGZOO_OLLAMA_VERSION_USED"]
    if os.environ.get("RAGZOO_OLLAMA_MODELS"):
        out["ollama_models"] = json.loads(os.environ["RAGZOO_OLLAMA_MODELS"])
    return out


def stamp(msg: str):
    """Progress line with the time, flushed at once so it shows up live (Kaggle log, terminal)."""
    print(f"{datetime.now().strftime('%H:%M:%S')} {msg}", flush=True)


def run_job(cfg, job: Job, allow_large=False, log=stamp) -> dict:
    from ragzoo.stages.runtime import RUNTIME
    RUNTIME["cfg"] = cfg
    ad = adapter_for(job.dataset, cfg)
    ad.prepare(allow_large=allow_large, log=log)
    job.data_version = ad.data_version()
    corpora, questions = ad.load()
    n_all = len(questions)
    if job.convs:
        unknown = set(job.convs) - set(corpora)
        if unknown:
            raise SystemExit(f"--conv: {', '.join(sorted(unknown))} not in {job.dataset}. Some ids: {', '.join(list(corpora)[:5])}")
        questions = [q for q in questions if q.corpus_id in job.convs]
    qs = ad.sample(questions, job.limit, job.seed, job.qtypes)
    spec = job.spec
    retriever = stages.build("retriever", spec.stages["retriever"])
    reranker = stages.build("reranker", spec.stages.get("reranker") or stages.OPTIONAL["reranker"])
    gconf = spec.stages["generator"]
    if gconf["type"] == "none":
        gen = stages.build("generator", gconf)
        backend = None
    else:
        backend = backend_settings(cfg)
        gen = stages.build("generator", gconf, backend=backend, run=cfg["run"],
                           cache=ResponseCache(cfg["paths"]["cache"] / "responses.sqlite"))
    rcache = ResponseCache(cfg["paths"]["cache"] / "responses.sqlite")
    judge_fn = None
    if job.judge:
        from ragzoo.judge import Judge
        judge_fn = Judge(cfg, rcache)
        job.judge_id = judge_fn.key
    k_used = min(retriever.k, gconf.get("top_n") or retriever.k)
    cands = getattr(reranker, "candidates", 0) or 0
    if cands > getattr(retriever, "depth", cands):   # a reranker set to re-score 50 must get 50 candidates
        retriever.depth = cands
    run_id = f"{datetime.now().strftime('%Y%m%d-%H%M%S')}_{job.dataset}_{spec.tag.replace('~', '-').replace('@', '-')}"
    log(f"[run] {spec.name}  tag={spec.tag}  dataset={job.dataset}  questions={len(qs)}")

    t0 = time.perf_counter()
    cache, built, reused, n_units = IndexCache(cfg), 0, 0, 0
    indexes = {}
    for cid in sorted({q.corpus_id for q in qs}):
        log(f"[index] {cid}: loading or building")
        idx, hit = cache.get_or_build(job.dataset, job.data_version, cid, corpora[cid], spec)
        log(f"[index] {cid}: {'reused from cache' if hit else 'built'}, {len(idx.units)} units")
        indexes[cid] = idx
        n_units += len(idx.units)
        reused += hit
        built += not hit
    index_s = time.perf_counter() - t0

    items, primary = [], ("f1" if getattr(retriever, "baseline", False) else "recall@10")
    tq = time.perf_counter()
    for qi, q in enumerate(qs, 1):
        if qi in (1, 5) or qi % 25 == 0 or qi == len(qs):
            rate = (time.perf_counter() - tq) / max(qi - 1, 1)
            log(f"[run] question {qi}/{len(qs)}" + (f", {rate:.1f}s each, ~{rate * (len(qs) - qi + 1) / 60:.0f} min left" if qi > 1 else ""))
        t = time.perf_counter()
        extra = {"gold": q.evidence} if getattr(retriever, "needs_gold", False) else {}
        ranked = [u for u, _ in reranker.rerank(q.question, retriever.retrieve(indexes[q.corpus_id], q.question, **extra))]
        n_cached = (getattr(gen, "usage", None) or {}).get("cached", 0)
        pred = gen.answer(q.question, ranked[:k_used], now=q.now)
        cached = (getattr(gen, "usage", None) or {}).get("cached", 0) > n_cached
        lat = (time.perf_counter() - t) * 1000
        m = {}
        if q.evidence and not getattr(retriever, "baseline", False):   # baselines do not rank anything
            m.update(retrieval_metrics(ranked, q.evidence, q.evidence_sessions, k_used,
                                       all_units=indexes[q.corpus_id].units,
                                       multi_session=len(corpora[q.corpus_id]) > 1))
        m.update(answer_metrics(pred, q.answer, q.answerable))
        m["context_tokens"] = sum(len(u.index_text.split()) for u in ranked[:k_used])
        items.append({"qid": q.qid, "qtype": q.qtype, "answerable": q.answerable, "question": q.question, "gold": q.answer,
                      "gold_turns": q.evidence, "pred": pred, "latency_ms": round(lat, 2), "cached": cached,
                      "retrieved": [u.unit_id for u in ranked[:k_used]], "metrics": m})
    # Judge after all answers are in: with one LLM in GPU memory at a time, judging question by question would swap the
    # answer model and the judge twice per question (most of the run time, and it counted as answer latency).
    if judge_fn:
        tj, todo = time.perf_counter(), [(q, it) for q, it in zip(qs, items) if it["pred"] is not None]
        for ji, (q, it) in enumerate(todo, 1):
            if ji in (1, 5) or ji % 25 == 0 or ji == len(todo):
                rate = (time.perf_counter() - tj) / max(ji - 1, 1)
                log(f"[judge] answer {ji}/{len(todo)}" + (f", {rate:.1f}s each, ~{rate * (len(todo) - ji + 1) / 60:.0f} min left" if ji > 1 else ""))
            it["metrics"]["accuracy"] = judge_fn(q.question, q.answer, it["pred"], q.answerable, now=q.now)
    import sys
    if "ragzoo.stages.memory" in sys.modules:   # close embedded memory stores now, not at interpreter shutdown
        sys.modules["ragzoo.stages.memory"]._close_all()
    if gconf["type"] != "none":
        primary = "accuracy" if judge_fn else "f1"
    agg = aggregate(items, primary)
    if judge_fn:   # a blended accuracy hides abstention-driven wins: report both halves
        for name, sel in (("accuracy_answerable", True), ("accuracy_unanswerable", False)):
            vals = [it["metrics"]["accuracy"] for it in items if it["answerable"] is sel and "accuracy" in it["metrics"]]
            if vals:
                agg["metrics"][name] = round(sum(vals) / len(vals), 4)

    validity = []
    if len(qs) < n_all:
        validity.append(f"subset: {len(qs)} of {n_all} questions" + (f" (conv {','.join(job.convs)})" if job.convs else ""))
    g = git_state()
    if g["dirty"]:
        validity.append("dirty git tree")
    if g["commit"] is None:
        validity.append("not a git checkout")
    rec = {
        "run_id": run_id, "job_key": job.key, "tag": spec.tag, "name": spec.name,
        "strategy": spec.strategy, "variant": spec.variant, "overrides": spec.overrides,
        "dataset": job.dataset, "data_version": job.data_version, "limit": job.limit, "seed": job.seed,
        "qtypes": job.qtypes, "convs": job.convs, "n_questions": len(qs), "n_units": n_units,
        "qset": sha(sorted(q.qid for q in qs), 12),   # runs are ranked together only on the same questions
        "stages": spec.stages,
        "backend": ({k: backend[k] for k in ("name", "base_url", "llm")} if backend else None),
        "usage": getattr(gen, "usage", None),
        "judge": judge_fn.id if judge_fn else None,
        "judge_key": judge_fn.key if judge_fn else None,
        "key_version": KEY_VERSION, "scoring_version": SCORING_VERSION,
        "behaviour": spec.behaviour,
        "packages": _packages(),
        **agg,
        "index": {"built": built, "reused": reused, "seconds": round(index_s, 2)},
        "wall_s": round(time.perf_counter() - t0, 2),
        "harness": {"ragzoo": __version__, "python": platform.python_version()},
        "compute": {"where": stages_where(cfg), **device_summary(cfg.get("compute", {}).get("device", "auto"))},
        "git": g,
        "validity": {"leaderboard_valid": not validity, "reasons": validity},
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    missing = [k for k in REQUIRED if k not in rec]
    if missing:
        raise RuntimeError(f"result record missing {missing}")
    write_jsonl(cfg["paths"]["logs"] / run_id / "items.jsonl", items)
    write_jsonl(cfg["paths"]["results"] / "runs" / f"{datetime.now().strftime('%Y-%m-%d')}.jsonl", [rec])
    return rec


def latest_records(cfg) -> list[dict]:
    return list(done_index(cfg).values())
