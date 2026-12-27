"""Metrics. Retrieval metrics are turn-level, so chunkers of different sizes compare fairly:
a big chunk only gets credit for the gold turns it actually contains."""
from __future__ import annotations

import math
import random
import re
import string
from collections import Counter

KS = (1, 5, 10, 20)
WORD_BUDGET = 1000   # words of context, roughly what a small generator prompt can hold


# Result records store two word-based metrics under their original names; reports show these labels instead.
METRIC_LABELS = {"recall@1000tok": "recall@1000words", "context_tokens": "context_words"}


def ideal_dcg(units, gold: set, k: int = 10) -> float:
    """Best coverage-DCG this chunking allows: greedily take the unit that covers the most uncovered gold turns.
    With one turn per unit and 3 gold turns the best is 0.71, not 1; dividing by it makes nDCG comparable
    across chunkings."""
    cand = [gold.intersection(u.turn_ids) for u in units]
    cand = [c for c in cand if c]
    covered, dcg = set(), 0.0
    for i in range(k):
        best = max(cand, key=lambda c: len(c - covered), default=set())
        gain = len(best - covered)
        if not gain:
            break
        dcg += gain / len(gold) / math.log2(i + 2)
        covered |= best
    return dcg


def retrieval_metrics(ranked_units, gold_turns: list[str], gold_sessions: list[str], k_used: int,
                      all_units=None, multi_session: bool = True) -> dict:
    """all_units: every unit of the index (for nDCG's ideal). multi_session=False hides session_recall, which is
    always 1 when a corpus has one session."""
    gold = set(gold_turns)
    out = {}
    if not gold:
        return out
    first_hit, covered_so_far, gains = None, set(), []
    for r, u in enumerate(ranked_units, 1):
        hit = gold.intersection(u.turn_ids)
        if hit and first_hit is None:
            first_hit = r
        gains.append(len(hit - covered_so_far) / len(gold))   # credit only for newly covered gold turns
        covered_so_far |= hit
    for k in KS:
        covered = set()
        for u in ranked_units[:k]:
            covered |= gold.intersection(u.turn_ids)
        out[f"recall@{k}"] = len(covered) / len(gold)
        out[f"hit@{k}"] = 1.0 if covered else 0.0
    out["mrr"] = 1.0 / first_hit if first_hit else 0.0
    # coverage nDCG: ideal = every gold turn covered by the first unit; overlapping units cannot double count
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains[:10]))
    ideal = ideal_dcg(all_units if all_units is not None else ranked_units, gold) or 1.0
    out["ndcg@10"] = min(1.0, dcg / ideal) if dcg else 0.0
    # equal-budget recall: fill WORD_BUDGET words in rank order, so big and small chunks compete fairly
    covered, used = set(), 0
    for u in ranked_units:
        t = len(u.index_text.split())
        if used and used + t > WORD_BUDGET:
            break
        covered |= gold.intersection(u.turn_ids)
        used += t
    out[f"recall@{WORD_BUDGET}tok"] = len(covered) / len(gold)
    if gold_sessions and multi_session:
        got = {u.session_id for u in ranked_units[:10]}
        out["session_recall@10"] = len(got & set(gold_sessions)) / len(set(gold_sessions))
    # what the generator actually gets: top k_used units
    covered = set()
    for u in ranked_units[:k_used]:
        covered |= gold.intersection(u.turn_ids)
    out["recall@k"] = len(covered) / len(gold)
    return out


def _norm(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)   # SQuAD normalisation
    return " ".join(s.split())


def token_f1(pred: str, gold: str) -> float:
    p, g = _norm(pred).split(), _norm(gold).split()
    if not p or not g:
        return float(p == g)
    common = Counter(p) & Counter(g)
    n = sum(common.values())
    if n == 0:
        return 0.0
    prec, rec = n / len(p), n / len(g)
    return 2 * prec * rec / (prec + rec)


ABSTAIN_PHRASES = ("i dont know", "i do not know", "not mentioned", "no information", "cannot be determined",
                   "can not be determined", "not enough information", "no mention", "not specified", "not stated",
                   "unanswerable")


def is_abstain(pred: str) -> bool:
    """The answer as a whole declines: it is one of the phrases, starts with one, or is a short reply built on one.
    A long answer that only uses a word like "unknown" in passing is an answer, not an abstention."""
    p = _norm(pred)
    if not p:
        return False
    if p in ("unknown", "none", "n/a", "na") or any(p.startswith(x) for x in ABSTAIN_PHRASES):
        return True
    return len(p.split()) <= 12 and any(x in p for x in ABSTAIN_PHRASES)


def answer_metrics(pred: str | None, gold: str | None, answerable: bool) -> dict:
    if pred is None:
        return {}
    abst = is_abstain(pred)
    out = {"abstained": float(abst)}
    if answerable and gold is not None:
        out["f1"] = token_f1(pred, gold)
        out["em"] = float(_norm(pred) == _norm(gold))
    else:
        out["abstain_correct"] = float(abst)
    return out


def bootstrap_ci(values, n: int = 1000, seed: int = 0):
    if len(values) < 2:
        return None
    rng = random.Random(seed)
    m = len(values)
    means = sorted(sum(rng.choice(values) for _ in range(m)) / m for _ in range(n))
    return [round(means[int(0.025 * n)], 4), round(means[int(0.975 * n) - 1], 4)]


def percentile(xs, p):
    if not xs:
        return None
    xs = sorted(xs)
    i = min(len(xs) - 1, max(0, math.ceil(p / 100 * len(xs)) - 1))
    return xs[i]


def aggregate(items: list[dict], primary: str) -> dict:
    keys = sorted({k for it in items for k in it["metrics"]})
    mean = lambda vs: round(sum(vs) / len(vs), 4) if vs else None
    metrics = {k: mean([it["metrics"][k] for it in items if k in it["metrics"]]) for k in keys}
    groups = {}
    for it in items:
        groups.setdefault(it["qtype"], []).append(it)
    per_group = {g: {"n": len(v), **{k: mean([i["metrics"][k] for i in v if k in i["metrics"]]) for k in keys
                                     if any(k in i["metrics"] for i in v)}} for g, v in sorted(groups.items())}
    prim_vals = [it["metrics"][primary] for it in items if primary in it["metrics"]]
    lat = [it["latency_ms"] for it in items if not it.get("cached")]   # cached LLM answers are not real latency
    return {"metrics": metrics, "primary_metric": primary, "ci95": bootstrap_ci(prim_vals),
            "n_scored": len(prim_vals), "per_group": per_group,
            "latency_ms": {"p50": percentile(lat, 50), "p95": percentile(lat, 95), "n": len(lat),
                           "cached_skipped": len(items) - len(lat)}}
