"""Check the LLM judge against human labels: `zoo judge sample` writes answers to label by hand, `zoo judge evaluate` scores
the judge on them (agreement and Cohen's kappa). Publish the agreement next to any accuracy number.

The sample is stratified by question type and over-samples the cases a judge gets wrong most: dates and numbers,
and answers where the judge and token F1 disagree.
"""
from __future__ import annotations

import csv
import json
import random
import re
from pathlib import Path

FIELDS = ["run_id", "qid", "qtype", "question", "gold", "pred", "judge", "f1", "human"]


def _hard(it) -> bool:
    m = it["metrics"]
    dates = bool(re.search(r"\b(19|20)\d\d\b|\bjanuary|february|march|april|may|june|july|august|september|october|"
                           r"november|december\b|\d", str(it.get("gold") or ""), re.I))
    disagree = ("f1" in m) and ((m.get("accuracy") == 1 and m["f1"] == 0) or (m.get("accuracy") == 0 and m["f1"] >= 0.6))
    return dates or disagree


def sample(cfg, run_ids: list[str], n: int = 150, seed: int = 0, out: Path | None = None) -> Path:
    rng = random.Random(seed)
    pool = []
    for rid in run_ids:
        p = cfg["paths"]["logs"] / rid / "items.jsonl"
        if not p.exists():
            raise SystemExit(f"no per-question log for run {rid} ({p})")
        for line in open(p, encoding="utf-8"):
            it = json.loads(line)
            if "accuracy" in it["metrics"] and it.get("pred") is not None:
                pool.append((rid, it))
    if not pool:
        raise SystemExit("those runs have no judged answers (run them with --judge)")
    hard = [x for x in pool if _hard(x[1])]
    rest = [x for x in pool if not _hard(x[1])]
    rng.shuffle(hard)
    rng.shuffle(rest)
    take = hard[: n // 2]
    by_type = {}
    for x in rest + hard[n // 2:]:
        by_type.setdefault(x[1]["qtype"], []).append(x)
    while len(take) < n and any(by_type.values()):
        for t in sorted(by_type):
            if by_type[t] and len(take) < n:
                take.append(by_type[t].pop())
    out = out or cfg["paths"]["reports"] / "judge_labels.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for rid, it in take:
            w.writerow({"run_id": rid, "qid": it["qid"], "qtype": it["qtype"], "question": it["question"],
                        "gold": it.get("gold") if it.get("gold") is not None else "(should abstain)",
                        "pred": it["pred"], "judge": int(it["metrics"]["accuracy"]),
                        "f1": round(it["metrics"].get("f1", 0), 3) if "f1" in it["metrics"] else "", "human": ""})
    return out


def evaluate(path: Path) -> dict:
    rows = [r for r in csv.DictReader(open(path, encoding="utf-8")) if str(r.get("human", "")).strip() in ("0", "1")]
    if not rows:
        raise SystemExit(f"{path}: fill the `human` column with 1 (correct) or 0 (wrong) first")
    j = [int(r["judge"]) for r in rows]
    h = [int(r["human"]) for r in rows]
    n = len(rows)
    po = sum(a == b for a, b in zip(j, h)) / n
    pj, ph = sum(j) / n, sum(h) / n
    pe = pj * ph + (1 - pj) * (1 - ph)
    kappa = (po - pe) / (1 - pe) if pe < 1 else 1.0
    by_type = {}
    for r, a, b in zip(rows, j, h):
        by_type.setdefault(r["qtype"], []).append(a == b)
    return {"n": n, "agreement": round(po, 3), "kappa": round(kappa, 3),
            "judge_yes_rate": round(pj, 3), "human_yes_rate": round(ph, 3),
            "false_positives": sum(a == 1 and b == 0 for a, b in zip(j, h)),
            "false_negatives": sum(a == 0 and b == 1 for a, b in zip(j, h)),
            "by_type": {t: round(sum(v) / len(v), 3) for t, v in sorted(by_type.items())}}
