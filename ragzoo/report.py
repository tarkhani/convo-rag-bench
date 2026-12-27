"""Static reports from result records: reports/leaderboard.{md,csv,html}. No server needed.

Runs are only ranked against runs that answered the SAME questions (same dataset, question set, primary metric and
judge). Inside a table every row is compared with the leader on the shared questions (paired bootstrap), so a lead
that is within noise says so. Records of an older scoring version (no key_version) are listed apart, unranked.
"""
from __future__ import annotations

import csv
import html
import json
import random

from ragzoo.metrics import METRIC_LABELS
from ragzoo.spec import display_name
from ragzoo.stages.segmenters import describe as seg_describe

COLS = ["accuracy", "accuracy_answerable", "accuracy_unanswerable", "recall@1", "recall@5", "recall@10", "recall@20",
        "hit@10", "recall@1000tok", "mrr", "ndcg@10", "session_recall@10", "recall@k", "context_tokens", "f1", "em",
        "abstain_correct"]

# Older records use these wordings for why a run is not leaderboard-valid.
REASON_LABELS = {"dirty git tree": "uncommitted changes", "not a git checkout": "no commit recorded"}


def _fmt(v):
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v + 1e-9:.3f}" if v <= 1.0 else f"{v:.0f}"
    return str(v)


def _name(r):
    n = display_name(r.get("name", r["tag"]), r["tag"], r.get("stages"))
    g = (r.get("stages") or {}).get("generator") or {}
    if g.get("type") == "llm" and not g.get("model") and (r.get("backend") or {}).get("llm"):
        from ragzoo.models import llm_short
        n += f" llm={llm_short(r['backend']['llm'])}"   # older runs: the LLM came from the backend, not the settings
    if r.get("judge"):
        from ragzoo.models import llm_short
        n += f" judge={llm_short(r['judge'].split(':', 1)[-1])}"
    if r.get("qtypes"):
        n += f" [type={','.join(r['qtypes'])}]"
    if r.get("convs"):
        n += f" [conv={','.join(r['convs'])}]"
    return n


def _items(cfg, run_id) -> dict:
    p = cfg["paths"]["logs"] / run_id / "items.jsonl"
    if not p.exists():
        return {}
    out = {}
    with open(p, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                it = json.loads(line)
                out[it["qid"]] = it
    return out


def paired(a: dict, b: dict, metric: str, n: int = 2000, seed: int = 0):
    """Mean of (a - b) on the questions both scored, with a paired bootstrap 95% interval. None if < 2 shared."""
    qs = sorted(q for q in set(a) & set(b) if metric in a[q]["metrics"] and metric in b[q]["metrics"])
    if len(qs) < 2:
        return None
    d = [a[q]["metrics"][metric] - b[q]["metrics"][metric] for q in qs]
    rng = random.Random(seed)
    boots = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(n))
    return {"diff": sum(d) / len(d), "lo": boots[int(0.025 * n)], "hi": boots[int(0.975 * n) - 1], "n": len(qs)}


def _row(r):
    ci = r.get("ci95")
    return {"dataset": r["dataset"], "strategy": _name(r), "chunking": seg_describe(r["stages"].get("segmenter", {})),
            "tag": r["tag"], "n": r["n_questions"], "primary": r["primary_metric"],
            "score": r["metrics"].get(r["primary_metric"]), "ci95": f"{ci[0]:.3f}-{ci[1]:.3f}" if ci else "",
            "vs_leader": "", **{METRIC_LABELS.get(c, c): r["metrics"].get(c) for c in COLS},
            "p95_ms": (r.get("latency_ms") or {}).get("p95"), "target": (r.get("compute") or {}).get("where", "local"),
            "valid": "yes" if r["validity"]["leaderboard_valid"] else "no",
            "validity_notes": "; ".join(REASON_LABELS.get(x, x) for x in r["validity"]["reasons"]),
            "run_id": r["run_id"]}


def groups(records):
    """{group key: [records]} for current records; legacy records separately."""
    cur, legacy = {}, []
    for r in records:
        if not r.get("key_version"):
            legacy.append(r)
            continue
        key = (r["dataset"], r.get("qset") or f"n={r['n_questions']}", r["primary_metric"], r.get("judge_key") or "")
        cur.setdefault(key, []).append(r)
    return cur, legacy


def tables(cfg, records):
    """[(title, rows)] ready to print: one ranked table per group, then legacy."""
    cur, legacy = groups(records)
    out = []
    for (ds, qset, prim, jk), rs in sorted(cur.items(), key=lambda kv: (kv[0][0], -len(kv[1]))):
        rs = sorted(rs, key=lambda r: -(r["metrics"].get(prim) or 0))
        rows = [_row(r) for r in rs]
        if len(rs) > 1:
            lead = _items(cfg, rs[0]["run_id"])
            for row, r in zip(rows[1:], rs[1:]):
                pr = paired(_items(cfg, r["run_id"]), lead, prim)
                if pr:
                    tie = pr["lo"] <= 0 <= pr["hi"]
                    row["vs_leader"] = f"{pr['diff']:+.3f} [{pr['lo']:+.3f},{pr['hi']:+.3f}]" + (" tie" if tie else "")
            rows[0]["vs_leader"] = "leader"
        judge = f", judge {jk}" if jk else ""
        out.append((f"{ds}: {rs[0]['n_questions']} questions (set {qset}), ranked by {prim}{judge}", rows))
    if legacy:
        rows = [_row(r) for r in sorted(legacy, key=lambda r: (r["dataset"], r["run_id"]))]
        for row in rows:
            row.update(valid="no", validity_notes="older scoring version")
        out.append(("Runs with an older scoring version: not ranked; re-run to compare.", rows))
    return out


def _cols(rows):
    keep = [c for c in rows[0] if any(r[c] not in (None, "") for r in rows)]
    return keep


def build(cfg, records) -> list:
    d = cfg["paths"]["reports"]
    d.mkdir(parents=True, exist_ok=True)
    tbs = tables(cfg, records)
    if not tbs:
        return []
    all_rows = [{"table": t, **r} for t, rows in tbs for r in rows]
    cols = ["table"] + [c for c in all_rows[0] if c != "table"]
    with open(d / "leaderboard.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(all_rows)
    intro = ("Runs are ranked only against runs on the same questions with the same metric and judge. `vs_leader` is "
             "the paired difference to the top row on those questions with a 95% bootstrap interval; `tie` means the "
             "interval includes 0. Retrieval metrics are turn-level. `valid` means the full question set was run "
             "from a committed checkout; `validity_notes` says what was missing.")
    md = ["# convo-rag-bench leaderboard", "", intro, ""]
    for title, rows in tbs:
        c = _cols(rows)
        md += [f"## {title}", "", "| " + " | ".join(c) + " |", "|" + "---|" * len(c)]
        md += ["| " + " | ".join(_fmt(r[k]) for k in c) + " |" for r in rows]
        md.append("")
    (d / "leaderboard.md").write_text("\n".join(md), encoding="utf-8")

    parts = []
    for title, rows in tbs:
        c = _cols(rows)
        best = {k: max((r[k] for r in rows if isinstance(r.get(k), (int, float))), default=None)
                for k in (METRIC_LABELS.get(c, c) for c in COLS) if k != "context_words"}
        th = "".join(f"<th>{html.escape(k)}</th>" for k in c)
        body = []
        for r in rows:
            tds = []
            for k in c:
                v = r[k]
                hi = k in best and best[k] is not None and v == best[k] and len(rows) > 1
                cls = ' class="best"' if hi else ""
                tds.append(f"<td{cls}>{html.escape(_fmt(v))}</td>")
            body.append("<tr>" + "".join(tds) + "</tr>")
        parts.append(f"<h2>{html.escape(title)}</h2><table><thead><tr>{th}</tr></thead><tbody>{''.join(body)}</tbody></table>")
    page = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>convo-rag-bench leaderboard</title>
<style>
:root{{color-scheme:light dark;--fg:#1d1d1f;--bg:#fff;--mut:#6e6e73;--line:#e5e5ea;--hi:#e8f0fe}}
@media(prefers-color-scheme:dark){{:root{{--fg:#f5f5f7;--bg:#141416;--mut:#a1a1a6;--line:#2c2c30;--hi:#1f3a5f}}}}
body{{font:14px/1.45 system-ui,sans-serif;color:var(--fg);background:var(--bg);margin:2rem}}
h1{{font-size:1.4rem}} h2{{font-size:1.05rem;margin-top:2rem}} p{{color:var(--mut);max-width:60rem}}
table{{border-collapse:collapse;font-variant-numeric:tabular-nums}}
th,td{{padding:.35rem .6rem;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}}
th{{position:sticky;top:0;background:var(--bg);font-weight:600}}
td:nth-child(-n+4),th:nth-child(-n+4){{text-align:left}} td.best{{background:var(--hi);font-weight:600}}
</style></head><body><h1>convo-rag-bench leaderboard</h1><p>{html.escape(intro)} Highlighted = best in its table.</p>
{''.join(parts)}</body></html>"""
    (d / "leaderboard.html").write_text(page, encoding="utf-8")
    return [d / "leaderboard.md", d / "leaderboard.csv", d / "leaderboard.html"]
