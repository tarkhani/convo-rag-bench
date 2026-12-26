"""Look at a dataset: a self-contained HTML browser (reports/datasets/<id>.html) and a terminal printout."""
from __future__ import annotations

import html
import json

from ragzoo.datasets import adapter_for


def _load(cfg, dataset, allow_large=False):
    ad = adapter_for(dataset, cfg)
    ad.prepare(allow_large=allow_large)
    corpora, questions = ad.load()
    return ad, corpora, questions


def summary(cfg, dataset):
    ad, corpora, qs = _load(cfg, dataset)
    from collections import Counter
    n_sess = sum(len(s) for s in corpora.values())
    n_turns = sum(len(x.turns) for s in corpora.values() for x in s)
    words = sum(len(t.text.split()) for s in corpora.values() for x in s for t in x.turns)
    print(f"{dataset}: files in {ad.dir}")
    print(f"  {len(corpora)} conversations, {n_sess} sessions, {n_turns} turns, ~{words:,} words")
    print(f"  {len(qs)} questions: " + ", ".join(f"{k} {v}" for k, v in Counter(q.qtype for q in qs).most_common()))
    print(f"  conversation ids: {', '.join(list(corpora)[:12])}{' ...' if len(corpora) > 12 else ''}")


def print_question(cfg, dataset, qid=None, conv=None, n=1, qtype=None, context=2):
    ad, corpora, qs = _load(cfg, dataset)
    pick = [q for q in qs if (not qid or q.qid == qid) and (not conv or q.corpus_id == conv) and (not qtype or q.qtype == qtype)]
    if not pick:
        raise SystemExit("no question matches. Try:  zoo browse <dataset>  to see conversation ids and question types")
    for q in pick[:n]:
        print(f"\n[{q.qid}]  type={q.qtype}  conversation={q.corpus_id}  asked on {q.now or '?'}")
        print(f"Q: {q.question}")
        print(f"A: {q.answer if q.answerable else '(unanswerable: the right reply is to abstain)'}")
        gold = set(q.evidence)
        if not gold:
            print("   (no gold evidence turns for this question)")
            continue
        for sess in corpora[q.corpus_id]:
            idx = [i for i, t in enumerate(sess.turns) if t.turn_id in gold]
            if not idx:
                continue
            print(f"  --- session {sess.session_id}  {sess.date or ''}")
            show = sorted({j for i in idx for j in range(max(0, i - context), min(len(sess.turns), i + context + 1))})
            last = None
            for j in show:
                if last is not None and j != last + 1:
                    print("      ...")
                t = sess.turns[j]
                mark = ">>" if t.turn_id in gold else "  "
                print(f"  {mark} {t.turn_id:>8} {t.speaker}: {t.text[:300]}")
                last = j


def build_html(cfg, dataset, allow_large=False, max_convs=None):
    ad, corpora, qs = _load(cfg, dataset, allow_large)
    ids = list(corpora)[: max_convs] if max_convs else list(corpora)
    data = {
        "dataset": dataset,
        "convs": {cid: [{"id": s.session_id, "date": s.date, "title": s.title,
                         "turns": [[t.turn_id, t.speaker, t.text] for t in s.turns]} for s in corpora[cid]] for cid in ids},
        "questions": [{"qid": q.qid, "conv": q.corpus_id, "q": q.question, "a": q.answer, "type": q.qtype,
                       "ev": q.evidence, "now": q.now, "ans": q.answerable} for q in qs if q.corpus_id in set(ids)],
    }
    blob = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    page = PAGE.replace("__TITLE__", html.escape(dataset)).replace("__DATA__", blob)
    out = cfg["paths"]["reports"] / "datasets" / f"{dataset}.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    return out


PAGE = r"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>__TITLE__ · dataset viewer</title>
<style>
:root{color-scheme:light dark;--fg:#1d1d1f;--bg:#fff;--mut:#6e6e73;--line:#e5e5ea;--card:#f5f5f7;--hi:#fff3bf;--hib:#f0b400;--acc:#2563eb}
@media(prefers-color-scheme:dark){:root{--fg:#f5f5f7;--bg:#141416;--mut:#a1a1a6;--line:#2c2c30;--card:#1d1d20;--hi:#4a3b00;--hib:#d9a400;--acc:#60a5fa}}
*{box-sizing:border-box}body{margin:0;font:14px/1.45 system-ui,sans-serif;color:var(--fg);background:var(--bg);display:grid;grid-template-columns:380px 1fr;height:100vh}
aside{border-right:1px solid var(--line);display:flex;flex-direction:column;min-height:0}
header{padding:12px;border-bottom:1px solid var(--line)}h1{font-size:16px;margin:0 0 8px}
select,input{width:100%;margin:3px 0;padding:6px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--fg);font:inherit}
#qs{overflow:auto;flex:1}.q{padding:8px 12px;border-bottom:1px solid var(--line);cursor:pointer}.q:hover{background:var(--card)}
.q.sel{background:var(--card);box-shadow:inset 3px 0 var(--acc)}.tag{display:inline-block;font-size:11px;padding:1px 6px;border-radius:9px;background:var(--card);color:var(--mut);margin-right:4px}
main{overflow:auto;padding:0 20px 40px}#qbox{position:sticky;top:0;background:var(--bg);padding:12px 0;border-bottom:1px solid var(--line);z-index:1}
#qbox .ans{color:var(--mut)}.sess{margin-top:18px}.sess h3{font-size:13px;color:var(--mut);margin:0 0 6px;font-weight:600}
.t{display:grid;grid-template-columns:70px 110px 1fr;gap:8px;padding:3px 6px;border-radius:4px}.t .id{color:var(--mut);font-size:12px}
.t .sp{font-weight:600;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.t.ev{background:var(--hi);box-shadow:inset 3px 0 var(--hib)}
.muted{color:var(--mut)}#count{font-size:12px;color:var(--mut)}button{font:inherit;padding:4px 10px;border:1px solid var(--line);border-radius:6px;background:var(--card);color:var(--fg);cursor:pointer}
</style></head><body>
<aside><header><h1>__TITLE__</h1>
<select id="conv"></select><select id="type"></select><input id="search" placeholder="search questions or turns..."><div id="count"></div></header>
<div id="qs"></div></aside>
<main><div id="qbox"><span class="muted">Pick a question on the left. Gold evidence turns are highlighted.</span></div><div id="body"></div></main>
<script>
const D=__DATA__;const $=s=>document.querySelector(s);
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const convs=Object.keys(D.convs);const types=[...new Set(D.questions.map(q=>q.type))].sort();
$('#conv').innerHTML=convs.map(c=>`<option value="${esc(c)}">${esc(c)} · ${D.convs[c].length} sessions · ${D.questions.filter(q=>q.conv===c).length} q</option>`).join('');
$('#type').innerHTML='<option value="">all question types</option>'+types.map(t=>`<option value="${esc(t)}">${esc(t)}</option>`).join('');
let cur=null;
function renderConv(c,ev){ev=new Set(ev||[]);const term=$('#search').value.toLowerCase();
 $('#body').innerHTML=D.convs[c].map(s=>`<div class="sess"><h3>Session ${esc(s.id)} ${s.date?'· '+esc(s.date):''} ${s.title?'· '+esc(s.title):''} · ${s.turns.length} turns</h3>`+
 s.turns.map(t=>`<div class="t${ev.has(t[0])?' ev':''}" id="t-${esc(t[0])}"><span class="id">${esc(t[0])}</span><span class="sp">${esc(t[1])}</span><span>${term&&t[2].toLowerCase().includes(term)?'<mark>'+esc(t[2])+'</mark>':esc(t[2])}</span></div>`).join('')+'</div>').join('');}
function renderList(){const c=$('#conv').value,ty=$('#type').value,term=$('#search').value.toLowerCase();
 const qs=D.questions.filter(q=>q.conv===c&&(!ty||q.type===ty)&&(!term||q.q.toLowerCase().includes(term)||String(q.a).toLowerCase().includes(term)));
 $('#count').textContent=`${qs.length} questions shown`;
 $('#qs').innerHTML=qs.map(q=>`<div class="q" data-id="${esc(q.qid)}"><span class="tag">${esc(q.type)}</span><span class="tag">${q.ev.length} ev</span><div>${esc(q.q)}</div></div>`).join('');
 document.querySelectorAll('.q').forEach(el=>el.onclick=()=>pick(el.dataset.id));}
function pick(id){const q=D.questions.find(x=>x.qid===id);cur=q;document.querySelectorAll('.q').forEach(e=>e.classList.toggle('sel',e.dataset.id===id));
 renderConv(q.conv,q.ev);
 $('#qbox').innerHTML=`<div><span class="tag">${esc(q.type)}</span><span class="tag">${esc(q.qid)}</span>${q.now?'<span class="tag">asked '+esc(q.now)+'</span>':''}</div><div style="font-size:16px;margin:6px 0"><b>${esc(q.q)}</b></div><div class="ans">Answer: ${q.ans?esc(q.a):'<i>unanswerable (should abstain)</i>'}</div><div style="margin-top:6px">${q.ev.length?q.ev.map(e=>`<button class="evb" data-ev="${esc(e)}">${esc(e)}</button>`).join(' '):'<span class="muted">no gold evidence turns</span>'}</div>`;
 document.querySelectorAll('.evb').forEach(b=>b.onclick=()=>go(b.dataset.ev));
 if(q.ev.length)go(q.ev[0]);}
function go(id){const el=document.getElementById('t-'+id);if(el)el.scrollIntoView({block:'center',behavior:'smooth'});}
$('#conv').onchange=()=>{renderList();renderConv($('#conv').value);$('#qbox').innerHTML='<span class="muted">Pick a question on the left. Gold evidence turns are highlighted.</span>';};
$('#type').onchange=renderList;$('#search').oninput=()=>{renderList();if(cur&&cur.conv===$('#conv').value)renderConv(cur.conv,cur.ev);else renderConv($('#conv').value);};
renderList();renderConv(convs[0]);
</script></body></html>"""
