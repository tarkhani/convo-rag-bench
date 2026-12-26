"""Contextual retrieval (opt-in, --context): an LLM writes a short note for EVERY CHUNK of the chunking you chose
(--chunk), situating it in its conversation, and the note is put in front of the chunk before indexing.

Notes are built only when a run asks for them (or with `zoo context build`), saved in data/context/<dataset>/ as they
are written, and reused. A note set is identified by dataset version + chunking + model + prompt, so every --chunk
setting gets its own set. --context-llm picks the model (any name from `zoo list models`, an Ollama tag or a HF id);
--on decides where it runs.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from ragzoo.util import post_json, sha

PROMPT_VERSION = "v1"

CHUNK = """<document>
{doc}
</document>
Here is the chunk we want to situate within the whole document:
<chunk>
{part}
</chunk>
Give a short succinct context (one or two sentences, under 60 words) to situate this chunk within the overall document
for the purposes of improving search retrieval of the chunk. Mention who is talking, when, and what the chunk is about.
Answer only with the succinct context and nothing else."""

def parse_context(text: str | None) -> dict:
    """'on' (or 'chunk') -> note per chunk; 'off' / 'none' -> no notes."""
    t = (text or "on").strip().lower()
    if t in ("off", "none", "no"):
        return {"type": "none"}
    if t not in ("on", "chunk", "yes"):
        raise SystemExit(f"--context takes on or off, got '{text}'. One note is written per chunk of your --chunk.")
    return {"type": "chunk", "prompt": PROMPT_VERSION}


def label(conf: dict) -> str:
    from ragzoo.models import llm_short
    return llm_short(conf.get("model", "?"))


def _text(turns) -> str:
    return "\n".join(f"{t.speaker}: {t.text}" for t in turns)


def _clip(words_text: str, max_words: int) -> str:
    w = words_text.split()
    return words_text if len(w) <= max_words else " ".join(w[:max_words]) + " ..."


class ContextNotes:
    """Note store for one dataset + context config: data/context/<dataset>/<key>/notes.json (resumable)."""

    def __init__(self, cfg, dataset: str, data_version: str, conf: dict, segmenter: dict | None = None):
        from ragzoo.spec import legacy_view
        self.cfg, self.conf = cfg, dict(conf)
        key = {"dataset": dataset, "data": data_version, "level": conf["type"], "turns": conf.get("turns"),
               "model": conf["model"], "prompt": conf.get("prompt", PROMPT_VERSION)}
        if True:
            seg = {k: v for k, v in legacy_view({"segmenter": segmenter})["segmenter"].items() if k != "header"}
            key["segmenter"] = seg   # the metadata header doesn't change chunk text, so strategies share notes
        self.dir = cfg["paths"]["data"] / "context" / dataset / sha(key, 12)
        self.path = self.dir / "notes.json"
        self.notes = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}
        self.key = key

    def save(self):
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "meta.json").write_text(json.dumps({**self.key, "notes": len(self.notes)}, indent=1))
        tmp = self.path.with_suffix(".part")
        tmp.write_text(json.dumps(self.notes, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.path)

    def scopes(self, cid, sessions, units):
        """[(scope id, prompt)] for one corpus: one per chunk."""
        max_doc = int(self.conf.get("max_doc_words", 3000))
        by_sess = {s.session_id: s for s in sessions}
        out = []
        for u in units:
            s = by_sess[u.session_id]
            doc = _text(s.turns)
            if len(doc.split()) > max_doc:   # long meeting: keep a window around the chunk
                pos = {t.turn_id: i for i, t in enumerate(s.turns)}
                i = pos.get(u.turn_ids[0], 0)
                lo, hi = max(0, i - 60), min(len(s.turns), i + 60)
                doc = _clip(_text(s.turns[lo:hi]), max_doc)
            when = f"(conversation date: {s.date})\n" if s.date else ""
            out.append((f"{cid}|{u.unit_id}", CHUNK.format(doc=when + doc, part=u.text)))
        return out

    def scope_of(self, cid, unit, sessions_by_id=None):
        return f"{cid}|{unit.unit_id}"

    def build(self, todo, log=None):
        """Write the missing notes with the chosen model (where: --on). Saves as it goes, so it can resume."""
        if log is None:
            from ragzoo.runner import stamp as log
        todo = [(k, p) for k, p in todo if k not in self.notes]
        if not todo:
            return 0
        from ragzoo.config import backend_settings
        from ragzoo.models import llm_name_for
        from ragzoo.stages.generators import ResponseCache
        b = backend_settings(self.cfg)
        model = llm_name_for(self.conf["model"], b["name"])
        cache = ResponseCache(self.cfg["paths"]["cache"] / "responses.sqlite")
        log(f"[context] writing {len(todo)} chunk notes with {model} on {b['name']} ({b['base_url']}) "
            f"-> {self.dir}")
        t0, done = time.time(), 0
        for k, prompt in todo:
            body = {"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0, "max_tokens": 120}
            ck = sha({"url": b["base_url"], **body}, 32)
            hit = cache.get(ck)
            if hit is None:
                data = post_json(b["base_url"].rstrip("/") + "/chat/completions", body, b.get("api_key"),
                                 self.cfg["run"].get("timeout_s", 120))
                hit = {"text": data["choices"][0]["message"]["content"].strip()}
                cache.put(ck, hit)
            self.notes[k] = " ".join(hit["text"].split())
            done += 1
            if done % 20 == 0 or done == len(todo):
                self.save()
                rate = (time.time() - t0) / done
                log(f"[context] {done}/{len(todo)} notes, {rate:.1f}s each, ~{rate * (len(todo) - done) / 60:.0f} min left")
        self.save()
        return done

    def apply(self, cid, units, sessions):
        by_id = {s.session_id: s for s in sessions}
        for u in units:
            u.context = self.notes.get(self.scope_of(cid, u, by_id), "")
        return units


def list_sets(cfg):
    root = cfg["paths"]["data"] / "context"
    out = []
    for meta in sorted(root.glob("*/*/meta.json")) if root.exists() else []:
        m = json.loads(meta.read_text())
        out.append((meta.parent, m))
    return out


def merge_from(src: Path, dst: Path) -> int:
    """Merge note sets built elsewhere (Kaggle) into local storage. Returns notes added."""
    added = 0
    for p in src.glob("*/*/notes.json"):
        rel = p.parent.relative_to(src)
        d = dst / rel
        d.mkdir(parents=True, exist_ok=True)
        have = json.loads((d / "notes.json").read_text(encoding="utf-8")) if (d / "notes.json").exists() else {}
        new = json.loads(p.read_text(encoding="utf-8"))
        added += len(set(new) - set(have))
        (d / "notes.json").write_text(json.dumps({**new, **have}, ensure_ascii=False), encoding="utf-8")
        if (p.parent / "meta.json").exists():
            m = json.loads((p.parent / "meta.json").read_text())
            m["notes"] = len({**new, **have})
            (d / "meta.json").write_text(json.dumps(m, indent=1))
    return added
