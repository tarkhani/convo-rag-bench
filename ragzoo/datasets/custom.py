"""Custom datasets: one JSONL file each in custom_datasets/, one conversation per line. `-d path/to/name.jsonl` checks
the file, copies it into custom_datasets/ and runs on it; after that `-d name` works too.

Format (one line per conversation; ids are optional, defaults shown):

  {"id": "conv-1",
   "sessions": [
     {"id": "S1", "date": "2024-05-01 10:00",
      "turns": [{"id": "S1:1", "speaker": "Ana", "text": "I moved to Lisbon last week."},
                {"speaker": "Ben", "text": "Nice! For work?"}]}],
   "questions": [
     {"id": "q1", "question": "Where did Ana move?", "answer": "Lisbon", "type": "single-hop", "evidence": ["S1:1"]},
     {"question": "What is Ben's job?", "answer": null, "type": "unanswerable"}]}

- sessions: in time order; "date" is optional (date-aware settings use it).
- turns: "speaker" and "text" are required. A turn's "id" defaults to "<session id>:<n>" (n from 1).
- questions: "question" is required. "answer": the gold answer, or null when the conversation does not answer it
  (scored as "should abstain"). "type": any label; results are broken down by it (default "general").
  "evidence": ids of the turns that hold the answer. Without it the retrieval metrics (recall@k ...) are skipped
  for that question; answer accuracy (--judge) still works.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

from ragzoo.datasets.base import Dataset
from ragzoo.schema import Question, Session, Turn
from ragzoo.util import ROOT, file_sha

CUSTOM_DATASETS_DIR = "custom_datasets"
LEGACY_CUSTOM_DATASETS_DIR = "my_datasets"   # the former name: files left there are still found


class FormatError(SystemExit):
    pass


def _parse(path: Path):
    """-> (corpora, questions, notes). Raises FormatError naming the line and field at the first problem."""
    corpora, questions, notes, qids = {}, [], [], set()
    no_ev = 0
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    for ln, raw in enumerate(lines, 1):
        if not raw.strip():
            continue
        where = f"{path.name} line {ln}"

        def bad(msg):
            raise FormatError(f"{where}: {msg}\n(the format is described in ragzoo/datasets/custom.py and docs/usage.md)")
        try:
            conv = json.loads(raw)
        except json.JSONDecodeError as e:
            bad(f"not valid JSON ({e.msg} at column {e.colno}). Each line must be one whole conversation.")
        if not isinstance(conv, dict):
            bad("each line must be a JSON object with \"sessions\" and \"questions\"")
        cid = str(conv.get("id") or f"conv-{ln}")
        if cid in corpora:
            bad(f"conversation id '{cid}' is used twice")
        sessions_in = conv.get("sessions")
        if not isinstance(sessions_in, list) or not sessions_in:
            bad("\"sessions\" must be a non-empty list")
        sessions, turn_ids = [], set()
        for si, s in enumerate(sessions_in, 1):
            if not isinstance(s, dict) or not isinstance(s.get("turns"), list) or not s["turns"]:
                bad(f"session {si}: needs a non-empty \"turns\" list")
            sid = str(s.get("id") or f"S{si}")
            date = s.get("date")
            turns = []
            for ti, t in enumerate(s["turns"], 1):
                if not isinstance(t, dict) or not str(t.get("text") or "").strip() or not t.get("speaker"):
                    bad(f"session {sid}, turn {ti}: needs \"speaker\" and non-empty \"text\"")
                tid = str(t.get("id") or f"{sid}:{ti}")
                if tid in turn_ids:
                    bad(f"turn id '{tid}' is used twice in conversation '{cid}'")
                turn_ids.add(tid)
                turns.append(Turn(tid, str(t["speaker"]), str(t["text"]), sid, t.get("time") or date))
            sessions.append(Session(sid, date, turns, s.get("title")))
        corpora[cid] = sessions
        qs = conv.get("questions") or []
        if not isinstance(qs, list):
            bad("\"questions\" must be a list")
        sess_of = {t.turn_id: s.session_id for s in sessions for t in s.turns}
        for qi, q in enumerate(qs, 1):
            if not isinstance(q, dict) or not str(q.get("question") or "").strip():
                bad(f"question {qi}: needs a non-empty \"question\"")
            raw_ev = q.get("evidence")
            if raw_ev is not None and not isinstance(raw_ev, list):
                bad(f"question {qi}: \"evidence\" must be a list of turn ids, e.g. [\"S1:2\"]")
            ev = [str(e) for e in (raw_ev or [])]
            unknown = [e for e in ev if e not in sess_of]
            if unknown:
                bad(f"question {qi}: evidence {unknown[:3]} are not turn ids of this conversation "
                    f"(ids look like {next(iter(sess_of))})")
            no_ev += not ev
            ans = q.get("answer")
            if ans is not None and not str(ans).strip():
                bad(f"question {qi}: \"answer\" is empty. Use null for a question the conversation does not answer.")
            qid = f"{cid}-{q.get('id') or f'q{qi}'}"
            if qid in qids:
                bad(f"question {qi}: id '{q.get('id')}' is used twice in conversation '{cid}'")
            qids.add(qid)
            questions.append(Question(
                qid=qid, corpus_id=cid, question=str(q["question"]),
                answer=None if ans is None else str(ans), qtype=str(q.get("type") or "general"), evidence=ev,
                evidence_sessions=sorted({sess_of[e] for e in ev}), answerable=ans is not None,
                now=q.get("date") or (sessions[-1].date if sessions else None)))
    if not corpora:
        raise FormatError(f"{path.name}: no conversations found")
    if not questions:
        raise FormatError(f"{path.name}: no questions found; add a \"questions\" list to at least one conversation")
    if no_ev:
        notes.append(f"{no_ev} of {len(questions)} questions have no \"evidence\": retrieval metrics skip them "
                     "(answer accuracy with --judge still counts them)")
    return corpora, questions, notes


def custom_dataset_files(root: Path) -> dict[str, Path]:
    """{dataset id: file} for every custom dataset. A file in custom_datasets/ wins over one with the same name in the
    legacy folder."""
    return {p.stem: p for folder in (LEGACY_CUSTOM_DATASETS_DIR, CUSTOM_DATASETS_DIR)
            for p in sorted((root / folder).glob("*.jsonl"))}


def entries() -> dict[str, dict]:
    """Registry entries for the custom datasets."""
    out = {}
    files = custom_dataset_files(ROOT)
    legacy = [p.name for p in files.values() if p.parent.name == LEGACY_CUSTOM_DATASETS_DIR]
    if legacy:
        print(f"note: {LEGACY_CUSTOM_DATASETS_DIR}/ is now {CUSTOM_DATASETS_DIR}/. Still reading {', '.join(legacy)} "
              f"from the old folder; move the files to {CUSTOM_DATASETS_DIR}/.", file=sys.stderr)
    for p in files.values():
        n = "?"
        if p.stat().st_size < 20 * 2**20:   # count only small files: the registry loads on every command
            try:
                n = len(_parse(p)[1])
            except SystemExit:
                n = "? (file has errors: run it with -d to see them)"
        out[p.stem] = {"id": p.stem, "name": f"custom dataset: {p.parent.name}/{p.name}", "adapter": "custom",
                       "path": str(p), "download_mb": round(p.stat().st_size / 2**20, 1), "questions": n,
                       "local_ok": True, "status": "active"}
    return out


def resolve_arg(x: str) -> str:
    """A -d value that is a path to a .jsonl file -> check it, copy it into custom_datasets/, return its dataset id."""
    p = Path(x)
    if p.suffix.lower() != ".jsonl" or not p.is_file():
        return x
    from ragzoo import registry
    builtin = {e["id"] for e in (registry.yaml_entries("datasets"))}
    if p.stem in builtin:   # checked before copying: a clash would hide the built-in dataset
        raise FormatError(f"{p.name}: '{p.stem}' is the name of a built-in dataset. Rename the file "
                          f"(e.g. {p.stem}-custom.jsonl) and run again.")
    _, qs, notes = _parse(p)
    folder = ROOT / CUSTOM_DATASETS_DIR
    folder.mkdir(exist_ok=True)
    dest = folder / p.name
    if p.resolve() != dest.resolve():
        if dest.exists() and file_sha(dest, 16) != file_sha(p, 16):
            print(f"note: {CUSTOM_DATASETS_DIR}/{p.name} is replaced by {p} "
                  f"(results of the old file keep their own data version)")
        shutil.copyfile(p, dest)
    registry._load.cache_clear()
    print(f"dataset '{p.stem}': {len({q.corpus_id for q in qs})} conversation(s), {len(qs)} question(s)"
          + "".join(f"\n  note: {n}" for n in notes))
    return p.stem


class Custom(Dataset):
    def files(self):
        return {}

    def is_prepared(self):
        return Path(self.entry["path"]).is_file()

    def prepare(self, allow_large: bool = False, log=print):
        if not self.is_prepared():
            raise SystemExit(f"dataset {self.id}: {self.entry['path']} is missing")

    def data_version(self) -> str:
        return file_sha(Path(self.entry["path"]), 8)

    def load(self):
        corpora, questions, _ = _parse(Path(self.entry["path"]))
        return corpora, questions
