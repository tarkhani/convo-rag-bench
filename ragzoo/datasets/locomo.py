"""LoCoMo (Maharana et al., ACL 2024): 10 conversations, up to 35 sessions each, 1,986 QA with evidence dia_ids.
Category ids follow the released code: 1 multi-hop, 2 temporal, 3 open-domain, 4 single-hop, 5 adversarial (unanswerable)."""
from __future__ import annotations

import json
import re

from ragzoo.datasets.base import Dataset
from ragzoo.schema import Question, Session, Turn

CATS = {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop", 5: "adversarial"}


def _evidence_id(raw: str) -> str | None:
    """Normalise one evidence id from the released file: 'D30:05' -> 'D30:5', 'D:11:26' -> 'D11:26'.
    Returns None for fragments that are not an id (a lone 'D')."""
    m = re.fullmatch(r"D:?(\d+):0*(\d+)(?::\d+)?", raw.strip())
    return f"D{int(m.group(1))}:{int(m.group(2))}" if m else None


class LoCoMo(Dataset):
    def load(self):
        data = json.loads((self.dir / "locomo10.json").read_text(encoding="utf-8"))
        corpora, questions = {}, []
        self.dropped_evidence = {}   # qid -> evidence ids that are not turns of the conversation
        for conv in data:
            cid = conv["sample_id"]
            c = conv["conversation"]
            nums = sorted(int(m.group(1)) for k in c if (m := re.fullmatch(r"session_(\d+)", k)))
            sessions = []
            for n in nums:
                sid = f"S{n}"
                date = c.get(f"session_{n}_date_time")
                turns = []
                for t in c[f"session_{n}"]:
                    text = t.get("text", "")
                    if t.get("blip_caption"):
                        text += f" [shares a photo: {t['blip_caption']}]"
                    turns.append(Turn(t["dia_id"], t["speaker"], text, sid, date))
                sessions.append(Session(sid, date, turns))
            corpora[cid] = sessions
            ids = {t.turn_id for ss in sessions for t in ss.turns}
            for i, qa in enumerate(conv["qa"]):
                cat = qa.get("category")
                ev = []
                for e in qa.get("evidence", []):   # some entries are "D1:3; D1:5", "D9:1 D4:4", "D30:05", "D:11:26"
                    ev += [x for x in (_evidence_id(p) for p in re.split(r"[;,\s]+", str(e))) if x]
                missing = [x for x in ev if x not in ids]   # 2 ids in the release point past the end of a session
                if missing:
                    self.dropped_evidence[f"{cid}-q{i}"] = missing
                    ev = [x for x in ev if x in ids]
                answerable = cat != 5
                questions.append(Question(
                    qid=f"{cid}-q{i}", corpus_id=cid, question=qa["question"],
                    answer=str(qa["answer"]) if answerable and "answer" in qa else None,
                    qtype=CATS.get(cat, str(cat)), evidence=ev,
                    evidence_sessions=sorted({f"S{e.split(':')[0][1:]}" for e in ev if e.startswith("D")}),
                    answerable=answerable,
                    now=sessions[-1].date if sessions else None))
        return corpora, questions
