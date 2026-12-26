"""LongMemEval (Wu et al., ICLR 2025). Each question has its own haystack of timestamped chat sessions.
Gold evidence = turns flagged has_answer inside answer_session_ids. Question ids ending in _abs are abstention."""
from __future__ import annotations

import json

from ragzoo.datasets.base import Dataset
from ragzoo.schema import Question, Session, Turn


class LongMemEval(Dataset):
    def load(self):
        (name,) = self.files()
        data = json.loads((self.dir / name).read_text(encoding="utf-8"))
        corpora, questions = {}, []
        for q in data:
            qid = q["question_id"]
            sessions, ev = [], []
            for sid, date, sess in zip(q["haystack_session_ids"], q["haystack_dates"], q["haystack_sessions"]):
                turns = []
                for j, t in enumerate(sess):
                    tid = f"{sid}:{j}"
                    turns.append(Turn(tid, t["role"], t["content"], sid, date))
                    if t.get("has_answer"):
                        ev.append(tid)
                sessions.append(Session(sid, date, turns))
            corpora[qid] = sessions
            abstain = qid.endswith("_abs")
            questions.append(Question(
                qid=qid, corpus_id=qid, question=q["question"],
                answer=None if abstain else str(q["answer"]),
                qtype="abstention" if abstain else q["question_type"],
                evidence=ev, evidence_sessions=list(q.get("answer_session_ids", [])),
                answerable=not abstain, now=q.get("question_date")))
        return corpora, questions
