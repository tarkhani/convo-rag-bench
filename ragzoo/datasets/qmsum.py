"""QMSum (Zhong et al., NAACL 2021): query-based summarisation over AMI, ICSI and parliament meetings.
Each meeting is one corpus (single session). Specific queries carry gold turn spans; general ones do not
(they are scored on answers only, and excluded from retrieval metrics)."""
from __future__ import annotations

import json

from ragzoo.datasets.base import Dataset
from ragzoo.schema import Question, Session, Turn


class QMSum(Dataset):
    def load(self):
        (name,) = self.files()
        corpora, questions = {}, []
        with open(self.dir / name, encoding="utf-8") as f:
            for m, line in enumerate(f):
                meet = json.loads(line)
                cid = f"{self.params['split']}-m{m}"
                turns = [Turn(f"T{i}", t["speaker"], t["content"], "S1") for i, t in enumerate(meet["meeting_transcripts"])]
                corpora[cid] = [Session("S1", None, turns, title=cid)]
                for i, q in enumerate(meet.get("general_query_list", [])):
                    questions.append(Question(f"{cid}-g{i}", cid, q["query"], q["answer"], "general"))
                for i, q in enumerate(meet.get("specific_query_list", [])):
                    ev = []
                    for a, b in q.get("relevant_text_span", []):
                        ev += [f"T{j}" for j in range(int(a), int(b) + 1) if j < len(turns)]
                    questions.append(Question(f"{cid}-s{i}", cid, q["query"], q["answer"], "specific",
                                              evidence=ev, evidence_sessions=["S1"] if ev else []))
        return corpora, questions
