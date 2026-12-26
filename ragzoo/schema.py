"""Common data model every dataset adapter converts into, and every stage works on."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional


@dataclass
class Turn:
    turn_id: str            # globally unique within a corpus, e.g. "D3:12"
    speaker: str
    text: str
    session_id: str
    time: Optional[str] = None   # ISO-ish timestamp or the session date string


@dataclass
class Session:
    session_id: str
    date: Optional[str]
    turns: list[Turn]
    title: Optional[str] = None


@dataclass
class Question:
    qid: str
    corpus_id: str          # which haystack (list of sessions) this question is asked against
    question: str
    answer: Optional[str]   # None for unanswerable questions
    qtype: str
    evidence: list[str] = field(default_factory=list)   # gold turn ids
    evidence_sessions: list[str] = field(default_factory=list)
    answerable: bool = True
    now: Optional[str] = None   # date the question is asked


@dataclass
class Unit:
    """One retrievable chunk."""
    unit_id: str
    unit_type: str
    text: str
    turn_ids: list[str]
    session_id: str
    speakers: list[str]
    t_start: Optional[str] = None
    header: str = ""
    context: str = ""   # --context note, prepended for search

    @property
    def index_text(self) -> str:
        head = "\n".join(x for x in (self.header, getattr(self, "context", "")) if x)
        return f"{head}\n{self.text}" if head else self.text

    def to_dict(self):
        return asdict(self)
