"""Relative-date normalisation, rule-based: "yesterday" in a session dated 8 May 2023 becomes
"yesterday [7 May 2023]", so BM25, embeddings and small answer models all see the absolute date."""
from __future__ import annotations

import re
from datetime import date, timedelta

MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"]
DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


def parse_date(s: str | None) -> date | None:
    if not s:
        return None
    t = s.lower()
    m = re.search(r"(\d{4})[/-](\d{1,2})[/-](\d{1,2})", t)
    if m:
        return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    m = re.search(r"(\d{1,2})\s+(" + "|".join(MONTHS) + r"),?\s+(\d{4})", t)
    if m:
        return date(int(m.group(3)), MONTHS.index(m.group(2)) + 1, int(m.group(1)))
    m = re.search(r"(" + "|".join(MONTHS) + r")\s+(\d{1,2}),?\s+(\d{4})", t)
    if m:
        return date(int(m.group(3)), MONTHS.index(m.group(1)) + 1, int(m.group(2)))
    return None


def fmt(d: date) -> str:
    return f"{d.day} {MONTHS[d.month - 1].capitalize()} {d.year}"


def _month(d: date, delta: int) -> str:
    y, m = divmod(d.month - 1 + delta, 12)
    return f"{MONTHS[m].capitalize()} {d.year + y}"


NUM = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
       "nine": 9, "ten": 10, "a few": 3, "a couple of": 2, "couple of": 2, "few": 3}


def normalize(text: str, session_date: str | None) -> str:
    d = parse_date(session_date)
    if not d:
        return text
    week_before = d - timedelta(days=7)
    rules = [
        (r"\byesterday\b", lambda m: fmt(d - timedelta(days=1))),
        (r"\b(today|tonight|this morning|this afternoon|this evening)\b", lambda m: fmt(d)),
        (r"\btomorrow\b", lambda m: fmt(d + timedelta(days=1))),
        (r"\blast weekend\b", lambda m: f"weekend before {fmt(d)}"),
        (r"\b(this|next) weekend\b", lambda m: f"weekend after {fmt(d)}" if m.group(1) == "next" else f"weekend of {fmt(d)}"),
        (r"\blast week\b", lambda m: f"week of {fmt(week_before)}"),
        (r"\bnext week\b", lambda m: f"week of {fmt(d + timedelta(days=7))}"),
        (r"\blast month\b", lambda m: _month(d, -1)),
        (r"\bnext month\b", lambda m: _month(d, 1)),
        (r"\bthis month\b", lambda m: _month(d, 0)),
        (r"\blast year\b", lambda m: str(d.year - 1)),
        (r"\bnext year\b", lambda m: str(d.year + 1)),
        (r"\bthis year\b", lambda m: str(d.year)),
        (r"\b(last|this past) (" + "|".join(DAYS) + r")\b",
         lambda m: fmt(d - timedelta(days=((d.weekday() - DAYS.index(m.group(2).lower())) % 7) or 7))),
        (r"\b(a couple of|couple of|a few|few|\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten) (day|week|month|year)s? ago\b",
         lambda m: _ago(d, m.group(1), m.group(2))),
    ]
    out = text
    for pat, fn in rules:
        out = re.sub(pat, lambda m, fn=fn: f"{m.group(0)} [{fn(m)}]", out, flags=re.IGNORECASE)
    return out


def _ago(d: date, n: str, unit: str) -> str:
    k = int(n) if n.isdigit() else NUM.get(n.lower(), 1)
    if unit == "day":
        return fmt(d - timedelta(days=k))
    if unit == "week":
        return f"around {fmt(d - timedelta(days=7 * k))}"
    if unit == "month":
        return f"around {_month(d, -k)}"
    return f"around {d.year - k}"
