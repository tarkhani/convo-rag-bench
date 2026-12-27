"""Segmenters (chunkers): sessions -> retrievable units."""
from __future__ import annotations

from ragzoo.schema import Session, Unit
from ragzoo.util import count_words


def _check(ok: bool, msg: str):
    """Bad chunker settings stop with a readable message (not a bare AssertionError)."""
    if not ok:
        raise SystemExit(f"--chunk: {msg}")


def _header(sess: Session, speakers, enabled: bool) -> str:
    if not enabled:
        return ""
    bits = [f"session {sess.session_id}"]
    if sess.title:
        bits.append(sess.title)
    if sess.date:
        bits.append(sess.date)
    if speakers:
        bits.append("speakers: " + ", ".join(sorted(set(speakers))))
    return "[" + " | ".join(bits) + "]"


def _unit(sess, turns, kind, i, header, dates=False):
    spk = [t.speaker for t in turns]
    if dates:
        from ragzoo.stages.dates import normalize
        body = "\n".join(f"{t.speaker}: {normalize(t.text, sess.date)}" for t in turns)
    else:
        body = "\n".join(f"{t.speaker}: {t.text}" for t in turns)
    return Unit(
        unit_id=f"{sess.session_id}#{kind}{i}",
        unit_type=kind,
        text=body,
        turn_ids=[t.turn_id for t in turns],
        session_id=sess.session_id,
        speakers=sorted(set(spk)),
        t_start=sess.date,
        header=_header(sess, spk, header),
    )


class TurnPackSegmenter:
    """turn_pack: packs whole consecutive turns into a chunk until it holds about `chunk_size` words,
    then starts the next chunk `overlap` words back. A turn is never split, so a chunk can hold many turns
    (or one very long turn). Old name: fixed_tokens."""

    def __init__(self, chunk_size: int = 256, overlap: int = 32, header: bool = True, cross_session: bool = False,
                 normalize_dates: bool = False):
        _check(chunk_size > 0, f"chunk_size must be > 0 (got {chunk_size})")
        _check(0 <= overlap < chunk_size, f"overlap must be >= 0 and smaller than chunk_size (got {overlap})")
        self.size, self.overlap, self.header, self.dates = chunk_size, overlap, header, normalize_dates

    def split(self, sessions: list[Session]) -> list[Unit]:
        units = []
        for sess in sessions:
            turns = sess.turns
            lens = [count_words(f"{t.speaker}: {t.text}") for t in turns]
            i, k = 0, 0
            while i < len(turns):
                j, total = i, 0
                while j < len(turns) and (total + lens[j] <= self.size or j == i):
                    total += lens[j]
                    j += 1
                units.append(_unit(sess, turns[i:j], "chunk", k, self.header, self.dates))
                k += 1
                if j >= len(turns):
                    break
                # step back to keep ~overlap words, but always move forward
                back, nxt = 0, j
                while nxt - 1 > i and back + lens[nxt - 1] <= self.overlap:
                    nxt -= 1
                    back += lens[nxt]
                i = max(nxt, i + 1)
        return units


class SingleTurnSegmenter:
    """single_turn: one chunk per speaker turn. With min_tokens > 0, short turns ("ok", "yes!") are merged
    forward until the chunk has at least that many words. Old name: turns."""

    def __init__(self, min_tokens: int = 0, header: bool = True, normalize_dates: bool = False):
        self.min_tokens, self.header, self.dates = min_tokens, header, normalize_dates

    def split(self, sessions):
        units = []
        for sess in sessions:
            buf, k = [], 0
            for t in sess.turns:
                buf.append(t)
                if sum(count_words(x.text) for x in buf) >= self.min_tokens:
                    units.append(_unit(sess, buf, "turn", k, self.header, self.dates))
                    buf, k = [], k + 1
            if buf:
                units.append(_unit(sess, buf, "turn", k, self.header, self.dates))
        return units


class TurnWindowSegmenter:
    """turn_window: groups of `turns` consecutive turns, moving `stride` turns each step
    (stride defaults to `turns`, so groups do not overlap; stride < turns makes them overlap).

    Size mode:
      strict (default, max_words = min_words = 0): exactly `turns` turns per chunk, however many words that is.
      max_words > 0: stop adding turns before the chunk would pass max_words (a chunk always keeps >= 1 turn).
      min_words > 0: if `turns` turns are still shorter than min_words, keep adding turns until it is reached
                     (but never past max_words, if that is set too)."""

    def __init__(self, turns: int = 6, stride: int | None = None, max_words: int = 0, min_words: int = 0,
                 header: bool = True, normalize_dates: bool = False):
        stride = turns if stride is None else min(stride, turns)   # a step bigger than the group would skip turns
        _check(turns > 0, f"turns must be > 0 (got {turns})")
        _check(stride > 0, f"stride must be > 0 (got {stride})")
        _check(max_words >= 0 and min_words >= 0, "max_words and min_words must be >= 0")
        _check(not (max_words and min_words and min_words > max_words), "min_words must be <= max_words")
        self.n, self.stride, self.header, self.dates = turns, stride, header, normalize_dates
        self.max, self.min = max_words, min_words

    def split(self, sessions):
        return [u for sess in sessions for u in (self._sized(sess) if (self.max or self.min) else self._strict(sess))]

    def _strict(self, sess):
        units, ts, k = [], sess.turns, 0
        for i in range(0, max(len(ts) - self.n, 0) + 1, self.stride):
            units.append(_unit(sess, ts[i:i + self.n], "window", k, self.header, self.dates))
            k += 1
        last = (max(len(ts) - self.n, 0) // self.stride) * self.stride + self.n
        if last < len(ts):
            units.append(_unit(sess, ts[-self.n:], "window", k, self.header, self.dates))
        return units

    def _sized(self, sess):
        ts = sess.turns
        lens = [count_words(f"{t.speaker}: {t.text}") for t in ts]
        units, i, k = [], 0, 0
        while i < len(ts):
            j, total = i, 0
            while j < len(ts):
                want = (j - i) < self.n or (self.min and total < self.min)
                fits = not self.max or total + lens[j] <= self.max or j == i
                if not (want and fits):
                    break
                total += lens[j]
                j += 1
            units.append(_unit(sess, ts[i:j], "window", k, self.header, self.dates))
            k += 1
            if j >= len(ts):
                break
            i = max(i + 1, min(i + self.stride, j))   # never skip a turn, always move forward
        return units


class FixedWordsSegmenter:
    """fixed_words: strict cut, the session text every `chunk_size` words with `overlap`, ignoring turn
    boundaries, so a chunk can start or end mid-turn. A chunk is credited (for recall) with the turns it mostly
    holds: half a turn or more, or half a chunk's worth of a very long turn; a few words of a turn do not count."""

    def __init__(self, chunk_size: int = 256, overlap: int = 32, header: bool = True, normalize_dates: bool = False):
        _check(chunk_size > 0, f"chunk_size must be > 0 (got {chunk_size})")
        _check(0 <= overlap < chunk_size, f"overlap must be >= 0 and smaller than chunk_size (got {overlap})")
        self.size, self.overlap, self.header, self.dates = chunk_size, overlap, header, normalize_dates

    def split(self, sessions):
        units = []
        for sess in sessions:
            words, tlen = [], {}   # (word, turn); words per turn
            for t in sess.turns:
                text = t.text
                if self.dates:
                    from ragzoo.stages.dates import normalize
                    text = normalize(text, sess.date)
                toks = f"{t.speaker}: {text}".split()
                words += [(w, t) for w in toks]
                tlen[id(t)] = len(toks)
            k, step = 0, self.size - self.overlap
            for i in range(0, max(len(words) - self.overlap, 1), step):
                part = words[i:i + self.size]
                if not part:
                    break
                lines, cur = [], None
                for w, t in part:
                    if t is not cur:
                        lines.append([] if cur is not None or part[0][0] == f"{t.speaker}:" else [f"{t.speaker}: ..."])
                        cur = t
                    lines[-1].append(w)
                turns, held = [], {}
                for _, t in part:
                    if not turns or turns[-1] is not t:
                        turns.append(t)
                    held[id(t)] = held.get(id(t), 0) + 1
                # credit only the turns the chunk really holds: at least half of the turn, or (for a turn longer
                # than the chunk) at least half of the chunk. Every turn still gets credited by some chunk.
                credited = [t for t in turns if held[id(t)] * 2 >= tlen[id(t)] or held[id(t)] * 2 >= self.size]
                spk = [t.speaker for t in turns]
                units.append(Unit(unit_id=f"{sess.session_id}#fixed{k}", unit_type="fixed",
                                  text="\n".join(" ".join(l) for l in lines), turn_ids=[t.turn_id for t in credited],
                                  session_id=sess.session_id, speakers=sorted(set(spk)), t_start=sess.date,
                                  header=_header(sess, spk, self.header)))
                k += 1
        return units


SEGMENTERS = {"fixed_words": FixedWordsSegmenter, "turn_pack": TurnPackSegmenter, "single_turn": SingleTurnSegmenter,
              "turn_window": TurnWindowSegmenter,
              "fixed_tokens": TurnPackSegmenter, "turns": SingleTurnSegmenter}   # last two: old names, kept so old commands still work


# --chunk shorthand:  <chunker>[:<main value>][,param=value,...]
#   words:512,overlap=64      fullturn:256      turns:3      turns:3,max_words=128      turns:6,stride=3
CHUNKERS = {   # short name -> (type, main param, what it does)
    "words":    ("fixed_words", "chunk_size", "strict cut every N words, even mid-turn. params: chunk_size, overlap"),
    "fullturn": ("turn_pack", "chunk_size", "whole turns packed until ~N words. params: chunk_size, overlap"),
    "turns":    ("turn_window", "turns", "N turns per chunk (exactly N by default). params: turns, stride, max_words, min_words"),
}
COMMON = "any chunker also takes header=true|false, normalize_dates=true|false"


def parse_chunk(text: str) -> dict:
    """'turns:3,max_words=128' -> {'segmenter.type': 'turn_window', 'segmenter.turns': 3, 'segmenter.max_words': 128}"""
    from ragzoo.util import parse_value
    name, _, rest = text.strip().partition(":")
    if name in CHUNKERS:
        typ, main, _ = CHUNKERS[name]
    elif name in SEGMENTERS:
        typ, main = name, None
    else:
        raise SystemExit(f"--chunk: unknown chunker '{name}'. Pick one of: {', '.join(CHUNKERS)}  (zoo list chunkers)")
    out = {"segmenter.type": typ}
    for part in [x for x in rest.split(",") if x.strip()]:
        if "=" in part:
            k, v = part.split("=", 1)
            out[f"segmenter.{k.strip()}"] = parse_value(v.strip())
        elif main:
            out[f"segmenter.{main}"] = parse_value(part.strip())
        else:
            raise SystemExit(f"--chunk {text}: write param=value after '{name}:'")
    return out


def chunk_label(conf: dict) -> str:
    """Inverse of parse_chunk, for names: {'type': 'turn_window', 'turns': 3} -> 'turns:3'."""
    fmt = lambda v: str(v).lower() if isinstance(v, bool) else str(v)
    t, name, main = conf.get("type"), conf.get("type"), None
    for short, (typ, m, _) in CHUNKERS.items():
        if typ == t:
            name, main = short, m
    head = f"{name}:{fmt(conf[main])}" if main in conf else str(name)
    rest = [f"{k}={fmt(v)}" for k, v in conf.items() if k not in ("type", main, "normalize_dates")]
    return head + ((":" if ":" not in head else ",") + ",".join(rest) if rest else "")


def describe(conf: dict) -> str:
    """Plain-words summary of a segmenter config, used by `zoo list` and the leaderboard."""
    t = conf.get("type")
    dates = ", dates resolved" if conf.get("normalize_dates") else ""
    if t == "fixed_words":
        return f"strict cut every {conf.get('chunk_size', 256)} words (mid-turn allowed), overlap {conf.get('overlap', 32)}{dates}"
    if t in ("turn_pack", "fixed_tokens"):
        return f"whole turns packed to ~{conf.get('chunk_size', 256)} words, overlap {conf.get('overlap', 32)}{dates}"
    if t in ("single_turn", "turns"):
        m = conf.get("min_tokens", 0)
        return f"1 turn per chunk{f' (short turns merged to >= {m} words)' if m else ''}{dates}"
    if t == "turn_window":
        n = conf.get("turns", 6)
        st = conf.get("stride", n)
        mx, mn = conf.get("max_words", 0), conf.get("min_words", 0)
        if not (mx or mn):
            size = "exactly"
        else:
            size = "up to" if mx else "at least"
        bits = [f"{size} {n} turn{'s' if n != 1 else ''} per chunk"]
        if mx:
            bits.append(f"stops early at {mx} words")
        if mn:
            bits.append(f"adds turns until >= {mn} words")
        bits.append(f"step {st}" + (" (no overlap)" if st >= n else f" (overlap {n - st})"))
        return ", ".join(bits) + dates
    return str(t)
