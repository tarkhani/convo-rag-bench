"""Chunkers: coverage, window modes and the --chunk option."""
import pytest

from ragzoo.spec import resolve
from ragzoo.stages import build
from sample_data import corpus


def test_segmenters_cover_every_turn():
    sessions = corpus()
    all_turns = {t.turn_id for s in sessions for t in s.turns}
    for t, kw in [("fixed_tokens", {"chunk_size": 40, "overlap": 8}), ("turns", {}), ("fixed_words", {"chunk_size": 30, "overlap": 5}), ("turn_window", {"turns": 4, "stride": 3})]:
        units = build("segmenter", {"type": t, **kw}).split(sessions)
        covered = {tid for u in units for tid in u.turn_ids}
        assert covered == all_turns, t


def test_turn_window_modes():
    from ragzoo.schema import Session, Turn
    from ragzoo.stages.segmenters import TurnWindowSegmenter, describe
    turns = [Turn(f"t{i}", "A", " ".join(["w"] * n), "s") for i, n in enumerate([10, 10, 100, 10, 10, 10, 10])]
    sess = Session("s", None, turns)
    ids = lambda us: [len(u.turn_ids) for u in us]
    assert ids(TurnWindowSegmenter(turns=3).split([sess])) == [3, 3, 3]          # strict, no overlap, tail aligned to end
    assert ids(TurnWindowSegmenter(turns=2).split([sess])) == [2, 2, 2, 2]
    capped = TurnWindowSegmenter(turns=3, max_words=60).split([sess])            # 100-word turn stands alone
    assert ids(capped) == [2, 1, 3, 1] and all(t in sum((u.turn_ids for u in capped), []) for t in [f"t{i}" for i in range(7)])
    grown = TurnWindowSegmenter(turns=2, min_words=30).split([sess])             # 2 short turns (24 words) -> add a third
    assert ids(grown)[0] == 3
    assert TurnWindowSegmenter(turns=2, stride=5).stride == 2                     # step never skips turns
    assert "exactly 3 turns" in describe({"type": "turn_window", "turns": 3})
    assert "up to 3 turns" in describe({"type": "turn_window", "turns": 3, "max_words": 60})


def test_chunk_option():
    from ragzoo.stages.segmenters import parse_chunk
    h = lambda c: resolve("bm25-baseline", parse_chunk(c)).config_hash
    assert h("words") == h("words:256") == resolve("bm25-baseline").config_hash   # the default, spelled out
    assert len({h("fullturn:256"), h("fullturn:512"), h("turns:1"), h("turns:6,stride=3")}) == 4
    assert parse_chunk("turns:3,max_words=128") == {"segmenter.type": "turn_window", "segmenter.turns": 3, "segmenter.max_words": 128}
    assert resolve("bm25-baseline", parse_chunk("turns:3,max_words=128")).name == "bm25-baseline chunk=turns:3,max_words=128"
    with pytest.raises(SystemExit, match="--chunk"):
        resolve("bm25-baseline~turn3")


def test_bad_chunk_settings_give_a_message():
    with pytest.raises(SystemExit) as e:
        build("segmenter", {"type": "fixed_words", "chunk_size": -5})
    assert "chunk_size must be > 0" in str(e.value)
