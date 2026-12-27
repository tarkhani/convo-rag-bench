"""Strategy resolution, option handling, run names and tags."""
import pytest

from ragzoo.spec import resolve


def test_variant_and_override_change_tag():
    a, b = resolve("bm25-baseline"), resolve("bm25-baseline", {"segmenter.chunk_size": 512})
    from ragzoo.stages.segmenters import parse_chunk
    c = resolve("bm25-baseline", parse_chunk("single_turn"))
    assert a.tag != b.tag != c.tag and c.stages["segmenter"]["type"] == "single_turn" and "chunk_size" not in c.stages["segmenter"]


def test_model_flags():
    # models are picked by name; picking the default model by name is the same job as not picking it
    from ragzoo import models
    emb = lambda n: {"index.embedder": models.embedder_conf(n)}
    assert resolve("dense", emb("bge-small")).config_hash == resolve("dense").config_hash
    assert resolve("dense", emb("wordllama")).config_hash != resolve("dense").config_hash
    s = resolve("bm25-baseline", {"reranker": models.reranker_conf("minilm"), "generator.model": "qwen2.5-7b"})
    assert s.stages["reranker"]["type"] == "cross_encoder" and s.stages["generator"]["type"] == "llm"
    assert s.name == "bm25-baseline reranker=minilm llm=qwen2.5-7b"
    assert resolve("bm25-baseline", emb("bge-m3"), lenient=True).config_hash == resolve("bm25-baseline").config_hash
    assert models.llm_name_for("qwen2.5-7b", "local") == "qwen2.5:7b-instruct" and models.llm_name_for("qwen2.5-7b", "pod") == "Qwen/Qwen2.5-7B-Instruct"
    with pytest.raises(SystemExit, match="no variant 'pod'"):
        resolve("hybrid-rerank~pod")


def test_set_type_starts_stage_fresh():
    s = resolve("bm25-baseline", {"segmenter.type": "turn_window", "segmenter.turns": 4})
    assert s.stages["segmenter"] == {"type": "turn_window", "turns": 4}


def test_context_option():
    from ragzoo.context import parse_context, ContextNotes
    from ragzoo.schema import Session, Turn
    from ragzoo.stages.segmenters import TurnWindowSegmenter
    assert parse_context(None) == parse_context("on") == {"type": "chunk", "prompt": "v1"}
    base = resolve("bm25-baseline")
    s = resolve("bm25-baseline", {"context": {**parse_context("on"), "model": "qwen2.5-3b"}})
    assert s.config_hash != base.config_hash and "context" not in base.stages      # opt-in, part of the settings
    assert resolve("bm25-baseline", {"context": parse_context("off")}).config_hash == base.config_hash
    assert s.name == "bm25-baseline context=qwen2.5-3b"
    turns = [Turn(f"t{i}", "A", f"word{i}", "S1") for i in range(10)]
    sess = [Session("S1", "1 May 2023", turns)]
    cfg = {"paths": {"data": __import__("pathlib").Path("/nonexistent")}}
    seg = {"type": "turn_window", "turns": 4}
    n = ContextNotes(cfg, "x", "v", {"type": "chunk", "model": "m"}, seg)
    units = TurnWindowSegmenter(turns=4).split(sess)
    keys = [k for k, _ in n.scopes("c", sess, units)]
    assert len(keys) == len(units) == 3
    n.notes = dict(zip(keys, ["first", "second", "third"]))
    units = n.apply("c", units)
    assert [u.context for u in units] == ["first", "second", "third"] and "\nfirst\n" in units[0].index_text
    # the metadata header doesn't change chunk text, so it doesn't split note sets
    assert ContextNotes(cfg, "x", "v", {"type": "chunk", "model": "m"}, {**seg, "header": True}).dir == n.dir


def test_answer_flags_and_prompts_change_the_tag(monkeypatch):
    s = resolve("bm25-baseline", {"generator.top_n": 3})
    assert s.stages["generator"]["type"] == "llm" and "top_n=3" in s.name    # a flag turns answering on
    a, b = resolve("hybrid-rerank~llm"), resolve("hybrid-rerank~llm", {"generator.prompt": "strict"})
    assert a.config_hash != b.config_hash
    # editing the prompt text (code, not a setting) is a new job too
    from ragzoo.stages import generators
    before = a.config_hash
    monkeypatch.setitem(generators.PROMPTS, "default", generators.PROMPT + "\nBe brief.")
    assert resolve("hybrid-rerank~llm").config_hash != before
    assert resolve("hybrid-rerank").config_hash == resolve("hybrid-rerank").config_hash   # retrieval-only: no prompt


def test_judge_is_part_of_the_job():
    from ragzoo.runner import Job
    spec = resolve("hybrid-rerank~llm")
    a = Job("locomo", spec, None, judge=True, judge_id="qwen2.5-14b#aaaa")
    b = Job("locomo", spec, None, judge=True, judge_id="qwen2.5-32b#aaaa")
    c = Job("locomo", spec, None, judge=True, judge_id="qwen2.5-14b#bbbb")
    assert len({a.key, b.key, c.key}) == 3


def test_memory_strategies_plan():
    m = resolve("mem0~llm", {"index.model": "qwen2.5-7b", "index.embedder": {"model": "bge-base"}}, lenient=True)
    assert m.stages["index"]["type"] == "mem0" and m.stages["index"]["model"] == "qwen2.5-7b"
    assert "memory_llm=qwen2.5-7b" in m.name
    z = resolve("zep", {"index.model": "qwen2.5-7b"}, lenient=True)
    assert z.stages["index"]["type"] == "graphiti" and z.stages["segmenter"]["turns"] == 1
    # --memory-llm does not touch strategies without a memory index (their tags stay the same)
    assert resolve("dense", {"index.model": "qwen2.5-7b"}, lenient=True).tag == resolve("dense", {}).tag
