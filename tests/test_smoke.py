"""Offline checks on a synthetic two-session corpus. Run: python -m pytest tests  (or python tests/test_smoke.py)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ragzoo.metrics import retrieval_metrics, token_f1
from ragzoo.schema import Session, Turn
from ragzoo.spec import resolve
from ragzoo.stages import build


def corpus():
    s1 = Session("S1", "1 May 2023", [Turn(f"D1:{i}", "Ann" if i % 2 else "Bob", f"filler talk number {i} about weather", "S1") for i in range(1, 40)])
    s1.turns[10].text = "The launch date is March 3 for the zebra project"
    s2 = Session("S2", "9 May 2023", [Turn(f"D2:{i}", "Ann", f"more chatter {i}", "S2") for i in range(1, 20)])
    return [s1, s2]


def test_segmenters_cover_every_turn():
    sessions = corpus()
    all_turns = {t.turn_id for s in sessions for t in s.turns}
    for t, kw in [("fixed_tokens", {"chunk_size": 40, "overlap": 8}), ("turns", {}), ("fixed_words", {"chunk_size": 30, "overlap": 5}), ("turn_window", {"turns": 4, "stride": 3})]:
        units = build("segmenter", {"type": t, **kw}).split(sessions)
        covered = {tid for u in units for tid in u.turn_ids}
        assert covered == all_turns, t


def test_bm25_finds_planted_fact():
    units = build("segmenter", {"type": "turns"}).split(corpus())
    idx = build("index", {"type": "bm25"}).build(units)
    top = idx.search("when is the zebra launch", k=3)
    assert "D1:11" in top[0][0].turn_ids
    m = retrieval_metrics([u for u, _ in top], ["D1:11"], ["S1"], 3)
    assert m["recall@1"] == 1.0 and m["mrr"] == 1.0 and 0 <= m["ndcg@10"] <= 1


def test_variant_and_override_change_tag():
    a, b = resolve("bm25-baseline"), resolve("bm25-baseline", {"segmenter.chunk_size": 512})
    from ragzoo.stages.segmenters import parse_chunk
    c = resolve("bm25-baseline", parse_chunk("single_turn"))
    assert a.tag != b.tag != c.tag and c.stages["segmenter"]["type"] == "single_turn" and "chunk_size" not in c.stages["segmenter"]


def test_rrf_fuses_and_reranker_reorders():
    from ragzoo.stages.retrievers import rrf_fuse
    from ragzoo.stages.rerankers import _Base
    units = build("segmenter", {"type": "turns"}).split(corpus())
    a = [(u, 1.0) for u in units[:5]]
    b = [(u, 1.0) for u in reversed(units[:5])]
    fused = rrf_fuse({"a": a, "b": b}, 5)
    assert len(fused) == 5 and len({u.unit_id for u, _ in fused}) == 5

    class Rev(_Base):
        def score(self, q, texts):
            return list(range(len(texts)))
    out = Rev(candidates=3).rerank("q", a)
    assert [u.unit_id for u, _ in out[:3]] == [u.unit_id for u, _ in a[:3]][::-1] and out[3:] == a[3:]


def test_model_flags():
    # models are picked by name; picking the default model by name is the same job as not picking it
    from ragzoo import models as M
    emb = lambda n: {"index.embedder": M.embedder_conf(n)}
    assert resolve("dense", emb("bge-small")).config_hash == resolve("dense").config_hash
    assert resolve("dense", emb("wordllama")).config_hash != resolve("dense").config_hash
    s = resolve("bm25-baseline", {"reranker": M.reranker_conf("minilm"), "generator.model": "qwen2.5-7b"})
    assert s.stages["reranker"]["type"] == "cross_encoder" and s.stages["generator"]["type"] == "llm"
    assert s.name == "bm25-baseline reranker=minilm llm=qwen2.5-7b"
    assert resolve("bm25-baseline", emb("bge-m3"), lenient=True).config_hash == resolve("bm25-baseline").config_hash
    assert M.llm_name_for("qwen2.5-7b", "local") == "qwen2.5:7b-instruct" and M.llm_name_for("qwen2.5-7b", "pod") == "Qwen/Qwen2.5-7B-Instruct"
    try:
        resolve("hybrid-rerank~pod")
        assert False
    except SystemExit as e:
        assert "--on pod" in str(e)


def test_chunk_option():
    from ragzoo.stages.segmenters import parse_chunk as pc
    h = lambda c: resolve("bm25-baseline", pc(c)).config_hash
    assert h("words") == h("words:256") == resolve("bm25-baseline").config_hash   # the default, spelled out
    assert len({h("fullturn:256"), h("fullturn:512"), h("turns:1"), h("turns:6,stride=3")}) == 4
    assert pc("turns:3,max_words=128") == {"segmenter.type": "turn_window", "segmenter.turns": 3, "segmenter.max_words": 128}
    assert resolve("bm25-baseline", pc("turns:3,max_words=128")).name == "bm25-baseline chunk=turns:3,max_words=128"
    try:
        resolve("bm25-baseline~turn3")
        assert False, "removed preset should not resolve"
    except SystemExit as e:
        assert "--chunk" in str(e)


def test_f1():
    assert token_f1("7 May 2023", "7 May 2023") == 1.0 and token_f1("nothing", "7 May") == 0.0


def test_turn_window_modes():
    from ragzoo.schema import Session, Turn
    from ragzoo.stages.segmenters import TurnWindow, describe
    turns = [Turn(f"t{i}", "A", " ".join(["w"] * n), "s") for i, n in enumerate([10, 10, 100, 10, 10, 10, 10])]
    sess = Session("s", None, turns)
    ids = lambda us: [len(u.turn_ids) for u in us]
    assert ids(TurnWindow(turns=3).split([sess])) == [3, 3, 3]          # strict, no overlap, tail aligned to end
    assert ids(TurnWindow(turns=2).split([sess])) == [2, 2, 2, 2]
    capped = TurnWindow(turns=3, max_words=60).split([sess])            # 100-word turn stands alone
    assert ids(capped) == [2, 1, 3, 1] and all(t in sum((u.turn_ids for u in capped), []) for t in [f"t{i}" for i in range(7)])
    grown = TurnWindow(turns=2, min_words=30).split([sess])             # 2 short turns (24 words) -> add a third
    assert ids(grown)[0] == 3
    assert TurnWindow(turns=2, stride=5).stride == 2                     # step never skips turns
    assert "exactly 3 turns" in describe({"type": "turn_window", "turns": 3})
    assert "up to 3 turns" in describe({"type": "turn_window", "turns": 3, "max_words": 60})


def test_set_type_starts_stage_fresh():
    from ragzoo.spec import resolve
    s = resolve("bm25-baseline", {"segmenter.type": "turn_window", "segmenter.turns": 4})
    assert s.stages["segmenter"] == {"type": "turn_window", "turns": 4}


def test_context_option():
    from ragzoo.context import parse_context, ContextNotes
    from ragzoo.schema import Session, Turn
    from ragzoo.stages.segmenters import TurnWindow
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
    units = TurnWindow(turns=4).split(sess)
    keys = [k for k, _ in n.scopes("c", sess, units)]
    assert len(keys) == len(units) == 3
    n.notes = dict(zip(keys, ["first", "second", "third"]))
    units = n.apply("c", units, sess)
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
    from ragzoo.spec import resolve
    m = resolve("mem0~llm", {"index.model": "qwen2.5-7b", "index.embedder": {"model": "bge-base"}}, lenient=True)
    assert m.stages["index"]["type"] == "mem0" and m.stages["index"]["model"] == "qwen2.5-7b"
    assert "memory_llm=qwen2.5-7b" in m.name
    z = resolve("zep", {"index.model": "qwen2.5-7b"}, lenient=True)
    assert z.stages["index"]["type"] == "graphiti" and z.stages["segmenter"]["turns"] == 1
    # --memory-llm does not touch strategies without a memory index (their tags stay the same)
    assert resolve("dense", {"index.model": "qwen2.5-7b"}, lenient=True).tag == resolve("dense", {}).tag


def test_custom_dataset_format():
    import json
    import tempfile
    from ragzoo.datasets.custom import FormatError, _parse
    from ragzoo.util import ROOT
    corpora, qs, notes = _parse(ROOT / "custom_datasets" / "example.jsonl")
    assert set(corpora) == {"ana-ben", "team-sync"} and len(qs) == 11
    q = next(q for q in qs if q.qid == "ana-ben-q4")
    assert q.evidence == ["S2:4", "S3:4"] and q.evidence_sessions == ["S2", "S3"] and q.qtype == "multi-hop"
    assert not next(q for q in qs if q.qid == "ana-ben-q7").answerable
    assert notes and "no \"evidence\"" in notes[0]   # team-sync q4 has none: retrieval metrics skip it
    d = Path(tempfile.mkdtemp())
    for line, msg in [({"sessions": []}, "non-empty list"),
                      ({"sessions": [{"turns": [{"speaker": "A", "text": "hi"}]}],
                        "questions": [{"question": "q?", "answer": "a", "evidence": ["S1:2"]}]}, "not turn ids")]:
        (d / "bad.jsonl").write_text(json.dumps(line) + "\n")
        try:
            _parse(d / "bad.jsonl")
            raise AssertionError("bad file accepted")
        except FormatError as e:
            assert msg in str(e) and "line 1" in str(e), e


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)


def test_kernel_script_header_runs_with_pinned_ollama(monkeypatch):
    """config remote.kaggle.ollama_version: the pushed script used os before importing it."""
    import os
    monkeypatch.delenv("RAGZOO_OLLAMA_VERSION", raising=False)
    from ragzoo.util import ROOT
    src = (ROOT / "ragzoo" / "remote" / "kernel_template.py").read_text(encoding="utf-8")
    for k, v in (("COMMANDS", "[]"), ("MODELS", "[]"), ("TIMEOUT", "1"), ("OLLAMA", "0.13.0")):
        src = src.replace(f"__{k}__", v)
    exec(compile(src.split("WORK =")[0], "run.py", "exec"), {})
    assert os.environ.pop("RAGZOO_OLLAMA_VERSION") == "0.13.0"


def test_cli_prints_emoji_on_cp1252(monkeypatch):
    import io
    from ragzoo import cli
    out = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", out)
    cli.main(["list", "suites"])
    print("\U0001f600")
    out.flush()


def test_post_json_retries_then_explains(monkeypatch):
    import json, threading, socket
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from ragzoo import util
    monkeypatch.setattr("time.sleep", lambda s: None)
    hits = []

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            hits.append(1)
            self.rfile.read(int(self.headers["Content-Length"]))
            code, body = (503, b"busy") if len(hits) == 1 else (200, json.dumps({"ok": 1}).encode())
            self.send_response(code); self.end_headers(); self.wfile.write(body)

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    assert util.post_json(f"http://127.0.0.1:{srv.server_port}/x", {"a": 1}) == {"ok": 1} and len(hits) == 2
    srv.shutdown()
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]   # held, not listening
    import pytest
    with pytest.raises(RuntimeError, match="connection refused"):
        util.post_json(f"http://127.0.0.1:{port}/x", {})
    s.close()


def test_graphiti_caps_every_llm_call(tmp_path, monkeypatch):
    """Graphiti asks for 16384 tokens in extract_edges whatever max_tokens it is given; the benchmark caps every request."""
    import json
    import threading
    from http.server import HTTPServer
    import pytest
    pytest.importorskip("relate")
    pytest.importorskip("graphiti_core")
    import numpy as np
    import mock_llm
    from ragzoo.schema import Unit
    from ragzoo.stages import memory as MM
    from ragzoo.stages.runtime import RUNTIME

    seen, cut, lists = [], [], []

    class H(mock_llm.H):
        def do_POST(self):
            raw = self.rfile.read(int(self.headers["Content-Length"]))
            body = json.loads(raw)
            name = body["response_format"]["json_schema"]["name"]
            seen.append((name, body.get("max_tokens"), body.get("temperature")))
            words = ["Caroline", "Melanie"]
            sc = body["response_format"]["json_schema"]["schema"]
            lists.extend(d["properties"]["episode_indices"].get("maxItems") for d in sc.get("$defs", {}).values()
                         if "episode_indices" in d.get("properties", {}))
            reply = mock_llm._fill(sc, words, sc.get("$defs", {}))
            if name == "ExtractedEntities":
                reply = {"extracted_entities": [{"name": w, "entity_type_id": 0} for w in words]}
            text, why = json.dumps(reply), "stop"
            if cut and name == "ExtractedEdges":   # a runaway reply, stopped by the cap
                text, why = text[:-5], "length"
            data = json.dumps({"id": "x", "object": "chat.completion", "created": 0, "model": "m", "choices": [
                {"index": 0, "finish_reason": why, "message": {"role": "assistant", "content": text}}]}).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)

    class Emb:
        def embed(self, texts, kind="doc"):
            return np.array([mock_llm.bow(t) for t in texts], dtype="float32")

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setitem(RUNTIME, "cfg", {"paths": {"cache": tmp_path}})
    monkeypatch.setattr(MM, "_llm_endpoint", lambda m: (f"http://127.0.0.1:{srv.server_port}/v1", "unused", m))
    monkeypatch.setattr(MM, "_ollama_note", lambda log: None)
    from graphiti_core.llm_client.client import LLMClient
    monkeypatch.setattr(LLMClient._generate_response_with_retry.retry, "wait", lambda state: 0)   # no waiting in a test
    monkeypatch.setattr("ragzoo.stages.embedders.build_embedder", lambda conf: Emb())
    units = [Unit(unit_id=f"S1#window{i}", unit_type="turn", text=f"Caroline: I met Melanie {w}.", turn_ids=[f"D1:{i}"],
                  session_id="S1", speakers=["Caroline"], t_start="8 May 2023") for i, w in enumerate(("today", "again"))]
    logs = []
    try:
        MM.Graphiti(model="m").build(units[:1], log=logs.append)
        assert "ExtractedEdges" in {n for n, _, _ in seen}, seen
        assert all(cap == MM.GRAPHITI_MAX_TOKENS == 1024 and t == 0 for _, cap, t in seen), seen
        assert lists and set(lists) == {1}, lists   # one source episode per fact / entity
        assert not any("cut off" in x or "failed (" in x for x in logs), logs
        cut.append(1)   # now every edge reply runs away: the turn is skipped, counted, and the log says why
        g = MM.Graphiti(model="m").build(units, log=logs.append)
        assert MM._load_failed(g.dir) == ["S1#window0", "S1#window1"]
        assert any("cut off at 1024 tokens" in x for x in logs), logs
        assert all(cap == 1024 for _, cap, _ in seen)
        rows = [json.loads(x) for x in (g.dir / "cut_replies.jsonl").read_text(encoding="utf-8").splitlines()]
        assert {(r["turn"], r["asked_for"]) for r in rows} == {(u.unit_id, "ExtractedEdges") for u in units}
        assert all("source_entity_name" in r["start"] and r["end"] for r in rows)
        lists.clear()
        off = MM.Graphiti(model="m", one_episode_index=False).build(units[:1], log=logs.append)
        assert set(lists) == {None} and off.dir != MM.Graphiti(model="m").build(units[:1], log=logs.append).dir
    finally:
        MM._close_all()
        srv.shutdown()


def test_graphiti_keyword_search_uses_every_word(tmp_path, monkeypatch):
    """With Graphiti's group filter, Relate only returns facts that contain the question's first word."""
    import datetime as dt
    import pytest
    pytest.importorskip("relate")
    pytest.importorskip("graphiti_core")
    import numpy as np
    from graphiti_core.edges import EntityEdge
    from graphiti_core.nodes import EntityNode
    from graphiti_core.search import search_utils as SU
    from graphiti_core.search.search_filters import SearchFilters
    from ragzoo.stages import memory as MM

    class Emb:   # every text gets the same vector, so only the keyword half can rank the facts
        def embed(self, texts, kind="doc"):
            return np.ones((len(texts), 8), dtype="float32")

    monkeypatch.setattr("ragzoo.stages.embedders.build_embedder", lambda conf: Emb())
    monkeypatch.setattr(MM, "_llm_endpoint", lambda m: ("http://127.0.0.1:9/v1", "unused", m))
    facts = ["Caroline smiles when she sees a dog", "Caroline joined the LGBTQ support group", "Melanie likes pottery"]
    question = "When did Caroline join the LGBTQ support group?"
    on, off = MM.Graphiti(model="m", group_filter=True), MM.Graphiti(model="m")
    on.dir = off.dir = tmp_path

    async def fill(g):
        now = dt.datetime(2023, 5, 8, tzinfo=dt.timezone.utc)
        a, b = (EntityNode(name=n, group_id="conv", created_at=now, name_embedding=[1.0] * 8) for n in ("A", "B"))
        for n in (a, b):
            await n.save(g.driver)
        for f in facts:
            await EntityEdge(source_node_uuid=a.uuid, target_node_uuid=b.uuid, group_id="conv", created_at=now, name="F",
                             fact=f, fact_embedding=[1.0] * 8, episodes=[]).save(g.driver)

    def keyword(g, groups):
        return [e.fact for e in MM._run(SU.edge_fulltext_search(g.driver, question, SearchFilters(), groups, 10))]

    try:
        g = off._client()
        MM._run(fill(g))
        assert keyword(g, ["conv"]) == facts[:1]   # the fault: if this fails, Relate is fixed and the filter can go back
        assert keyword(g, None)[0] == facts[1]
        asked = []
        real = g.search
        monkeypatch.setattr(g, "search", lambda q, group_ids=None, **k: asked.append(group_ids) or real(q, group_ids=group_ids, **k))
        assert off.search(question, 3)[0][0].text == facts[1]
        assert len(on.search(question, 3)) == 3
        assert asked == [None, ["conv"]]
    finally:
        MM._close_all()
    assert MM.Graphiti(model="m", db="neo4j").group_filter is True   # a server can hold other groups


def test_graphiti_group_filter_changes_the_job_not_the_store(tmp_path, monkeypatch):
    from ragzoo.schema import Unit
    from ragzoo.spec import resolve
    from ragzoo.stages import memory as MM
    from ragzoo.stages.runtime import RUNTIME
    a = resolve("zep", {"index.model": "m"}, lenient=True)
    b = resolve("zep", {"index.model": "m", "index.group_filter": True}, lenient=True)
    assert a.stages["index"]["group_filter"] is False and a.tag != b.tag   # stages are saved in every run record
    monkeypatch.setitem(RUNTIME, "cfg", {"paths": {"cache": tmp_path}})
    monkeypatch.setattr(MM, "_load_progress", lambda d: {"u"})
    u = [Unit(unit_id="u", unit_type="turn", text="A: hi", turn_ids=["D1:1"], session_id="S1", speakers=["A"])]
    assert _graphiti_store(MM, u, 1024) == _graphiti_store(MM, u, 1024, group_filter=True)   # no rebuild


def test_graphiti_cap_is_in_the_record_and_the_keys(tmp_path, monkeypatch):
    from ragzoo.schema import Unit
    from ragzoo.spec import resolve
    from ragzoo.stages import memory as MM
    from ragzoo.stages.runtime import RUNTIME
    a = resolve("zep", {"index.model": "qwen2.5-7b"}, lenient=True)
    b = resolve("zep", {"index.model": "qwen2.5-7b", "index.max_tokens": 4096}, lenient=True)
    assert a.behaviour["memory"]["max_tokens_every_call"] == 1024   # "behaviour" is saved in every run record
    assert b.behaviour["memory"]["max_tokens_every_call"] == 4096
    c = resolve("zep", {"index.model": "qwen2.5-7b", "index.one_episode_index": False}, lenient=True)
    assert a.behaviour["memory"]["one_episode_index"] is True and c.behaviour["memory"]["one_episode_index"] is False
    assert len({a.tag, b.tag, c.tag}) == 3
    monkeypatch.setitem(RUNTIME, "cfg", {"paths": {"cache": tmp_path}})
    u = [Unit(unit_id="u", unit_type="turn", text="A: hi", turn_ids=["D1:1"], session_id="S1", speakers=["A"])]
    dirs = []
    for cap in (1024, 4096):   # an all-done store: build() stops before it needs the graphiti package
        monkeypatch.setattr(MM, "_load_progress", lambda d: {"u"})
        dirs.append(_graphiti_store(MM, u, cap))
    assert dirs[0] != dirs[1]


def _graphiti_store(MM, units, cap, **kw):
    """The store folder build() picks, without the graphiti package."""
    import sys
    import types
    fake = types.ModuleType("graphiti_core.nodes")
    fake.EpisodeType = None
    saved = {n: sys.modules.get(n) for n in ("graphiti_core", "graphiti_core.nodes")}
    sys.modules.update({"graphiti_core": types.ModuleType("graphiti_core"), "graphiti_core.nodes": fake})
    try:
        return MM.Graphiti(model="m", max_tokens=cap, **kw).build(units).dir
    finally:
        for n, m in saved.items():
            sys.modules.pop(n) if m is None else sys.modules.update({n: m})


def test_thinking_models_are_told_not_to_think():
    from types import SimpleNamespace as NS
    from ragzoo.models import llm_thinks
    from ragzoo.spec import resolve
    from ragzoo.stages.memory import _no_thinking
    assert llm_thinks("qwen3.6-35b") and llm_thinks("qwen3.6:35b") and not llm_thinks("qwen2.5-7b") and not llm_thinks(None)
    seen = []
    client = NS(chat=NS(completions=NS(create=lambda **kw: seen.append(kw))))
    _no_thinking(client)
    client.chat.completions.create(model="m", max_tokens=5)
    assert seen == [{"model": "m", "max_tokens": 5, "reasoning_effort": "none"}]
    # recorded for these models only, so results from before keep their tag
    assert resolve("zep", {"index.model": "qwen3.6-35b"}).behaviour["memory"]["thinking"] == "off"
    assert "thinking" not in resolve("zep", {"index.model": "qwen2.5-7b"}).behaviour["memory"]
    assert resolve("mem0~llm", {"index.model": "qwen2.5-7b", "generator.model": "qwen2.5-7b"}).tag == "mem0~llm@fb2e19a3"
