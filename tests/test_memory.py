"""Memory strategies (Mem0, Graphiti) against stubs and the mock LLM."""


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
    from ragzoo.stages import memory
    from ragzoo.stages.runtime import RUNTIME

    seen, cut, lists = [], [], []

    class H(mock_llm.MockLLMHandler):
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
    monkeypatch.setattr(memory, "_llm_endpoint", lambda m: (f"http://127.0.0.1:{srv.server_port}/v1", "unused", m))
    monkeypatch.setattr(memory, "_ollama_note", lambda log: None)
    from graphiti_core.llm_client.client import LLMClient
    monkeypatch.setattr(LLMClient._generate_response_with_retry.retry, "wait", lambda state: 0)   # no waiting in a test
    monkeypatch.setattr("ragzoo.stages.embedders.build_embedder", lambda conf: Emb())
    units = [Unit(unit_id=f"S1#window{i}", unit_type="turn", text=f"Caroline: I met Melanie {w}.", turn_ids=[f"D1:{i}"],
                  session_id="S1", speakers=["Caroline"], t_start="8 May 2023") for i, w in enumerate(("today", "again"))]
    logs = []
    try:
        memory.Graphiti(model="m").build(units[:1], log=logs.append)
        assert "ExtractedEdges" in {n for n, _, _ in seen}, seen
        assert all(cap == memory.GRAPHITI_MAX_TOKENS == 1024 and t == 0 for _, cap, t in seen), seen
        assert lists and set(lists) == {1}, lists   # one source episode per fact / entity
        assert not any("cut off" in x or "failed (" in x for x in logs), logs
        cut.append(1)   # now every edge reply runs away: the turn is skipped, counted, and the log says why
        g = memory.Graphiti(model="m").build(units, log=logs.append)
        assert memory._load_failed(g.dir) == ["S1#window0", "S1#window1"]
        assert any("cut off at 1024 tokens" in x for x in logs), logs
        assert all(cap == 1024 for _, cap, _ in seen)
        rows = [json.loads(x) for x in (g.dir / "cut_replies.jsonl").read_text(encoding="utf-8").splitlines()]
        assert {(r["turn"], r["asked_for"]) for r in rows} == {(u.unit_id, "ExtractedEdges") for u in units}
        assert all("source_entity_name" in r["start"] and r["end"] for r in rows)
        lists.clear()
        off = memory.Graphiti(model="m", one_episode_index=False).build(units[:1], log=logs.append)
        assert set(lists) == {None} and off.dir != memory.Graphiti(model="m").build(units[:1], log=logs.append).dir
    finally:
        memory._close_all()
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
    from ragzoo.stages import memory

    class Emb:   # every text gets the same vector, so only the keyword half can rank the facts
        def embed(self, texts, kind="doc"):
            return np.ones((len(texts), 8), dtype="float32")

    monkeypatch.setattr("ragzoo.stages.embedders.build_embedder", lambda conf: Emb())
    monkeypatch.setattr(memory, "_llm_endpoint", lambda m: ("http://127.0.0.1:9/v1", "unused", m))
    facts = ["Caroline smiles when she sees a dog", "Caroline joined the LGBTQ support group", "Melanie likes pottery"]
    question = "When did Caroline join the LGBTQ support group?"
    on, off = memory.Graphiti(model="m", group_filter=True), memory.Graphiti(model="m")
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
        return [e.fact for e in memory._run_async(SU.edge_fulltext_search(g.driver, question, SearchFilters(), groups, 10))]

    try:
        g = off._client()
        memory._run_async(fill(g))
        assert keyword(g, ["conv"]) == facts[:1]   # the fault: if this fails, Relate is fixed and the filter can go back
        assert keyword(g, None)[0] == facts[1]
        asked = []
        real = g.search
        monkeypatch.setattr(g, "search", lambda q, group_ids=None, **k: asked.append(group_ids) or real(q, group_ids=group_ids, **k))
        assert off.search(question, 3)[0][0].text == facts[1]
        assert len(on.search(question, 3)) == 3
        assert asked == [None, ["conv"]]
    finally:
        memory._close_all()
    assert memory.Graphiti(model="m", db="neo4j").group_filter is True   # a server can hold other groups


def test_graphiti_group_filter_changes_the_job_not_the_store(tmp_path, monkeypatch):
    from ragzoo.schema import Unit
    from ragzoo.spec import resolve
    from ragzoo.stages import memory
    from ragzoo.stages.runtime import RUNTIME
    a = resolve("zep", {"index.model": "m"}, lenient=True)
    b = resolve("zep", {"index.model": "m", "index.group_filter": True}, lenient=True)
    assert a.stages["index"]["group_filter"] is False and a.tag != b.tag   # stages are saved in every run record
    monkeypatch.setitem(RUNTIME, "cfg", {"paths": {"cache": tmp_path}})
    monkeypatch.setattr(memory, "_load_progress", lambda d: {"u"})
    u = [Unit(unit_id="u", unit_type="turn", text="A: hi", turn_ids=["D1:1"], session_id="S1", speakers=["A"])]
    assert _graphiti_store(u, 1024) == _graphiti_store(u, 1024, group_filter=True)   # no rebuild


def test_graphiti_cap_is_in_the_record_and_the_keys(tmp_path, monkeypatch):
    from ragzoo.schema import Unit
    from ragzoo.spec import resolve
    from ragzoo.stages import memory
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
        monkeypatch.setattr(memory, "_load_progress", lambda d: {"u"})
        dirs.append(_graphiti_store(u, cap))
    assert dirs[0] != dirs[1]


def _graphiti_store(units, cap, **kw):
    """The store folder build() picks, without the graphiti package."""
    import sys
    import types
    from ragzoo.stages import memory
    fake = types.ModuleType("graphiti_core.nodes")
    fake.EpisodeType = None
    saved = {n: sys.modules.get(n) for n in ("graphiti_core", "graphiti_core.nodes")}
    sys.modules.update({"graphiti_core": types.ModuleType("graphiti_core"), "graphiti_core.nodes": fake})
    try:
        return memory.Graphiti(model="m", max_tokens=cap, **kw).build(units).dir
    finally:
        for n, m in saved.items():
            sys.modules.pop(n) if m is None else sys.modules.update({n: m})


def test_reasoning_is_disabled_for_reasoning_models():
    from types import SimpleNamespace as NS
    from ragzoo.models import llm_thinks
    from ragzoo.spec import resolve
    from ragzoo.stages.memory import _disable_reasoning
    assert llm_thinks("qwen3.6-35b") and llm_thinks("qwen3.6:35b") and not llm_thinks("qwen2.5-7b") and not llm_thinks(None)
    seen = []
    client = NS(chat=NS(completions=NS(create=lambda **kw: seen.append(kw))))
    _disable_reasoning(client)
    client.chat.completions.create(model="m", max_tokens=5)
    assert seen == [{"model": "m", "max_tokens": 5, "reasoning_effort": "none"}]
    # recorded for these models only, so results from before keep their tag
    assert resolve("zep", {"index.model": "qwen3.6-35b"}).behaviour["memory"]["thinking"] == "off"
    assert "thinking" not in resolve("zep", {"index.model": "qwen2.5-7b"}).behaviour["memory"]
    assert resolve("mem0~llm", {"index.model": "qwen2.5-7b", "generator.model": "qwen2.5-7b"}).tag == "mem0~llm@fb2e19a3"
