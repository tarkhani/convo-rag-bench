"""Memory systems as indexes: the official open-source packages do the work, the benchmark only swaps in its models.

mem0     -> `mem0ai` (Memory.add with its own extraction prompt, Memory.search with its own scoring)
graphiti -> `graphiti-core` (Zep's temporal knowledge graph: add_episode, search)

Both are fed the conversation the way their published LoCoMo setups do it: one turn at a time
("Speaker: text", in order, each session with its date), so the segmenter should be `turns:1`
(`--chunk turns:N` feeds N turns per call instead). What they store is built once per conversation and kept
under cache/memory/, so later runs (other answer models, other top-k) reuse it.

Each stored memory / fact keeps the ids of the turns it came from, so the usual recall metrics work:
a fact counts as a hit for the turns that produced it.
"""
from __future__ import annotations

import asyncio
import atexit
import json
import logging
import os
import time

from ragzoo.models import llm_thinks
from ragzoo.schema import Unit

os.environ.setdefault("MEM0_TELEMETRY", "false")
os.environ.setdefault("GRAPHITI_TELEMETRY_ENABLED", "false")

# What the benchmark adds to the packages. Changing any of these changes the result tag (spec.behaviour) and the store key.
MEM0_PACKAGE, GRAPHITI_PACKAGE = "mem0ai==2.2.1", "graphiti-core==0.32.1"
MEM0_INSTRUCTION = "These messages are from a conversation that took place on {date}."
RESHAPER_VERSION = 1      # _normalize_mem0_reply
MEM0_MAX_TOKENS = 1000    # default extractor output cap
GRAPHITI_MAX_TOKENS = 1024   # default output cap of every Graphiti LLM call (see _cap_replies)

_open_clients = {}   # store dir -> open client (an embedded store can only be opened once per process)
for _name in ("mem0", "httpx", "httpx2", "qdrant_client", "graphiti_core", "neo4j"):
    logging.getLogger(_name).setLevel(logging.WARNING)


_client_closers = {}


@atexit.register
def _close_all():
    for c in _client_closers.values():
        try:
            c.close()
        except Exception:
            pass
    _client_closers.clear()
    _open_clients.clear()


def _llm_endpoint(model: str):
    """(base_url, api_key, model name) of the chosen LLM where this run happens (--target)."""
    from ragzoo.config import backend_settings
    from ragzoo.models import llm_name_for
    from ragzoo.stages.runtime import RUNTIME
    b = backend_settings(RUNTIME["cfg"])
    return b["base_url"].rstrip("/"), b.get("api_key") or "unused", llm_name_for(model, b["name"])


def _ollama_note(log):
    from ragzoo.config import backend_settings
    from ragzoo.stages.runtime import RUNTIME, run_target
    if run_target(RUNTIME["cfg"]) == "local" and ":11434" in backend_settings(RUNTIME["cfg"])["base_url"]:
        log("[memory] note: Mem0/Graphiti prompts are long. Start Ollama with OLLAMA_CONTEXT_LENGTH=16384 "
            "(Ollama's default window cuts them off)")


def _store_dir(kind: str, conf: dict, units) -> "os.PathLike":
    from ragzoo.stages.runtime import RUNTIME
    from ragzoo.util import sha
    key = sha({"kind": kind, "conf": conf, "units": [(u.unit_id, u.text, u.t_start) for u in units]}, 16)
    d = RUNTIME["cfg"]["paths"]["cache"] / "memory" / kind / key
    d.mkdir(parents=True, exist_ok=True)
    return d


def _messages(unit: Unit, first_speaker: str):
    """One unit -> chat messages, as in Mem0's LoCoMo benchmark: first speaker = user, the other = assistant."""
    out = []
    for line in unit.text.split("\n"):
        spk = line.split(":", 1)[0]
        out.append({"role": "user" if spk == first_speaker else "assistant", "content": line})
    return out


def _save_progress(d, done: set):
    (d / "done.json").write_text(json.dumps(sorted(done)))


def _load_failed(d) -> list:
    p = d / "failed.json"
    return json.loads(p.read_text()) if p.exists() else []


def _save_failed(d, failed):
    (d / "failed.json").write_text(json.dumps(failed))


def _load_reshape_counts(d) -> dict:
    p = d / "reshaped.json"
    return json.loads(p.read_text()) if p.exists() else {}


def _save_reshape_counts(d, now: dict, before: dict) -> dict:
    tot = {k: before.get(k, 0) + now.get(k, 0) for k in set(before) | set(now)}
    (d / "reshaped.json").write_text(json.dumps(tot))
    return tot


def _load_progress(d) -> set:
    p = d / "done.json"
    return set(json.loads(p.read_text())) if p.exists() else set()


class _MemoryStoreEmbedder:
    """The benchmark's embedder (any --embedder, any --target) behind the interface each package expects."""

    def __init__(self, conf):
        from ragzoo.stages.embedders import build_embedder
        self.emb = build_embedder(conf)
        self.dim = int(self.emb.embed(["x"], kind="doc").shape[1])

    def vec(self, text, kind):
        return self.emb.embed([text], kind=kind)[0].tolist()

    def vecs(self, texts, kind):
        return [v.tolist() for v in self.emb.embed(list(texts), kind=kind)]


def _salvage_items(s: str):
    """Complete items of a cut-off `{"memory": [ ... ` reply (the model ran out of tokens mid-list)."""
    i = s.find("[", s.find('"memory"'))
    if i < 0:
        return None
    dec, out, i = json.JSONDecoder(), [], i + 1
    while i < len(s):
        while i < len(s) and s[i] in " \t\r\n,":
            i += 1
        if i >= len(s) or s[i] == "]":
            break
        try:
            item, i = dec.raw_decode(s, i)
        except ValueError:
            break   # the cut-off item: drop it
        out.append(item)
    return out


def _normalize_mem0_reply(text):
    """Mem0 expects {"memory": [{"text": ...}, ...]}. Small local models often answer {"memory": ["fact", ...]}
    (Mem0 then crashes: 'str' object has no attribute 'get') or run out of tokens mid-list (Mem0 then drops the
    whole turn). This only rewrites the reply's shape; it never adds or changes a fact.
    Returns (reply, what was fixed or None)."""
    if not isinstance(text, str) or '"memory"' not in text:
        return text, None
    s = text.strip()
    if s.startswith("```"):
        s = s.split("\n", 1)[-1].rsplit("```", 1)[0]
    why = None
    try:
        data = json.loads(s, strict=False)
        items = data.get("memory") if isinstance(data, dict) else data
    except ValueError:
        items, why = _salvage_items(s), "cut-off reply"
    if not isinstance(items, list):
        return text, None
    fixed = []
    for it in items:
        if isinstance(it, str):
            if it.strip():
                fixed.append({"text": it.strip()})
                why = why or "facts as plain strings"
        elif isinstance(it, dict):
            if isinstance(it.get("text"), str):
                fixed.append(it)
            else:
                t = next((v for k in ("fact", "memory", "content", "value") if isinstance(v := it.get(k), str)), None)
                if t:
                    fixed.append({**it, "text": t})
                    why = why or "fact under another key"
    if why is None:
        return text, None
    return json.dumps({"memory": fixed}), why


class Mem0:
    """Mem0 open source (`pip install mem0ai`), default settings: its extraction prompt, its add pipeline and its
    search (semantic + BM25 + entity boost). Swapped: the LLM (`model`) and the embedder (`embedder`).
    One conversation = one user_id. The session date is given to the extractor as a custom instruction, because the
    open-source package has no timestamp parameter (the hosted platform does)."""

    max_tokens = MEM0_MAX_TOKENS   # indexes cached before this setting existed

    def __init__(self, model: str | None = None, embedder: dict | None = None, threshold: float = 0.1,
                 dates: bool = True, max_tokens: int = MEM0_MAX_TOKENS):
        # max_tokens: Mem0's default is 2000. A 7B model that starts repeating itself fills all of it (70 s for one
        # turn, then a JSON error); the facts of one turn fit in far less.
        self.model, self.embedder_conf = model, embedder or {"type": "fastembed"}
        self.threshold, self.dates, self.max_tokens = threshold, dates, max_tokens
        self.units, self.dir = [], None

    @staticmethod
    def unavailable_reason(conf, cfg):
        try:
            import mem0  # noqa: F401
        except ImportError:
            return "needs the Mem0 package: python -m pip install \"mem0ai[nlp]==2.2.1\" (then: python -m spacy download en_core_web_sm)"
        from ragzoo.stages.embedders import embedder_unavailable
        return embedder_unavailable(conf.get("embedder") or {"type": "fastembed"}, cfg)

    def __getstate__(self):
        return {k: v for k, v in self.__dict__.items() if not k.startswith("_")}

    def _client(self):
        key = str(self.dir)
        if key in _open_clients:
            self._reshape_counts = _open_clients[key + "#reshape_counts"]
            return _open_clients[key]
        from mem0 import Memory
        from mem0.embeddings.base import EmbeddingBase
        url, api_key, name = _llm_endpoint(self.model)
        embedder = _MemoryStoreEmbedder(self.embedder_conf)

        class Emb(EmbeddingBase):
            def __init__(self):
                self.config = None

            def embed(self, text, memory_action=None):
                return embedder.vec(text, "query" if memory_action == "search" else "doc")

            def embed_batch(self, texts, memory_action=None):
                return embedder.vecs(texts, "query" if memory_action == "search" else "doc")

        m = Memory.from_config({
            "llm": {"provider": "openai", "config": {"model": name, "openai_base_url": url, "api_key": api_key,
                                                    "max_tokens": self.max_tokens}},
            "embedder": {"provider": "openai", "config": {"api_key": "unused", "embedding_dims": embedder.dim}},
            "vector_store": {"provider": "qdrant", "config": {"collection_name": "zoo", "path": str(self.dir / "qdrant"),
                                                              "embedding_model_dims": embedder.dim, "on_disk": True}},
            "history_db_path": str(self.dir / "history.db"),
        })
        m.embedding_model = Emb()   # also used for entity linking
        if llm_thinks(self.model):
            _disable_reasoning(m.llm.client)
        raw = m.llm.generate_response
        fixes = self._reshape_counts = _open_clients[key + "#reshape_counts"] = {}

        def generate_response(*a, **kw):
            reply, why = _normalize_mem0_reply(raw(*a, **kw))
            if why:
                fixes[why] = fixes.get(why, 0) + 1
            return reply
        m.llm.generate_response = generate_response

        class Handle:   # what _close_all() needs
            def __init__(self, mem):
                self.mem = mem

            def close(self):
                for st in (self.mem.vector_store, getattr(self.mem, "_entity_store", None)):
                    if st is not None and getattr(st, "client", None) is not None:
                        st.client.close()
        _open_clients[key] = m
        _client_closers[key] = Handle(m)
        return m

    def build(self, units, log=None):
        if log is None:
            from ragzoo.runner import stamp as log
        self.units = units
        conf = {"model": self.model, "embedder": self.embedder_conf, "dates": self.dates}
        # settings that change what gets stored; left out at their original values so existing stores keep their key
        if self.max_tokens != MEM0_MAX_TOKENS:
            conf["max_tokens"] = self.max_tokens
        if RESHAPER_VERSION != 1:
            conf["reshaper"] = RESHAPER_VERSION
        self.dir = _store_dir("mem0", conf, units)
        self.by_id = {u.unit_id: u for u in units}
        done = _load_progress(self.dir)
        todo = [u for u in units if u.unit_id not in done]
        if not todo:
            return self
        _ollama_note(log)
        m = self._client()
        first = units[0].text.split(":", 1)[0] if units else ""
        log(f"[mem0] adding {len(todo)} of {len(units)} turns with {self.model} -> {self.dir}")
        t0, failed = time.time(), _load_failed(self.dir)
        seen = _load_reshape_counts(self.dir)   # counts from earlier (stopped) runs of this build
        if done:
            log(f"[mem0] resuming: {len(done)} turns already stored")
        for i, u in enumerate(todo, 1):
            meta = {"turn_ids": u.turn_ids, "session_id": u.session_id, "date": u.t_start or ""}
            prompt = MEM0_INSTRUCTION.format(date=u.t_start) if self.dates and u.t_start else None
            tu = time.time()
            try:
                m.add(_messages(u, first), user_id="conv", metadata=meta, prompt=prompt)
            except Exception as e:   # Mem0's own benchmark logs a failed chunk and goes on; the benchmark does the same and counts it
                failed.append(u.unit_id)
                log(f"[mem0] turn {u.unit_id} failed ({type(e).__name__}: {str(e)[:120]}); skipped")
            done.add(u.unit_id)
            _save_progress(self.dir, done)   # every turn: a stopped run keeps all it finished
            _save_failed(self.dir, failed)
            _save_reshape_counts(self.dir, self._reshape_counts, seen)
            rate = (time.time() - t0) / i
            nfix = sum(self._reshape_counts.values())
            log(f"[mem0] {i}/{len(todo)} {u.unit_id} took {time.time() - tu:.0f}s; avg {rate:.1f}s, "
                f"~{rate * (len(todo) - i) / 60:.0f} min left" + (f", {len(failed)} failed" if failed else "")
                + (f", {nfix} replies reshaped" if nfix else ""))
        _save_progress(self.dir, done)
        _save_failed(self.dir, failed)
        fixes = _save_reshape_counts(self.dir, self._reshape_counts, seen)
        n = len(m.get_all(filters={"user_id": "conv"}, top_k=100000).get("results", []))
        (self.dir / "stats.json").write_text(json.dumps({"turns": len(units), "memories": n, "failed_turns": len(failed),
                                                         "reshaped_replies": fixes}))
        log(f"[mem0] done: {n} memories from {len(units)} turns ({len(failed)} turns failed; "
            f"replies reshaped: {fixes or 'none'})")
        return self

    def search(self, query: str, k: int = 10, filters=None):
        res = self._client().search(query, top_k=k, filters={"user_id": "conv"}, threshold=self.threshold)
        out = []
        for r in res.get("results", []):
            md = r.get("metadata") or {}
            date = md.get("date") or ""
            u = Unit(unit_id=f"mem0:{r['id']}", unit_type="memory", text=r["memory"], turn_ids=list(md.get("turn_ids") or []),
                     session_id=md.get("session_id") or "", speakers=[], t_start=date or None,
                     header=f"[{date}]" if date else "")
            out.append((u, float(r.get("score") or 0.0)))
        return out


def _session_datetime(date_str):
    """Session date -> timezone-aware datetime (time of day kept when the dataset has it)."""
    import re
    from datetime import datetime, timezone
    from ragzoo.stages.dates import parse_date
    d = parse_date(date_str)
    if d is None:
        return datetime(2000, 1, 1, tzinfo=timezone.utc)
    h, mi = 12, 0
    m = re.search(r"(\d{1,2}):(\d{2})\s*(am|pm)?", date_str or "", re.I)
    if m:
        h, mi = int(m.group(1)) % 12 if m.group(3) else int(m.group(1)), int(m.group(2))
        if (m.group(3) or "").lower() == "pm":
            h += 12
    return datetime(d.year, d.month, d.day, min(h, 23), mi, tzinfo=timezone.utc)


def _one_index(node):
    """The JSON schema with every `episode_indices` list held to one entry (a copy; the package's schema is untouched)."""
    if isinstance(node, list):
        return [_one_index(x) for x in node]
    if not isinstance(node, dict):
        return node
    return {k: {**v, "maxItems": 1} if k == "episode_indices" and isinstance(v, dict) and v.get("type") == "array"
            else _one_index(v) for k, v in node.items()}


def _cap_replies(client, cap: int, stats: dict, cut_log=None, one_index: bool = False):
    """Hold every chat request of an AsyncOpenAI client to `cap` output tokens, and count the replies that hit it.
    Done on the client because Graphiti's own max_tokens setting does not reach all its calls: extract_edges always
    asks for 16384, and a 7B model that starts repeating itself then writes until the 10-minute request timeout.
    cut_log: file that gets the start and end of each cut-off reply. one_index: see Graphiti.__init__."""
    raw = client.chat.completions.create

    async def create(*a, **kw):
        kw["max_tokens"] = min(kw.get("max_tokens") or cap, cap)
        js = (kw.get("response_format") or {}).get("json_schema") or {}
        if one_index and js.get("schema"):
            kw["response_format"] = {**kw["response_format"], "json_schema": {**js, "schema": _one_index(js["schema"])}}
        r = await raw(*a, **kw)
        if r.choices and r.choices[0].finish_reason == "length":
            stats["capped"] = stats.get("capped", 0) + 1
            if cut_log:
                text = r.choices[0].message.content or ""
                with open(cut_log, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"turn": stats.get("turn"), "asked_for": js.get("name"), "chars": len(text),
                                        "start": text[:400], "end": text[-400:]}, ensure_ascii=False) + "\n")
        return r
    client.chat.completions.create = create


def _disable_reasoning(client):
    """Ask the server for plain answers from a model that thinks first by default. The thinking counts against the
    reply cap, so with it a capped reply is often empty."""
    raw = client.chat.completions.create

    def create(*a, **kw):
        kw["reasoning_effort"] = "none"
        return raw(*a, **kw)
    client.chat.completions.create = create


def _run_async(coro):
    loop = _open_clients.setdefault("__loop__", asyncio.new_event_loop())
    return loop.run_until_complete(coro)


class Graphiti:
    """Zep's open-source temporal knowledge graph (`pip install "graphiti-core[relate]"`), default settings:
    its extraction and resolution prompts (add_episode) and its out-of-the-box search (graphiti.search: hybrid
    BM25 + vector over facts, reciprocal rank fusion). Each turn is one message episode with the session date as
    reference_time, as in Zep's LoCoMo/LongMemEval setups. Swapped: the LLM (`model`, through its OpenAI-compatible
    client) and the embedder. The graph lives in an embedded database file (Relate, shipped as a graphiti-core
    extra), so no Neo4j server is needed; `db: neo4j` uses a server from env NEO4J_URI / NEO4J_USER / NEO4J_PASSWORD."""

    def __init__(self, model: str | None = None, embedder: dict | None = None, db: str = "relate",
                 temperature: float = 0.0, max_tokens: int = GRAPHITI_MAX_TOKENS, one_episode_index: bool = True,
                 group_filter: bool = False):
        # temperature / max_tokens: Graphiti's defaults (1.0 / 16384) are meant for hosted models; with a 7B local
        # model they produce run-away JSON that fills the output window (minutes per call, then a parse error).
        # Normal replies are a few hundred tokens. A cut-off reply is retried by Graphiti, then the turn is skipped.
        self.model, self.embedder_conf, self.db = model, embedder or {"type": "fastembed"}, db
        # one_episode_index: Graphiti asks which of the episodes in a request each fact came from. The benchmark sends one
        # episode at a time, so [0] is the only right answer, but a 7B model can go on listing numbers without end.
        self.temperature, self.max_tokens, self.one_episode_index = temperature, max_tokens, one_episode_index
        # group_filter: search with Graphiti's group filter. Its keyword query is `group_id:"conv" AND (words of the
        # question)`; Relate ignores the parentheses, so only facts with the question's first word match. A store holds
        # one conversation, so the filter is not needed. Only used when searching: not part of the store key.
        # A Neo4j server can hold other groups and reads the query correctly, so there the filter always stays.
        self.group_filter = group_filter or db != "relate"
        self.units, self.dir, self.episodes = [], None, {}

    @staticmethod
    def unavailable_reason(conf, cfg):
        try:
            import graphiti_core  # noqa: F401
            if conf.get("db", "relate") == "relate":
                import relate  # noqa: F401
        except ImportError:
            return "needs Graphiti: python -m pip install \"graphiti-core[relate]==0.32.1\""
        from ragzoo.stages.embedders import embedder_unavailable
        return embedder_unavailable(conf.get("embedder") or {"type": "fastembed"}, cfg)

    def __getstate__(self):
        return {k: v for k, v in self.__dict__.items() if not k.startswith("_")}

    def _client(self):
        key = str(self.dir)
        if key in _open_clients:
            self._replies = _open_clients[key + "#replies"]
            return _open_clients[key]
        from graphiti_core import Graphiti as G
        from graphiti_core.cross_encoder.client import CrossEncoderClient
        from graphiti_core.embedder.client import EmbedderClient
        from graphiti_core.llm_client.config import LLMConfig
        from graphiti_core.llm_client.openai_generic_client import OpenAIGenericClient
        url, api_key, name = _llm_endpoint(self.model)
        embedder = _MemoryStoreEmbedder(self.embedder_conf)

        class Emb(EmbedderClient):
            async def create(self, input_data):
                return embedder.vec(input_data if isinstance(input_data, str) else " ".join(map(str, input_data)), "doc")

            async def create_batch(self, input_data_list):
                return embedder.vecs(input_data_list, "doc")

        class Rerank(CrossEncoderClient):   # only used by the cross-encoder search recipes, not by graphiti.search
            async def rank(self, query, passages):
                from ragzoo.models import reranker_conf
                from ragzoo.stages import build
                from ragzoo.schema import Unit as U
                rr = build("reranker", {"type": "cross_encoder", **reranker_conf("minilm")})
                us = [U(unit_id=str(i), unit_type="p", text=p, turn_ids=[], session_id="", speakers=[]) for i, p in enumerate(passages)]
                return [(u.text, float(sc)) for u, sc in rr.rerank(query, [(u, 0.0) for u in us])]

        if self.db == "neo4j":
            from graphiti_core.driver.neo4j_driver import Neo4jDriver
            driver = Neo4jDriver(os.environ.get("NEO4J_URI", "bolt://localhost:7687"), os.environ.get("NEO4J_USER", "neo4j"),
                                 os.environ.get("NEO4J_PASSWORD", "password"))
        else:
            from graphiti_core.driver.relate_driver import RelateDriver
            driver = RelateDriver(str(self.dir / "graph.relate"))
        llm = OpenAIGenericClient(LLMConfig(api_key=api_key, model=name, small_model=name, base_url=url,
                                            temperature=self.temperature, max_tokens=self.max_tokens),
                                  max_tokens=self.max_tokens)
        if llm_thinks(self.model):
            _disable_reasoning(llm.client)
        self._replies = _open_clients[key + "#replies"] = {}
        _cap_replies(llm.client, self.max_tokens, self._replies, self.dir / "cut_replies.jsonl", self.one_episode_index)
        g = G(graph_driver=driver, embedder=Emb(), cross_encoder=Rerank(), llm_client=llm)
        _run_async(g.build_indices_and_constraints())

        class Handle:
            def close(self):
                _run_async(g.close())
        _open_clients[key] = g
        _client_closers[key] = Handle()
        return g

    def build(self, units, log=None):
        if log is None:
            from ragzoo.runner import stamp as log
        from graphiti_core.nodes import EpisodeType
        self.units = units
        conf = {"model": self.model, "embedder": self.embedder_conf, "db": self.db, "temperature": self.temperature,
                "max_tokens": self.max_tokens, "cap": "every call"}   # stores from before _cap_replies stay apart
        if self.one_episode_index:   # left out when off, so stores from before this setting keep their key
            conf["one_episode_index"] = True
        self.dir = _store_dir("graphiti", conf, units)
        epath = self.dir / "episodes.json"
        self.episodes = json.loads(epath.read_text()) if epath.exists() else {}
        done = _load_progress(self.dir)
        todo = [u for u in units if u.unit_id not in done]
        if not todo:
            return self
        _ollama_note(log)
        g = self._client()
        log(f"[graphiti] adding {len(todo)} of {len(units)} turns with {self.model} -> {self.dir}")
        t0, failed = time.time(), _load_failed(self.dir)
        for i, u in enumerate(todo, 1):
            tu, cut = time.time(), self._replies.get("capped", 0)
            self._replies["turn"] = u.unit_id
            try:
                res = _run_async(g.add_episode(name=u.unit_id, episode_body=u.text, source=EpisodeType.message,
                                         source_description=f"conversation session {u.session_id}",
                                         reference_time=_session_datetime(u.t_start), group_id="conv"))
                self.episodes[res.episode.uuid] = {"turn_ids": u.turn_ids, "session_id": u.session_id, "date": u.t_start or ""}
            except Exception as e:
                failed.append(u.unit_id)
                log(f"[graphiti] turn {u.unit_id} failed ({type(e).__name__}: {str(e)[:120]}); skipped")
            cut = self._replies.get("capped", 0) - cut
            if cut:
                log(f"[graphiti] turn {u.unit_id}: {cut} replies cut off at {self.max_tokens} tokens")
            done.add(u.unit_id)
            epath.write_text(json.dumps(self.episodes))   # every turn: a stopped run keeps all it finished
            _save_progress(self.dir, done)
            _save_failed(self.dir, failed)
            rate = (time.time() - t0) / i
            log(f"[graphiti] {i}/{len(todo)} {u.unit_id} took {time.time() - tu:.0f}s; avg {rate:.1f}s, "
                f"~{rate * (len(todo) - i) / 60:.0f} min left" + (f", {len(failed)} failed" if failed else ""))
        epath.write_text(json.dumps(self.episodes))
        _save_progress(self.dir, done)
        return self

    def search(self, query: str, k: int = 10, filters=None):
        edges = _run_async(self._client().search(query, group_ids=["conv"] if self.group_filter else None, num_results=k))
        out = []
        for r, e in enumerate(edges):
            src = [self.episodes[x] for x in (e.episodes or []) if x in self.episodes]
            turns = [t for s in src for t in s["turn_ids"]]
            when = " - ".join(x.strftime("%-d %B %Y") if os.name != "nt" else x.strftime("%#d %B %Y")
                              for x in (e.valid_at, e.invalid_at) if x)
            u = Unit(unit_id=f"graphiti:{e.uuid}", unit_type="fact", text=e.fact, turn_ids=list(dict.fromkeys(turns)),
                     session_id=src[0]["session_id"] if src else "", speakers=[], t_start=src[0]["date"] if src else None,
                     header=f"[{when}]" if when else "")
            out.append((u, 1.0 / (r + 1)))
        return out


INDEXES = {"mem0": Mem0, "graphiti": Graphiti}
