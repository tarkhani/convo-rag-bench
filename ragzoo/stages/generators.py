"""Generators: question + evidence -> answer. `none` = retrieval-only runs.
`llm` calls the OpenAI-compatible endpoint of the current backend (Ollama locally / on Kaggle, the pod, or an API)."""
from __future__ import annotations

import json
import sqlite3
import threading

from ragzoo.util import n_tokens, post_json, sha

PROMPT = """You answer questions about a person's past conversations using only the excerpts below.
Answer in a short phrase. If the excerpts do not contain the answer, reply exactly: I don't know.
Current date: {now}

Excerpts:
{evidence}

Question: {question}
Answer:"""

STRICT = """Answer the question using ONLY the excerpts from past conversations below.
Each excerpt starts with its session id and date. Rules:
- If the excerpts do not clearly contain the answer, reply exactly: I don't know. Never guess or invent.
- For "when" questions give an absolute date. Relative words are resolved against the session date
  (in a session on 8 May 2023, "yesterday" means 7 May 2023, "last year" means 2022). Dates in [brackets] are already resolved.
- Answer in a few words, no explanation.
Current date: {now}

Excerpts:
{evidence}

Question: {question}
Answer:"""

PROMPTS = {"default": PROMPT, "strict": STRICT}

ABSTAIN = "i don't know"


class NoGenerator:
    needs_llm = False

    def __init__(self, **_):
        pass

    def answer(self, question, evidence, now=None):
        return None


class ResponseCache:
    """sqlite cache: identical (endpoint, model, prompt, params) calls are free on re-runs."""

    def __init__(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.execute("create table if not exists r (k text primary key, v text)")
        self.lock = threading.Lock()

    def get(self, k):
        with self.lock:
            row = self.db.execute("select v from r where k=?", (k,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, k, v):
        with self.lock:
            self.db.execute("insert or replace into r values (?,?)", (k, json.dumps(v)))
            self.db.commit()


class LLMGenerator:
    needs_llm = True

    def __init__(self, max_evidence_tokens: int = 2000, top_n: int | None = None, prompt: str = "default",
                 max_tokens: int | None = None, backend=None, run=None, cache=None, model=None):
        self.budget, self.top_n, self.max_tokens = max_evidence_tokens, top_n, max_tokens
        if prompt not in PROMPTS:
            raise SystemExit(f"generator prompt '{prompt}' unknown. Options: {', '.join(PROMPTS)}")
        self.prompt = PROMPTS[prompt]
        self.backend, self.run, self.cache = backend, run or {}, cache
        from ragzoo.models import llm_name_for
        self.model = llm_name_for(model, backend["name"]) if model else backend["llm"]
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0, "cached": 0}

    @staticmethod
    def unavailable_reason(conf, cfg):
        b = cfg["backends"].get(cfg["backend"], {})
        if "POD_ID" in b.get("base_url", "") or "YOUR-" in b.get("base_url", ""):
            return f"backend '{cfg['backend']}' base_url is still a placeholder in config.yaml"
        return None

    def answer(self, question, evidence, now=None):
        parts, used = [], 0
        for u in evidence[: self.top_n] if self.top_n else evidence:
            t = n_tokens(u.index_text)
            if parts and used + t > self.budget:
                break
            parts.append(f"<{u.session_id} {u.t_start or ''}>\n{u.index_text}")
            used += t
        prompt = self.prompt.format(now=now or "unknown", evidence="\n\n".join(parts), question=question)
        body = {"model": self.model, "messages": [{"role": "user", "content": prompt}],
                "temperature": self.run.get("temperature", 0), "max_tokens": self.max_tokens or self.run.get("max_tokens", 256)}
        key = sha({"url": self.backend["base_url"], **body}, 32)
        hit = self.cache.get(key) if self.cache else None
        if hit is not None:
            self.usage["cached"] += 1
            return hit["text"]
        data = post_json(self.backend["base_url"].rstrip("/") + "/chat/completions", body, self.backend.get("api_key"),
                         self.run.get("timeout_s", 120))
        text = data["choices"][0]["message"]["content"].strip()
        u = data.get("usage") or {}
        self.usage["prompt_tokens"] += u.get("prompt_tokens", 0)
        self.usage["completion_tokens"] += u.get("completion_tokens", 0)
        self.usage["calls"] += 1
        if self.cache:
            self.cache.put(key, {"text": text, "usage": u})
        return text


GENERATORS = {"none": NoGenerator, "llm": LLMGenerator}
