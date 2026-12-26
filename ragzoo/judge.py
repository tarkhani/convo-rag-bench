"""LLM judge for answer accuracy (the LongMemEval / LoCoMo protocol: does the response contain the gold answer?).
Keep the judge model fixed across all runs, or scores are not comparable. Its id goes into every record."""
from __future__ import annotations

from ragzoo.config import backend_settings
from ragzoo.util import post_json, sha

ANSWERABLE = """I will give you a question, a correct answer, and a response from a model.
Reply yes if the response contains the correct answer or is equivalent to it (paraphrases and extra detail are fine;
dates may be written differently). Reply no if the response is wrong, incomplete, or says it does not know.
A relative time ("last year", "yesterday", "seven years") is correct only if, counted from the date of the
conversation it refers to, it gives the same date as the correct answer; if that cannot be worked out, reply no.

Question (asked on {now}): {q}
Correct answer: {gold}
Model response: {pred}

Is the model response correct? Reply with only yes or no."""

UNANSWERABLE = """I will give you a question that cannot be answered from the conversation history, and a response from a model.
Reply yes only if the response declines: it says it does not know, that the information is not available or not
mentioned, or that the question assumes something that did not happen.
Reply no if the response gives any answer to the question, even a plausible or detailed one.

Question: {q}
Model response: {pred}

Does the response decline to answer? Reply with only yes or no."""


PROMPT_SHA = sha(ANSWERABLE + UNANSWERABLE, 8)


def judge_id(cfg) -> str:
    """What scored the answers: model and judge prompt version. Part of every judged job's key, so a different
    judge (or a changed judge prompt) is a different job, never a reused score."""
    from ragzoo.models import llm_name_for, llm_short
    jc = cfg.get("judge") or {}
    b = backend_settings({**cfg, "backend": jc.get("backend") or cfg["backend"]})
    model = llm_name_for(jc["model"], b["name"]) if jc.get("model") else b["llm"]
    return f"{llm_short(model)}#{PROMPT_SHA}"


class Judge:
    def __init__(self, cfg, cache):
        jc = cfg.get("judge") or {}
        b = backend_settings({**cfg, "backend": jc.get("backend") or cfg["backend"]})
        if "POD_ID" in b["base_url"] or "YOUR-" in b["base_url"]:
            raise SystemExit(f"--judge: backend '{b['name']}' base_url is still a placeholder in config.yaml (judge.backend)")
        from ragzoo.models import llm_name_for
        self.b = b
        self.model = llm_name_for(jc["model"], b["name"]) if jc.get("model") else b["llm"]
        self.cache, self.timeout = cache, cfg["run"].get("timeout_s", 120)
        self.id = f"{b['name']}:{self.model}"
        self.key = judge_id(cfg)
        self.calls = 0

    def __call__(self, question, gold, pred, answerable, now=None) -> float:
        prompt = (ANSWERABLE.format(q=question, gold=gold, pred=pred, now=now or "unknown date") if answerable
                  else UNANSWERABLE.format(q=question, pred=pred))
        body = {"model": self.model, "messages": [{"role": "user", "content": prompt}], "temperature": 0, "max_tokens": 5}
        key = sha({"url": self.b["base_url"], **body}, 32)
        hit = self.cache.get(key)
        if hit is None:
            data = post_json(self.b["base_url"].rstrip("/") + "/chat/completions", body, self.b.get("api_key"), self.timeout)
            text = data["choices"][0]["message"]["content"]
            self.calls += 1
            hit = {"text": text}
            self.cache.put(key, hit)
        return 1.0 if hit["text"].strip().lower().startswith("yes") else 0.0
