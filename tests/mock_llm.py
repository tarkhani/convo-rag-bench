"""Tiny OpenAI-compatible mock (chat, embeddings, rerank) for testing endpoint stages without any model:
    python tests/mock_llm.py 8765     then point a backend's base_url at http://127.0.0.1:8765/v1
Embeddings are hashed bag-of-words, rerank is word overlap, chat echoes an excerpt line (or 'yes' for judge prompts)."""
import hashlib
import json
import os
import math
import re
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer


def bow(text, dim=256):
    v = [0.0] * dim
    for w in re.findall(r"\w+", text.lower()):
        v[int(hashlib.md5(w.encode()).hexdigest(), 16) % dim] += 1
    n = math.sqrt(sum(x * x for x in v)) or 1
    return [x / n for x in v]


def _fill(sc, words, defs, depth=0):
    if "$ref" in sc:
        sc = defs[sc["$ref"].split("/")[-1]]
    if "anyOf" in sc:
        sc = next((x for x in sc["anyOf"] if x.get("type") != "null"), sc["anyOf"][0])
    t = sc.get("type")
    if t == "object":
        return {k: _fill(v, words, defs, depth + 1) for k, v in sc.get("properties", {}).items()}
    if t == "array":
        n = 2 if depth < 3 else 0
        return [_fill(sc.get("items", {}), words[i:] or words, defs, depth + 1) for i in range(n)]
    if t == "integer":
        return 0 if len(words) < 2 else 1 if depth > 2 else 0
    if t == "number":
        return 0.5
    if t == "boolean":
        return False
    if t == "null":
        return None
    return " ".join(words[:2])


class MockLLMHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path.endswith("/embeddings"):
            out = {"data": [{"index": i, "embedding": bow(t)} for i, t in enumerate(body["input"])]}
        elif self.path.endswith("/rerank"):
            q = set(re.findall(r"\w+", body["query"].lower()))
            out = {"results": [{"index": i, "relevance_score": len(q & set(re.findall(r"\w+", d.lower())))}
                               for i, d in enumerate(body["documents"])]}
        else:
            prompt = body["messages"][-1]["content"]
            system = body["messages"][0]["content"] if len(body["messages"]) > 1 else ""
            rf = body.get("response_format") or {}
            if rf.get("type") == "json_schema":   # Graphiti: a minimal valid answer for the asked schema
                words = re.findall(r"\b[A-Z][a-z]{3,}\b", prompt[-1500:]) or ["Thing", "Other"]
                text = json.dumps(_fill(rf["json_schema"]["schema"], words, rf["json_schema"]["schema"].get("$defs", {})))
            elif "Memory Extractor" in system:   # Mem0 extraction: one memory per new message
                new = prompt.split("## New Messages", 1)[1].split("## ", 1)[0]
                lines = [l.strip() for l in new.splitlines() if ":" in l]
                facts = [l.split(":", 1)[1].strip()[:200] for l in lines]
                kind = len(prompt) % 3 if os.environ.get("MOCK_MALFORMED_REPLIES") else 2   # MOCK_MALFORMED_REPLIES: reply like a small model
                if kind == 0:     # facts as plain strings
                    text = json.dumps({"memory": facts})
                elif kind == 1:   # cut off by the token limit
                    text = json.dumps({"memory": [{"text": f} for f in facts] + [{"text": "x" * 50}]})[:-25]
                else:
                    text = json.dumps({"memory": [{"id": str(i), "text": f} for i, f in enumerate(facts)]})
            elif "Reply with only yes or no" in prompt:
                text = "yes" if len(prompt) % 2 else "no"
            elif "Excerpts:" not in prompt:   # context note: the most frequent capitalised words
                from collections import Counter
                caps = Counter(re.findall(r"\b[A-Z][a-z]{3,}\b", prompt)).most_common(6)
                text = "This part is about " + ", ".join(w for w, _ in caps) + "."
            else:
                excerpt = prompt.split("Excerpts:")[1].split("Question:")[0].strip().splitlines()
                text = excerpt[2][:80] if len(excerpt) > 2 else "I don't know"
            out = {"choices": [{"message": {"content": text}}], "usage": {"prompt_tokens": len(prompt) // 4, "completion_tokens": 5}}
        data = json.dumps(out).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(data)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    HTTPServer(("127.0.0.1", int(sys.argv[1]) if len(sys.argv) > 1 else 8765), MockLLMHandler).serve_forever()
