from __future__ import annotations

import copy
import hashlib
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_WORD = re.compile(r"\w+", re.UNICODE)


def count_words(text: str) -> int:
    """Cheap token count: whitespace words. Close enough for sizing chunks and budgets."""
    return len(text.split())


def tokenize(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def deep_merge(base: dict, over: dict | None) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict) and "type" not in v:
            out[k] = deep_merge(out[k], v)
        elif isinstance(v, dict) and isinstance(out.get(k), dict) and v.get("type") == out[k].get("type"):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def set_dotted(d: dict, dotted: str, value):
    keys = dotted.split(".")
    cur = d
    for k in keys[:-1]:
        cur = cur.setdefault(k, {})
    cur[keys[-1]] = value


def parse_value(s: str):
    import yaml
    try:
        return yaml.safe_load(s)
    except Exception:
        return s


def sha(obj, n: int = 8) -> str:
    blob = obj if isinstance(obj, (bytes, str)) else json.dumps(obj, sort_keys=True, default=str)
    if isinstance(blob, str):
        blob = blob.encode()
    return hashlib.sha256(blob).hexdigest()[:n]


def file_sha(path: Path, n: int = 12) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


GIT_STATE_FILE = "GIT_STATE.json"   # in the bundle sent to Kaggle: the state of the checkout that pushed the job


def git_state() -> dict:
    """Commit and dirty flag of this checkout. Code sent to a remote machine is no checkout: it carries the state of
    the one that sent it in GIT_STATE_FILE."""
    g = _checkout_state()
    p = ROOT / GIT_STATE_FILE
    if g["commit"] is None and p.exists():
        sent = json.loads(p.read_text(encoding="utf-8"))
        return {"commit": sent.get("commit"), "dirty": sent.get("dirty")}
    return g


def _checkout_state() -> dict:
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=5)
        if commit.returncode != 0:
            return {"commit": None, "dirty": None}
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True, timeout=5)
        return {"commit": commit.stdout.strip(), "dirty": bool(dirty.stdout.strip())}
    except Exception:
        return {"commit": None, "dirty": None}


def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")


def read_jsonl(path: Path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def post_json(url: str, body: dict, api_key: str | None = None, timeout: float = 120, retries: int = 3) -> dict:
    """POST JSON to a model server and return the parsed reply. Retries timeouts, dropped connections, 429 and 5xx
    (a long run should survive one transient error); a server that is not there fails at once with a readable message."""
    import time
    import urllib.error
    import urllib.request
    data = json.dumps(body).encode()
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
        if api_key:
            req.add_header("Authorization", f"Bearer {api_key}")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or attempt == retries:
                detail = e.read()[:300].decode("utf-8", "replace")
                raise RuntimeError(f"{url}: HTTP {e.code} {e.reason}: {detail}") from None
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            reason = getattr(e, "reason", e)
            if isinstance(reason, ConnectionRefusedError):
                hint = " (is Ollama running? start it with `ollama serve`)" if ":11434" in url else ""
                raise RuntimeError(f"cannot reach {url}: connection refused{hint}") from None
            if attempt == retries:
                raise RuntimeError(f"{url}: {reason} (after {retries + 1} tries)") from None
        time.sleep(2 * 3 ** attempt)
    raise AssertionError("unreachable")
