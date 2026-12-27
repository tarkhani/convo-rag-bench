"""Config layering: DEFAULTS <- config.yaml (or $RAGZOO_CONFIG) <- config.local.yaml <- .env <- CLI flags."""
from __future__ import annotations

import os
from pathlib import Path

import yaml

from ragzoo.util import ROOT, deep_merge

DEFAULTS = {
    "backend": "local",
    "backends": {"local": {"base_url": "http://localhost:11434/v1", "llm": "qwen2.5:1.5b-instruct", "api_key_env": None}},
    "compute": {"device": "auto"},
    "remote": {"kaggle": {"username": None, "kernel_slug": "ragzoo-run", "enable_gpu": True, "machine_shape": None,
                          "llm": "qwen2.5:7b-instruct", "judge_model": "qwen2.5:14b-instruct", "command_timeout_min": 180}},
    "run": {"seed": 0, "temperature": 0, "timeout_s": 120, "max_tokens": 256},
    "paths": {"data": "data", "cache": "cache", "results": "results", "logs": "logs", "reports": "reports"},
}


def _load_dotenv(path: Path):
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def load_config(backend: str | None = None, device: str | None = None) -> dict:
    path = Path(os.environ.get("RAGZOO_CONFIG", ROOT / "config.yaml"))
    cfg = DEFAULTS
    if path.exists():
        cfg = deep_merge(DEFAULTS, yaml.safe_load(path.read_text(encoding="utf-8")) or {})
    local = ROOT / "config.local.yaml"   # machine-specific settings (git-ignored), e.g. compute.device: cpu
    if local.exists() and "RAGZOO_CONFIG" not in os.environ:
        cfg = deep_merge(cfg, yaml.safe_load(local.read_text(encoding="utf-8")) or {})
    _load_dotenv(ROOT / ".env")
    if backend:
        cfg["backend"] = backend
    if device:
        cfg["compute"] = {**cfg.get("compute", {}), "device": device}
    paths = {}
    for k, v in cfg["paths"].items():
        p = Path(v)
        paths[k] = p if p.is_absolute() else ROOT / p
    cfg["paths"] = paths
    return cfg


def backend_settings(cfg: dict) -> dict:
    name = cfg["backend"]
    if name not in cfg["backends"]:
        raise SystemExit(f"backend '{name}' is not defined in config.yaml (have: {', '.join(cfg['backends'])})")
    b = dict(cfg["backends"][name])
    b["name"] = name
    env = b.get("api_key_env")
    b["api_key"] = os.environ.get(env) if env else None
    return b
