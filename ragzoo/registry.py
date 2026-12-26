"""Loads registry/*.yaml into dicts keyed by id, with 'did you mean' errors."""
from __future__ import annotations

import difflib
from functools import lru_cache

import yaml

from ragzoo.util import ROOT

REG = ROOT / "registry"
SINGULAR = {"datasets": "dataset", "strategies": "strategy", "suites": "suite"}


def yaml_entries(kind: str) -> list[dict]:
    """The entries of registry/<kind>.yaml only (no files from my_datasets/)."""
    data = yaml.safe_load((REG / f"{kind}.yaml").read_text(encoding="utf-8")) or {}
    return data.get(kind, []) or []


@lru_cache(maxsize=None)
def _load(kind: str) -> dict[str, dict]:
    out = {}
    for e in yaml_entries(kind):
        if e["id"] in out:
            raise ValueError(f"duplicate id {e['id']} in {kind}.yaml")
        out[e["id"]] = e
    if kind == "datasets":   # your own files in my_datasets/ (see ragzoo/datasets/custom.py)
        from ragzoo.datasets.custom import entries
        import sys
        for k, e in entries().items():
            if k in out:   # never let one badly named file break every command: skip it and say so
                print(f"note: my_datasets/{k}.jsonl is ignored: it has the same name as a built-in dataset. "
                      f"Rename the file.", file=sys.stderr)
                continue
            out[k] = e
    return out


def all_of(kind: str, include_retired: bool = False) -> dict[str, dict]:
    return {k: v for k, v in _load(kind).items() if include_retired or v.get("status", "active") != "retired"}


def get(kind: str, id_: str) -> dict:
    items = _load(kind)
    if id_ not in items:
        hint = difflib.get_close_matches(id_, items, n=3)
        msg = f"unknown {SINGULAR.get(kind, kind)} '{id_}'."
        if hint:
            msg += f" Did you mean: {', '.join(hint)}?"
        msg += f" Available: {', '.join(items)}"
        raise SystemExit(msg)
    return items[id_]
