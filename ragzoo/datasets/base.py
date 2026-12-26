"""Dataset adapter base: prepare() downloads once, load() returns corpora + questions in the common schema."""
from __future__ import annotations

import random
import shutil
import urllib.request
from collections import defaultdict
from pathlib import Path

from ragzoo.schema import Question, Session
from ragzoo.util import file_sha


class Dataset:
    def __init__(self, entry: dict, cfg: dict, params: dict | None = None):
        self.entry = entry
        self.id = entry["id"]
        self.params = {**entry.get("params", {}), **(params or {})}
        self.dir: Path = cfg["paths"]["data"] / self.id

    def files(self) -> dict[str, str]:
        """local filename -> url"""
        url = self.entry["url"].format(**self.params)
        return {Path(url.split("?")[0]).name: url}

    def load(self) -> tuple[dict[str, list[Session]], list[Question]]:
        raise NotImplementedError

    def is_prepared(self) -> bool:
        return all((self.dir / f).exists() for f in self.files())

    def prepare(self, allow_large: bool = False, log=print):
        if self.is_prepared():
            return
        if self.entry.get("large") and not allow_large:
            raise SystemExit(f"{self.id} is a large download (~{self.entry.get('download_mb')} MB). "
                             f"Re-run with --allow-large if you want it.")
        self.dir.mkdir(parents=True, exist_ok=True)
        for name, url in self.files().items():
            dest = self.dir / name
            log(f"downloading {self.id}: {url}")
            tmp = dest.with_suffix(dest.suffix + ".part")
            with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f)
            tmp.replace(dest)

    def data_version(self) -> str:
        return "+".join(file_sha(self.dir / f, 8) for f in sorted(self.files()))

    def sample(self, questions: list[Question], limit: int | None, seed: int = 0,
               qtypes: list[str] | None = None) -> list[Question]:
        """Deterministic subset, stratified (round-robin) over question types."""
        qs = [q for q in questions if not qtypes or q.qtype in qtypes]
        if not limit or limit >= len(qs):
            return qs
        rng = random.Random(seed)
        groups = defaultdict(list)
        for q in qs:
            groups[q.qtype].append(q)
        for g in groups.values():
            rng.shuffle(g)
        out, keys = [], sorted(groups)
        while len(out) < limit:
            for k in keys:
                if groups[k] and len(out) < limit:
                    out.append(groups[k].pop())
        return out
