from __future__ import annotations

from ragzoo import registry
from ragzoo.datasets.base import Dataset
from ragzoo.datasets.custom import Custom
from ragzoo.datasets.locomo import LoCoMo
from ragzoo.datasets.longmemeval import LongMemEval
from ragzoo.datasets.qmsum import QMSum

ADAPTERS: dict[str, type[Dataset]] = {"locomo": LoCoMo, "longmemeval": LongMemEval, "qmsum": QMSum, "custom": Custom}


def adapter_for(dataset_id: str, cfg: dict, params: dict | None = None) -> Dataset:
    entry = registry.get("datasets", dataset_id)
    cls = ADAPTERS.get(entry["adapter"])
    if cls is None:
        raise SystemExit(f"dataset {dataset_id}: no adapter '{entry['adapter']}'")
    return cls(entry, cfg, params)
