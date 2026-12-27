"""Compute device selection: GPU when one is usable, CPU otherwise.

  embeddings + reranker (fastembed / ONNX): CUDA (onnxruntime-gpu) > DirectML (onnxruntime-directml, any Windows GPU) > CPU
  LLM (Ollama): Ollama uses the GPU by itself when it supports it; `zoo doctor` shows what it picked.
Set `compute.device` in config.yaml or pass --device auto|gpu|cpu.
"""
from __future__ import annotations

import json
import platform
import shutil
import subprocess
import urllib.request

GPU_PROVIDERS = ["CUDAExecutionProvider", "DmlExecutionProvider", "ROCMExecutionProvider", "CoreMLExecutionProvider"]


def onnx_available() -> list[str]:
    try:
        import onnxruntime as ort
        return list(ort.get_available_providers())
    except Exception:
        return []


def onnx_providers(pref: str = "auto") -> list[str]:
    av = onnx_available()
    gpu = [p for p in GPU_PROVIDERS if p in av]
    if pref == "cpu":
        return ["CPUExecutionProvider"]
    if pref == "gpu" and not gpu:
        raise SystemExit("--device gpu: no GPU provider in onnxruntime. Run `zoo doctor` to see what to install.")
    return gpu[:1] + ["CPUExecutionProvider"]


def nvidia() -> list[dict]:
    if not shutil.which("nvidia-smi"):
        return []
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        return [dict(zip(["name", "mem_total_mb", "mem_used_mb"], [x.strip() for x in l.split(",")])) for l in out.strip().splitlines()]
    except Exception:
        return []


def windows_gpus() -> list[str]:
    if platform.system() != "Windows":
        return []
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command",
                              "(Get-CimInstance Win32_VideoController).Name"], capture_output=True, text=True, timeout=20).stdout
        return [l.strip() for l in out.splitlines() if l.strip()]
    except Exception:
        return []


def ollama_ps(base="http://localhost:11434") -> list[dict] | None:
    try:
        with urllib.request.urlopen(base + "/api/ps", timeout=3) as r:
            models = json.loads(r.read()).get("models", [])
        return [{"model": m["name"], "gpu_share": round(m.get("size_vram", 0) / m["size"], 2) if m.get("size") else None} for m in models]
    except Exception:
        return None


def summary(pref: str = "auto") -> dict:
    try:
        prov = onnx_providers(pref) if onnx_available() else []
    except SystemExit:
        prov = []
    return {"device_pref": pref, "onnx_provider": prov[0] if prov else None,
            "nvidia": [g["name"] for g in nvidia()] or None}


def doctor(cfg):
    pref = (cfg.get("compute") or {}).get("device", "auto")
    av = onnx_available()
    nv, win = nvidia(), windows_gpus()
    print(f"OS: {platform.system()} {platform.release()}   Python {platform.python_version()}   device setting: {pref}")
    print(f"GPUs seen: {', '.join(win) or (', '.join(g['name'] for g in nv) if nv else 'none')}")
    for g in nv:
        print(f"  NVIDIA {g['name']}: {g['mem_total_mb']} MB VRAM ({g['mem_used_mb']} MB used)")
    print(f"onnxruntime providers: {', '.join(av) or 'onnxruntime not installed'}")
    try:
        use = onnx_providers(pref)[0]
    except SystemExit as e:
        use = str(e)
    print(f"  -> embeddings/reranker will run on: {use}")
    if not [p for p in GPU_PROVIDERS if p in av]:
        if nv:
            print("  tip: NVIDIA GPU found. For GPU embeddings:  python -m pip uninstall -y onnxruntime  then  "
                  "python -m pip install onnxruntime-directml   (or onnxruntime-gpu if you have CUDA 12 + cuDNN 9)")
        elif win and any(k in " ".join(win).lower() for k in ("nvidia", "amd", "radeon", "intel arc", "intel(r) arc")):
            print("  tip: for GPU embeddings on Windows:  python -m pip uninstall -y onnxruntime  then  python -m pip install onnxruntime-directml")
        else:
            print("  no usable GPU for ONNX here; using the CPU (or run on Kaggle:  zoo run ... --target kaggle)")
    ps = ollama_ps()
    if ps is None:
        print("Ollama: not reachable at localhost:11434")
    else:
        print("Ollama: running. Loaded models: " + (", ".join(f"{m['model']} ({int((m['gpu_share'] or 0) * 100)}% on GPU)" for m in ps) or "none"))
