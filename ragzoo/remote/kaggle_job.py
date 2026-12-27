"""The job a Kaggle notebook runs (`zoo ... --target kaggle`): set up the GPU machine, run the `zoo` commands in order,
copy results to /kaggle/working/out after each one. Called by the short run.py that `zoo` pushes as the notebook.

Setup: pip packages the commands need, Ollama with the LLMs (GPU 0), embedders / rerankers on GPU 1 when there are
two GPUs. While it runs: timestamped command lines, a [heartbeat] line every 5 minutes with GPU use, and a per-command
time limit so one stalled command cannot use up the whole session.
"""
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request

OUT = "/kaggle/working/out"
OLLAMA_URL = "http://127.0.0.1:11434"
CONTEXT_LENGTH = "16384"   # Mem0's and Graphiti's prompts are far longer than Ollama's default window


def sh(cmd, **kw):
    print("+", cmd if isinstance(cmd, str) else " ".join(cmd), flush=True)
    subprocess.run(cmd, shell=isinstance(cmd, str), **{"check": True, **kw})


def _ollama_generate(body: dict, timeout: int) -> dict:
    request = urllib.request.Request(f"{OLLAMA_URL}/api/generate", data=json.dumps(body).encode())
    return json.loads(urllib.request.urlopen(request, timeout=timeout).read())


def install_packages(commands):
    """The packages the chosen strategies and models need."""
    from ragzoo.stages.memory import GRAPHITI_PACKAGE, MEM0_PACKAGE
    pip = f"{sys.executable} -m pip install -q"
    sh(f"{pip} pyyaml numpy fastembed-gpu wordllama")
    if any(x in ("--embedder", "--reranker") for c in commands for x in c):
        sh(f"{pip} sentence-transformers")   # for models fastembed lacks (e.g. bge-m3)
    strategies = {x.split("~")[0] for c in commands for i, x in enumerate(c) if i and c[i - 1] in ("-s", "--strategy")}
    if "mem0" in strategies:
        sh(f'{pip} "{MEM0_PACKAGE.replace("mem0ai", "mem0ai[nlp]")}" && '
           f"{sys.executable} -m spacy download en_core_web_sm -q", check=False)
    if "zep" in strategies:
        sh(f'{pip} "{GRAPHITI_PACKAGE.replace("graphiti-core", "graphiti-core[relate]")}"', check=False)


def count_gpus() -> int:
    try:
        listing = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout
        return len([l for l in listing.splitlines() if l.strip()])
    except Exception:
        return 0


def start_ollama(llm_models, gpu_count) -> list[str]:
    """Install and start Ollama, pull the LLMs and load each one once. Returns the LLMs that need more than one GPU."""
    from ragzoo.models import LLMS, ONE_GPU_MB, llm_short
    version = os.environ.get("RAGZOO_OLLAMA_VERSION")
    # pciutils lets the installer see the GPU; zstd is needed to unpack Ollama
    sh("apt-get -qq update >/dev/null 2>&1; apt-get -qq install -y zstd pciutils >/dev/null 2>&1; "
       "curl -fsSL https://ollama.com/install.sh | " + (f"OLLAMA_VERSION={version} " if version else "") + "sh")
    # one LLM in GPU memory at a time; with two GPUs Ollama gets GPU 0 and the embedder/reranker GPU 1,
    # so they never compete for memory (that made onnxruntime fail with "Failed to allocate memory")
    env = dict(os.environ, OLLAMA_FLASH_ATTENTION="1", OLLAMA_NUM_PARALLEL="1", OLLAMA_KEEP_ALIVE="2h",
               OLLAMA_MAX_LOADED_MODELS="1", OLLAMA_CONTEXT_LENGTH=CONTEXT_LENGTH)
    multi_gpu_models = [m for m in llm_models if (LLMS.get(llm_short(m)) or {}).get("ram_mb", 0) > ONE_GPU_MB]
    if multi_gpu_models:   # the embedder still runs on GPU 1, in the memory the LLM leaves free
        print(f"{', '.join(multi_gpu_models)} needs more than one GPU: Ollama may use all {gpu_count}", flush=True)
    elif gpu_count >= 2:
        env["CUDA_VISIBLE_DEVICES"] = "0"
    subprocess.Popen(["ollama", "serve"], stdout=open(f"{OUT}/ollama.log", "w"), stderr=subprocess.STDOUT, env=env)
    for _ in range(60):
        try:
            urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=2)
            break
        except Exception:
            time.sleep(2)
    for m in llm_models:
        sh(["ollama", "pull", m])
    for m in llm_models:
        warm_up(m)
    sh("ollama ps; nvidia-smi --query-gpu=name,memory.used --format=csv")
    return multi_gpu_models


def warm_up(model):
    """Load the model on the GPU and measure its prompt speed before the timed run."""
    t = time.time()
    try:
        r = _ollama_generate({"model": model, "prompt": "word " * 1500 + "\nSay ok.", "stream": False,
                              "options": {"num_predict": 4}}, timeout=900)
        speed = r.get("prompt_eval_count", 0) / max(r.get("prompt_eval_duration", 1) / 1e9, 1e-9)
        print(f"warm-up {model}: {time.time() - t:.0f}s total, prompt {speed:.0f} tok/s"
              + ("  WARNING: low prompt speed, the model may be running on the CPU" if speed < 150 else ""), flush=True)
    except Exception as e:
        print(f"warm-up {model} failed after {time.time() - t:.0f}s: {e}", flush=True)


def unload_llms(llm_models):
    """Free the GPU memory Ollama holds, so the next command's embedder/reranker can load."""
    for m in llm_models:
        try:
            _ollama_generate({"model": m, "keep_alive": 0}, timeout=60)
        except Exception:
            pass


def ollama_versions() -> dict:
    """Environment variables recorded in every result: which Ollama and which exact model builds answered."""
    out = {}
    try:
        out["RAGZOO_OLLAMA_VERSION_USED"] = subprocess.run(["ollama", "--version"], capture_output=True,
                                                           text=True).stdout.strip().split()[-1]
        rows = subprocess.run(["ollama", "list"], capture_output=True, text=True).stdout.splitlines()[1:]
        out["RAGZOO_OLLAMA_MODELS"] = json.dumps({r.split()[0]: r.split()[1] for r in rows if len(r.split()) > 1})
    except Exception:
        pass
    return out


def heartbeat(current: dict, started: float):
    """Every 5 minutes: which command is running, for how long, and what the GPUs are doing (so a stall is visible)."""
    while True:
        time.sleep(300)
        try:
            gpu = subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used", "--format=csv,noheader"],
                                 capture_output=True, text=True, timeout=20).stdout.strip().replace("\n", " | ")
        except Exception:
            gpu = "?"
        print(f"{time.strftime('%H:%M:%S')} [heartbeat] {current['command']}: "
              f"{(time.time() - current['since']) / 60:.0f} min; total {(time.time() - started) / 60:.0f} min; GPU {gpu}",
              flush=True)


def copy_outputs(work_dir):
    """Copy what `zoo remote pull` downloads. Done after every command, so finished results survive a cut-off session."""
    sh(f"cp -r {work_dir}/results {work_dir}/logs {work_dir}/reports {OUT}/ 2>/dev/null || true")
    sh(f"rm -rf {OUT}/context; cp -r {work_dir}/data/context {OUT}/context 2>/dev/null || true")
    # Mem0 / Graphiti stores, finished or not: they are downloaded with the results and uploaded with the next job,
    # so a memory build stopped by the time limit continues where it stopped
    sh(f"rm -rf {OUT}/memory; cp -r {work_dir}/cache/memory {OUT}/memory 2>/dev/null || true")


def main(commands, llm_models, timeout_min, work_dir):
    """commands: `zoo` argument lists, run in order. llm_models: Ollama tags to pull. timeout_min: per command (0 = none).
    work_dir: the folder the code bundle was unpacked to. Returns the first non-zero exit code, else 0."""
    os.makedirs(OUT, exist_ok=True)
    started = time.time()
    sh("nvidia-smi || true")
    install_packages(commands)
    gpu_count = count_gpus()
    print(f"{gpu_count} GPU(s)", flush=True)
    multi_gpu_models = start_ollama(llm_models, gpu_count) if llm_models else []
    env = dict(os.environ, RAGZOO_CONFIG=f"{work_dir}/config.yaml", RAGZOO_TARGET="kaggle")
    if llm_models:
        env.update(ollama_versions())
    if gpu_count >= 2:
        env["CUDA_VISIBLE_DEVICES"] = "1"
        print(f"LLMs on {'all GPUs' if multi_gpu_models else 'GPU 0'}, embeddings/reranker on GPU 1", flush=True)

    current = {"command": "setup", "since": time.time()}
    threading.Thread(target=heartbeat, args=(current, started), daemon=True).start()
    exit_code, steps = 0, []
    for i, command in enumerate(commands, 1):
        current.update(command=f"command {i}/{len(commands)}", since=time.time())
        print(f"{time.strftime('%H:%M:%S')} === command {i}/{len(commands)}: zoo {' '.join(command)}", flush=True)
        if llm_models and gpu_count < 2:
            unload_llms(llm_models)
        t = time.time()
        try:
            code = subprocess.run([sys.executable, "-u", "-m", "ragzoo", *command], cwd=work_dir, env=env,
                                  timeout=timeout_min * 60 if timeout_min else None).returncode
        except subprocess.TimeoutExpired:
            print(f"=== command {i} stopped after {timeout_min} min (time limit); finished jobs are kept", flush=True)
            code = 124
        exit_code = exit_code or code
        steps.append({"args": command, "returncode": code, "seconds": round(time.time() - t)})
        copy_outputs(work_dir)
        with open(f"{OUT}/job.json", "w") as f:
            json.dump({"returncode": exit_code, "seconds": round(time.time() - started), "steps": steps}, f)
    print(f"done in {time.time() - started:.0f}s, exit {exit_code}")
    return exit_code
