"""The job a Kaggle notebook runs (`zoo ... --on kaggle`): set up the GPU machine, run the `zoo` commands in order,
copy results to /kaggle/working/out after each one. Called by the short run.py that `zoo` pushes as the notebook.

Setup: pip packages the commands need, Ollama with the LLMs (GPU 0), embedders / rerankers on GPU 1 when there are
two GPUs. While it runs: timestamped command lines, an [alive] line every 5 minutes with GPU use, and a per-command
time limit so one stuck command cannot eat the whole session.
"""
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request

OUT = "/kaggle/working/out"


def sh(cmd, **kw):
    print("+", cmd if isinstance(cmd, str) else " ".join(cmd), flush=True)
    subprocess.run(cmd, shell=isinstance(cmd, str), **{"check": True, **kw})


def main(commands, llm_models, timeout_min, work):
    """commands: `zoo` argument lists, run in order. llm_models: Ollama tags to pull. timeout_min: per command (0 = none).
    work: the folder the code bundle was unpacked to. Returns the first non-zero exit code, else 0."""
    CMDS, LLM_MODELS, CMD_TIMEOUT_MIN, WORK = commands, llm_models, timeout_min, work
    CTX = "16384"   # fits Mem0's and Graphiti's prompts
    from ragzoo.stages.memory import MEM0_PACKAGE, GRAPHITI_PACKAGE
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    sh("nvidia-smi || true")
    sh(f"{sys.executable} -m pip install -q pyyaml numpy fastembed-gpu wordllama")
    if any(x in ("--embedder", "--reranker") for c in CMDS for x in c):
        sh(f"{sys.executable} -m pip install -q sentence-transformers")   # for models fastembed lacks (e.g. bge-m3)
    STRATS = {x.split("~")[0] for c in CMDS for i, x in enumerate(c) if i and c[i - 1] in ("-s", "--strategy")}
    if "mem0" in STRATS:
        sh(f'{sys.executable} -m pip install -q "{MEM0_PACKAGE.replace("mem0ai", "mem0ai[nlp]")}" && {sys.executable} -m spacy download en_core_web_sm -q', check=False)
    if "zep" in STRATS:
        sh(f'{sys.executable} -m pip install -q "{GRAPHITI_PACKAGE.replace("graphiti-core", "graphiti-core[relate]")}"', check=False)
    try:
        N_GPU = len([l for l in subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.splitlines() if l.strip()])
    except Exception:
        N_GPU = 0
    print(f"{N_GPU} GPU(s)", flush=True)
    BIG = []   # LLMs that do not fit on one GPU
    if LLM_MODELS:
        # pciutils lets the installer see the GPU; zstd is needed to unpack Ollama
        sh("apt-get -qq update >/dev/null 2>&1; apt-get -qq install -y zstd pciutils >/dev/null 2>&1; curl -fsSL https://ollama.com/install.sh | "
           + (f"OLLAMA_VERSION={os.environ['RAGZOO_OLLAMA_VERSION']} " if os.environ.get("RAGZOO_OLLAMA_VERSION") else "")
           + "sh")
        # one LLM in GPU memory at a time; with two GPUs Ollama gets GPU 0 and the embedder/reranker GPU 1,
        # so they never compete for memory (that made onnxruntime fail with "Failed to allocate memory")
        # 16k context: Mem0's and Graphiti's prompts are far longer than Ollama's default window
        env_o = dict(os.environ, OLLAMA_FLASH_ATTENTION="1", OLLAMA_NUM_PARALLEL="1", OLLAMA_KEEP_ALIVE="2h",
                     OLLAMA_MAX_LOADED_MODELS="1", OLLAMA_CONTEXT_LENGTH=CTX)
        from ragzoo.models import LLMS, ONE_GPU_MB, llm_short
        BIG = [m for m in LLM_MODELS if (LLMS.get(llm_short(m)) or {}).get("ram_mb", 0) > ONE_GPU_MB]
        if N_GPU >= 2 and not BIG:
            env_o["CUDA_VISIBLE_DEVICES"] = "0"
        elif BIG:   # the embedder still runs on GPU 1, in the memory the LLM leaves free
            print(f"{', '.join(BIG)} needs more than one GPU: Ollama may use all {N_GPU}", flush=True)
        subprocess.Popen(["ollama", "serve"], stdout=open(f"{OUT}/ollama.log", "w"), stderr=subprocess.STDOUT, env=env_o)
        for _ in range(60):
            try:
                urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=2)
                break
            except Exception:
                time.sleep(2)
        for m in LLM_MODELS:
            sh(["ollama", "pull", m])
        # warm up: load each model on the GPU and measure prompt speed before the timed run
        for m in LLM_MODELS:
            body = json.dumps({"model": m, "prompt": "word " * 1500 + "\nSay ok.", "stream": False,
                               "options": {"num_predict": 4}}).encode()
            t = time.time()
            try:
                r = json.loads(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:11434/api/generate", data=body),
                                                      timeout=900).read())
                pe = r.get("prompt_eval_count", 0) / max(r.get("prompt_eval_duration", 1) / 1e9, 1e-9)
                print(f"warm-up {m}: {time.time() - t:.0f}s total, prompt {pe:.0f} tok/s"
                      + ("  << SLOW: model is probably not really on the GPU" if pe < 150 else ""), flush=True)
            except Exception as e:
                print(f"warm-up {m} failed after {time.time() - t:.0f}s: {e}", flush=True)
        sh("ollama ps; nvidia-smi --query-gpu=name,memory.used --format=csv")
    env = dict(os.environ, RAGZOO_CONFIG=f"{WORK}/config.yaml", RAGZOO_WHERE="kaggle")
    if LLM_MODELS:   # recorded in every result: which Ollama and which exact model builds answered
        try:
            env["RAGZOO_OLLAMA_VERSION_USED"] = subprocess.run(["ollama", "--version"], capture_output=True,
                                                               text=True).stdout.strip().split()[-1]
            rows = subprocess.run(["ollama", "list"], capture_output=True, text=True).stdout.splitlines()[1:]
            env["RAGZOO_OLLAMA_MODELS"] = json.dumps({r.split()[0]: r.split()[1] for r in rows if len(r.split()) > 1})
        except Exception:
            pass


    def unload_llms():
        """Free the GPU memory Ollama holds, so the next command's embedder/reranker can load."""
        for m in LLM_MODELS:
            try:
                body = json.dumps({"model": m, "keep_alive": 0}).encode()
                urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:11434/api/generate", data=body), timeout=60).read()
            except Exception:
                pass


    if N_GPU >= 2:
        env["CUDA_VISIBLE_DEVICES"] = "1"
        print(f"LLMs on {'both GPUs' if BIG else 'GPU 0'}, embeddings/reranker on GPU 1", flush=True)

    NOW = {"cmd": "setup", "since": time.time()}


    def heartbeat():
        """Every 5 minutes: which command is running, for how long, and what the GPUs are doing (so a stall is visible)."""
        while True:
            time.sleep(300)
            try:
                gpu = subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used", "--format=csv,noheader"],
                                     capture_output=True, text=True, timeout=20).stdout.strip().replace("\n", " | ")
            except Exception:
                gpu = "?"
            print(f"{time.strftime('%H:%M:%S')} [alive] {NOW['cmd']}: {(time.time() - NOW['since']) / 60:.0f} min; "
                  f"total {(time.time() - t0) / 60:.0f} min; GPU {gpu}", flush=True)


    threading.Thread(target=heartbeat, daemon=True).start()
    rc, steps = 0, []
    for i, cmd in enumerate(CMDS, 1):
        NOW.update(cmd=f"command {i}/{len(CMDS)}", since=time.time())
        print(f"{time.strftime('%H:%M:%S')} === command {i}/{len(CMDS)}: zoo {' '.join(cmd)}", flush=True)
        if LLM_MODELS and N_GPU < 2:
            unload_llms()
        t = time.time()
        try:
            r = subprocess.run([sys.executable, "-u", "-m", "ragzoo", *cmd], cwd=WORK, env=env,
                               timeout=CMD_TIMEOUT_MIN * 60 if CMD_TIMEOUT_MIN else None).returncode
        except subprocess.TimeoutExpired:
            print(f"=== command {i} stopped after {CMD_TIMEOUT_MIN} min (time limit); finished jobs are kept", flush=True)
            r = 124
        rc = rc or r
        steps.append({"args": cmd, "returncode": r, "seconds": round(time.time() - t)})
        # copy after every command so finished results survive if the notebook hits its time limit
        sh(f"cp -r {WORK}/results {WORK}/logs {WORK}/reports {OUT}/ 2>/dev/null || true")
        sh(f"rm -rf {OUT}/context; cp -r {WORK}/data/context {OUT}/context 2>/dev/null || true")
        # Mem0 / Graphiti stores, finished or not: `zoo remote pull` brings them home and the next push sends them
        # back, so a memory build stopped by the time limit continues where it stopped
        sh(f"rm -rf {OUT}/memory; cp -r {WORK}/cache/memory {OUT}/memory 2>/dev/null || true")
        json.dump({"returncode": rc, "seconds": round(time.time() - t0), "steps": steps}, open(f"{OUT}/job.json", "w"))
    print(f"done in {time.time() - t0:.0f}s, exit {rc}")
    return rc
