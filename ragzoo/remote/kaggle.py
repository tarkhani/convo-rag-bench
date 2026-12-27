"""Run benchmark jobs on Kaggle's free GPU notebooks.

  zoo remote setup                          asks for the Kaggle username + API token once (stored in ~/.kaggle)
  zoo run ... --on kaggle   /  zoo sweep <suite> --on kaggle
                                            puts the code + config in a private Kaggle dataset (only when they
                                            changed), pushes a short notebook script that runs the same command on a
                                            GPU with that dataset attached, then downloads the results into results/
  zoo remote batch jobs.txt                 several commands (one per line) in one notebook
  zoo context build ... --on kaggle         same, for context notes (pulled into data/context/)
  zoo remote status | zoo remote pull       check on / fetch a job you did not wait for

Datasets download inside Kaggle (they are public URLs). LLMs run with Ollama on the Kaggle GPU; without --llm the
defaults are config.yaml remote.kaggle (qwen2.5 7B answers, 14B judge).
"""
from __future__ import annotations

import getpass
import hashlib
import json
import os
import shutil
import time
import zipfile
from pathlib import Path

import yaml

from ragzoo.util import GIT_STATE_FILE, ROOT, git_state, read_jsonl, write_jsonl

KDIR = Path.home() / ".kaggle"


def _api():
    if not has_credentials():   # the kaggle package authenticates on import and exits with its own long message
        raise SystemExit("No Kaggle credentials found. Run:  zoo remote setup")
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ModuleNotFoundError as e:
        if e.name and e.name.split(".")[0] == "kaggle":
            raise SystemExit("needs the Kaggle client:  python -m pip install kaggle six")
        raise SystemExit(f"the Kaggle client is installed but cannot load: {e}. "
                         f"Fix:  python -m pip install {e.name.split('.')[0] if e.name else ''}")
    except ImportError as e:
        raise SystemExit(f"the Kaggle client is installed but cannot load: {e}. "
                         f"Try:  python -m pip install -r requirements.txt")
    api = KaggleApi()
    api.authenticate()
    return api


def has_credentials() -> bool:
    return (KDIR / "kaggle.json").exists() or (KDIR / "access_token").exists() or bool(
        os.environ.get("KAGGLE_API_TOKEN") or os.environ.get("KAGGLE_KEY"))


def username(cfg) -> str:
    u = (cfg.get("remote", {}).get("kaggle", {}) or {}).get("username") or os.environ.get("KAGGLE_USERNAME")
    if not u and (KDIR / "kaggle.json").exists():
        u = json.loads((KDIR / "kaggle.json").read_text()).get("username")
    if not u and (KDIR / "ragzoo_user").exists():
        u = (KDIR / "ragzoo_user").read_text().strip()
    if not u:
        raise SystemExit("Kaggle username unknown. Run:  zoo remote setup")
    return u


def setup(cfg):
    print("Kaggle setup. The token stays on this machine (in %s); it is not sent anywhere except Kaggle." % KDIR)
    print("1. Sign in at https://www.kaggle.com, verify your phone number (needed for GPU + internet in notebooks).")
    print("2. Open https://www.kaggle.com/settings/api and click 'Generate New Token' (or 'Create Legacy API Key').")
    user = input("Kaggle username: ").strip()
    token = getpass.getpass("Paste the token or key (input is hidden): ").strip()
    if not user or not token:
        raise SystemExit("nothing entered, setup cancelled")
    KDIR.mkdir(exist_ok=True)
    if token.startswith("{"):                       # pasted the whole kaggle.json
        data = json.loads(token)
        (KDIR / "kaggle.json").write_text(json.dumps(data))
        os.chmod(KDIR / "kaggle.json", 0o600)
    elif len(token) == 32 and all(c in "0123456789abcdef" for c in token.lower()):   # legacy key
        (KDIR / "kaggle.json").write_text(json.dumps({"username": user, "key": token}))
        os.chmod(KDIR / "kaggle.json", 0o600)
    else:                                           # new-style API token
        (KDIR / "access_token").write_text(token)
        os.chmod(KDIR / "access_token", 0o600)
    (KDIR / "ragzoo_user").write_text(user)
    api = _api()
    try:
        api.kernels_list(mine=True, page_size=1)
    except Exception as e:
        raise SystemExit(f"Kaggle rejected the credentials: {e}")
    print(f"OK, signed in as {user}. Now try:  zoo sweep smoke --on kaggle")


def _kaggle_config(cfg) -> str:
    """config.yaml as the Kaggle notebook needs it: Ollama on the notebook's GPU, relative paths."""
    rk = cfg["remote"]["kaggle"]
    conf = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8")) or {}
    conf["backend"] = "local"
    conf.setdefault("backends", {})["local"] = {**conf.get("backends", {}).get("local", {}),
                                                "base_url": "http://127.0.0.1:11434/v1", "llm": rk["llm"], "api_key_env": None}
    conf["judge"] = {**conf.get("judge", {}), "backend": "local", "model": rk["judge_model"]}
    conf["compute"] = {"device": "auto"}
    conf["run"] = {**conf.get("run", {}), "timeout_s": 600}
    conf["paths"] = {"data": "data", "cache": "cache", "results": "results", "logs": "logs", "reports": "reports"}
    return yaml.safe_dump(conf, sort_keys=False)


def _job_datasets(cmds) -> set[str]:
    """Dataset ids the commands use (-d values, and the datasets of `sweep <suite>`)."""
    out = set()
    for c in cmds:
        for i, x in enumerate(c):
            if i and c[i - 1] in ("-d", "--dataset"):
                out.add(Path(x).stem if x.lower().endswith(".jsonl") else x)
        if c and c[0] == "sweep" and len(c) > 1:
            from ragzoo import registry
            try:
                out |= set(registry.get("suites", c[1]).get("datasets", []))
            except SystemExit:
                pass
    return out


def _uses_memory(cmds) -> bool:
    """True when a command runs a memory strategy (mem0 / zep), the only ones that need cache/memory."""
    for c in cmds:
        for i, x in enumerate(c):
            if i and c[i - 1] in ("-s", "--strategy") and x.split("~")[0] in ("mem0", "zep"):
                return True
        if c and c[0] == "sweep" and len(c) > 1:
            from ragzoo import registry
            try:
                if any(s.split("~")[0] in ("mem0", "zep") for s in registry.get("suites", c[1]).get("strategies", [])):
                    return True
            except SystemExit:
                pass
    return False


def normalize_commands(cmds) -> list[list[str]]:
    """`-d path/to/name.jsonl` -> `-d name`: on Kaggle the file is in custom_datasets/, the local path does not exist."""
    out = []
    for c in cmds:
        c = list(c)
        for i in range(1, len(c)):
            if c[i - 1] in ("-d", "--dataset") and c[i].lower().endswith(".jsonl"):
                c[i] = Path(c[i]).stem
        out.append(c)
    return out


def _bundle_files(cfg, cmds=None) -> dict:
    """What the notebook needs, as {path in the bundle: local file or text}: the code, the registry, the config, and
    only the data the commands use: the custom datasets that they name, their stored context notes, and the
    Mem0 / Graphiti stores when they run a memory strategy (reused there, or continued if a build was cut off)."""
    cmds = cmds or []
    used = _job_datasets(cmds)
    files = {}
    for sub in ("ragzoo", "registry"):
        for p in sorted((ROOT / sub).rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts:
                files[p.relative_to(ROOT).as_posix()] = p
    from ragzoo.datasets import custom
    for name, p in custom.custom_dataset_files(ROOT).items():
        if name in used:
            files[f"{custom.CUSTOM_DATASETS_DIR}/{p.name}"] = p
    files["config.yaml"] = _kaggle_config(cfg)
    files[GIT_STATE_FILE] = json.dumps(git_state())   # part of the bundle hash: a new commit is a new upload
    ctx = cfg["paths"]["data"] / "context"
    for ds in sorted(used):
        for p in sorted((ctx / ds).rglob("*.json")) if (ctx / ds).exists() else []:
            files[f"data/context/{p.relative_to(ctx).as_posix()}"] = p
    mem = cfg["paths"]["cache"] / "memory"
    if _uses_memory(cmds) and mem.exists():
        for p in sorted(mem.rglob("*")):
            if p.is_file():
                files[f"cache/memory/{p.relative_to(mem).as_posix()}"] = p
    return files


def _bundle_hash(files: dict) -> str:
    h = hashlib.sha256()
    for name in sorted(files):
        v = files[name]
        h.update(name.encode() + b"\0" + (v.encode() if isinstance(v, str) else v.read_bytes()) + b"\0")
    return h.hexdigest()[:16]


def _dataset_id(cfg) -> str:
    rk = cfg["remote"]["kaggle"]
    return f"{username(cfg)}/{rk.get('dataset_slug') or rk.get('kernel_slug', 'ragzoo-run') + '-code'}"


def upload_code(cfg, api, cmds=None) -> str:
    """Put the bundle in the private Kaggle dataset the notebook reads it from. Uploads only when something
    changed since the last upload; returns the bundle's hash (the notebook checks it got this version)."""
    files = _bundle_files(cfg, cmds)
    digest = _bundle_hash(files)
    did = _dataset_id(cfg)
    mark = cfg["paths"]["cache"] / "kaggle" / "dataset_hash.txt"
    exists = True
    try:
        api.dataset_status(did)
    except Exception:
        exists = False
    if exists and mark.exists() and mark.read_text().strip() == digest:
        print(f"code + data unchanged ({digest}); using dataset {did} as it is")
        return digest
    d = cfg["paths"]["cache"] / "kaggle" / "dataset"
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    with zipfile.ZipFile(d / "ragzoo_bundle.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for name, v in files.items():
            z.writestr(name, v) if isinstance(v, str) else z.write(v, name)
        z.writestr("BUNDLE_HASH", digest)
    marker = f"BUNDLE_{digest}.txt"   # a file named after this version: seeing it listed means Kaggle serves it
    (d / marker).write_text(digest)
    # private working copy: benchmark code (MIT) plus data under their own licences, so no open-data licence is claimed
    (d / "dataset-metadata.json").write_text(json.dumps(
        {"title": did.split("/")[1], "id": did, "licenses": [{"name": "other"}],
         "description": "Private working copy for `zoo --on kaggle` runs: convo-rag-bench code (MIT) and data that keeps "
                        "its own licence. Not for redistribution."}, indent=1))
    mb = (d / "ragzoo_bundle.zip").stat().st_size / 2**20
    print(f"uploading code + data ({mb:.1f} MB, {digest}) to private dataset {did}", flush=True)
    res = (api.dataset_create_version(str(d), version_notes=digest, quiet=True, convert_to_csv=False) if exists
           else api.dataset_create_new(str(d), public=False, quiet=True, convert_to_csv=False))
    err = getattr(res, "error", None)
    if err:
        raise SystemExit(f"Kaggle refused the dataset upload: {err}")
    t0 = time.time()
    while True:   # usable once Kaggle has processed THIS version (the status alone can still describe the old one)
        time.sleep(5)
        try:
            st = str(api.dataset_status(did)).lower()
        except Exception as e:
            st = f"? ({e})"
        if "ready" in st and _has_file(api, did, marker):
            break
        if time.time() - t0 > 600:
            raise SystemExit(f"dataset {did} still not ready after 10 min (status {st}); try again later")
        print(f"[{int(time.time() - t0)}s] dataset: {st}", flush=True)
    mark.write_text(digest)
    print(f"dataset ready after {time.time() - t0:.0f}s")
    return digest


def _has_file(api, did: str, name: str) -> bool:
    """True when the dataset's current version lists `name`. If the client cannot list files, trust the status."""
    try:
        res = api.dataset_list_files(did)
    except Exception:
        return True
    files = getattr(res, "files", None) or getattr(res, "dataset_files", None) or []
    return any(str(getattr(f, "name", None) or getattr(f, "file_name", None) or f).endswith(name) for f in files)


def _merge_memory(src, dst) -> list[str]:
    """Pulled Mem0 / Graphiti stores -> cache/memory. A store replaces the local copy only when it has more turns done."""
    def turns(d):
        p = d / "done.json"
        return len(json.loads(p.read_text())) if p.exists() else -1
    taken = []
    for kind in (src.iterdir() if src.exists() else []):
        for d in (kind.iterdir() if kind.is_dir() else []):
            here = dst / kind.name / d.name
            if turns(d) > turns(here):
                shutil.rmtree(here, ignore_errors=True)
                shutil.copytree(d, here)
                taken.append(f"{kind.name}/{d.name} ({turns(d)} turns done)")
    return taken


def _py_list(cmds) -> str:
    """The commands as a readable Python list, one per line."""
    return "[\n" + "".join(f"    {json.dumps(c)},\n" for c in cmds) + "]"


def _warn_git():
    """Say before a job starts that its results will not be leaderboard-valid (local runs are marked the same way)."""
    g = git_state()
    why = ("this folder is not a git checkout with a commit" if g["commit"] is None else
           f"there are changes that are not committed (on top of {g['commit']})" if g["dirty"] else "")
    if why:
        print(f"WARNING: {why}. The results will be marked not leaderboard-valid. Commit first if you want valid runs.",
              flush=True)


COLLECT = None   # set to a list by `zoo remote batch`: submit() then only records each command


def submit(cfg, args, llm_models: list[str], wait: bool = True):
    """args: one `zoo` command (list of str) or several (list of lists), run one after another in the same notebook."""
    if COLLECT is not None:
        COLLECT.append((args, llm_models))
        return
    if not has_credentials():
        print("No Kaggle credentials yet.")
        setup(cfg)
    api = _api()
    rk = cfg["remote"]["kaggle"]
    user, slug = username(cfg), rk.get("kernel_slug", "ragzoo-run")
    models = list(dict.fromkeys(llm_models))   # Ollama tags to pull in the notebook
    d = cfg["paths"]["cache"] / "kaggle" / "push"
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    cmds = normalize_commands(args if args and isinstance(args[0], list) else [args])
    _warn_git()
    digest = upload_code(cfg, api, cmds)
    tpl = (Path(__file__).parent / "kernel_template.py").read_text(encoding="utf-8")
    (d / "run.py").write_text(tpl.replace("__DATASET__", _dataset_id(cfg)).replace("__HASH__", digest)
                              .replace("__COMMANDS__", _py_list(cmds))
                              .replace("__MODELS__", json.dumps(models))
                              .replace("__TIMEOUT__", str(int(rk.get("command_timeout_min", 180))))
                              .replace("__OLLAMA__", str(rk.get("ollama_version") or "")), encoding="utf-8")
    meta = {"id": f"{user}/{slug}", "title": slug, "code_file": "run.py", "language": "python", "kernel_type": "script",
            "is_private": True, "enable_gpu": bool(rk.get("enable_gpu", True)), "enable_internet": True,
            "dataset_sources": [_dataset_id(cfg)], "competition_sources": [], "kernel_sources": [], "model_sources": []}
    if meta["enable_gpu"]:
        # Ask for T4 x2 by name. With enable_gpu alone, older kaggle clients send the legacy "Gpu" shape (the
        # retired P100), which can sit in "queued" for hours while a notebook started from the website gets a T4.
        meta["machine_shape"] = rk.get("machine_shape") or "NvidiaTeslaT4"
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print(f"pushing job to Kaggle as {user}/{slug} (GPU {meta.get('machine_shape', 'off')}; LLM models: {', '.join(models) or 'none'})")
    res = api.kernels_push(str(d))
    err = getattr(res, "error", None)
    if err:
        raise SystemExit(f"Kaggle refused the job: {err}")
    url = getattr(res, "url", None) or f"https://www.kaggle.com/code/{user}/{slug}"
    print(f"running: {url}")
    if wait:
        return wait_and_pull(cfg)
    print("not waiting. Later:  zoo remote status   then   zoo remote pull")


def status(cfg) -> str:
    api = _api()
    s = api.kernels_status(f"{username(cfg)}/{cfg['remote']['kaggle'].get('kernel_slug', 'ragzoo-run')}")
    st = str(getattr(s, "status", s)).lower().split(".")[-1]
    msg = getattr(s, "failure_message", None) or getattr(s, "failureMessage", None)
    return st + (f" ({msg})" if msg else "")


def wait_and_pull(cfg, poll_s: int = 30):
    t0, last, fails = time.time(), None, 0
    try:
        while True:
            try:
                st, fails = status(cfg), 0
            except Exception as e:   # a network blip must not end a wait of hours; give up after 20 in a row
                fails += 1
                if fails >= 20:
                    raise
                print(f"[{int(time.time() - t0)}s] status check failed ({type(e).__name__}), trying again", flush=True)
                time.sleep(poll_s)
                continue
            if st != last:
                print(f"[{int(time.time() - t0)}s] kaggle: {st}", flush=True)
                last = st
            if any(x in st for x in ("complete", "error", "cancel")):
                break
            time.sleep(poll_s)
    except KeyboardInterrupt:
        print("\nstopped waiting; the job keeps running on Kaggle. Later:  zoo remote pull")
        return
    pull(cfg)
    if "complete" not in st:
        raise SystemExit(f"Kaggle job ended with status {st}. Log: cache/kaggle/out/ (and the notebook page)")


def pull(cfg):
    api = _api()
    kid = f"{username(cfg)}/{cfg['remote']['kaggle'].get('kernel_slug', 'ragzoo-run')}"
    out = cfg["paths"]["cache"] / "kaggle" / "out"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    api.kernels_output(kid, str(out), force=True, quiet=False)
    root = next((p.parent for p in out.rglob("job.json")), out)
    job = json.loads((root / "job.json").read_text()) if (root / "job.json").exists() else {}
    from ragzoo.runner import norm_key
    ids, have = set(), {}   # known run ids, and the newest local result per job (a --force re-run is newer: keep it)
    for p in (cfg["paths"]["results"] / "runs").glob("*.jsonl"):
        for r in read_jsonl(p):
            ids.add(r["run_id"])
            k = norm_key(r["job_key"])
            have[k] = max(have.get(k, ""), r["created"])
    new = []
    for p in sorted((root / "results" / "runs").glob("*.jsonl")) if (root / "results").exists() else []:
        new += [r for r in read_jsonl(p) if r["run_id"] not in ids and r["created"] > have.get(norm_key(r["job_key"]), "")]
    if new:
        write_jsonl(cfg["paths"]["results"] / "runs" / f"{time.strftime('%Y-%m-%d')}.jsonl", new)
    if (root / "context").exists():
        from ragzoo.context import merge_from
        n = merge_from(root / "context", cfg["paths"]["data"] / "context")
        print(f"pulled {n} new context note(s) into data/context/")
    for t in _merge_memory(root / "memory", cfg["paths"]["cache"] / "memory"):
        print(f"pulled memory store {t}")
    if (root / "logs").exists():
        shutil.copytree(root / "logs", cfg["paths"]["logs"], dirs_exist_ok=True)
    print(f"pulled {len(new)} new result(s) from Kaggle" + (f"; job took {job.get('seconds')}s, exit {job.get('returncode')}" if job else ""))
    for r in new:
        m = r["metrics"]
        extra = f"  recall@10={m.get('recall@10')}" if r["primary_metric"] != "recall@10" else ""
        print(f"  {r['dataset']:12} {r['name']:40} {r['primary_metric']}={m.get(r['primary_metric'])}{extra}")
    from ragzoo import report, runner
    files = report.build(cfg, runner.latest_records(cfg))
    if files:
        print(f"report: {files[-1]}")
    failed = [s for s in job.get("steps", []) if s.get("returncode")]
    if failed:
        for s in failed:
            why = "time limit" if s["returncode"] == 124 else f"exit {s['returncode']}"
            print(f"  FAILED on Kaggle ({why}): zoo {' '.join(s['args'])}")
        raise SystemExit(f"{len(failed)} of {len(job['steps'])} Kaggle command(s) failed; finished results were pulled. "
                         f"Logs: {out}")
