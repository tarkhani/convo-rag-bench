"""The Kaggle bundle, the pushed notebook script and the job it runs."""


def test_kaggle_bundle_only_takes_what_the_commands_use(tmp_path, monkeypatch):
    from ragzoo.remote import kaggle
    root = tmp_path
    for sub in ("ragzoo", "registry"):
        (root / sub).mkdir()
        (root / sub / "x.py").write_text("x")
    (root / "config.yaml").write_text("backend: local\n")
    (root / "custom_datasets").mkdir()
    for n in ("support", "secret"):
        (root / "custom_datasets" / f"{n}.jsonl").write_text("{}")
    ctx = root / "data" / "context"
    for n in ("support", "locomo"):
        (ctx / n / "k").mkdir(parents=True)
        (ctx / n / "k" / "notes.json").write_text("{}")
    mem = root / "cache" / "memory" / "mem0" / "s"
    mem.mkdir(parents=True)
    (mem / "done.json").write_text("[]")
    monkeypatch.setattr(kaggle, "ROOT", root)
    cfg = {"paths": {"data": root / "data", "cache": root / "cache"},
           "remote": {"kaggle": {"llm": "m", "judge_model": "j"}}}
    cmds = kaggle.normalize_commands([["run", "-d", str(root / "elsewhere" / "support.jsonl"), "-s", "bm25-baseline"]])
    assert cmds == [["run", "-d", "support", "-s", "bm25-baseline"]]
    files = kaggle._bundle_files(cfg, cmds)
    assert "custom_datasets/support.jsonl" in files and "custom_datasets/secret.jsonl" not in files
    assert "data/context/support/k/notes.json" in files and not any(f.startswith("data/context/locomo") for f in files)
    assert not any(f.startswith("cache/memory") for f in files)
    files = kaggle._bundle_files(cfg, [["run", "-d", "locomo", "-s", "mem0~llm"]])
    assert "cache/memory/mem0/s/done.json" in files and "data/context/locomo/k/notes.json" in files


def test_kaggle_runs_carry_the_git_state_of_the_checkout_that_pushed(tmp_path, monkeypatch, capsys):
    import json
    import subprocess
    import pytest
    from ragzoo import util
    from ragzoo.config import load_config
    from ragzoo.remote import kaggle
    repo, remote = tmp_path / "repo", tmp_path / "remote"
    for d in (repo, remote):
        d.mkdir()

    def git(*a):
        return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *a], cwd=repo, check=True,
                              capture_output=True, text=True).stdout.strip()
    try:
        git("init")
    except FileNotFoundError:
        pytest.skip("needs git")
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))   # tmp_path may sit inside another repository
    cfg = load_config()
    monkeypatch.setattr(util, "ROOT", repo)

    def push():
        """What a push from `repo` prints, the bundle's hash, and the git state a run of that bundle records."""
        capsys.readouterr()
        kaggle._warn_git()
        files = kaggle._bundle_files(cfg, [])
        (remote / util.GIT_STATE_FILE).write_text(files[util.GIT_STATE_FILE])
        with monkeypatch.context() as m:
            m.setattr(util, "ROOT", remote)
            state = util.git_state()
        return capsys.readouterr().out, kaggle._bundle_hash(files), state

    out, h0, state = push()
    assert "not a git checkout" in out and state == {"commit": None, "dirty": None}
    (repo / "a.txt").write_text("1")
    git("add", "."); git("commit", "-m", "one")
    out, h1, state = push()
    assert out == "" and state == {"commit": git("rev-parse", "--short", "HEAD"), "dirty": False}
    (repo / "a.txt").write_text("2")
    out, h2, state = push()
    assert "not committed" in out and state["dirty"] is True
    git("commit", "-am", "two")
    out, h3, state2 = push()
    assert out == "" and state2["dirty"] is False and state2["commit"] != state["commit"]
    assert len({h0, h1, h2, h3}) == 4   # an old upload is never reused for a new commit
    (repo / util.GIT_STATE_FILE).write_text(json.dumps({"commit": "old", "dirty": False}))
    assert util.git_state()["commit"] == state2["commit"]   # in a real checkout, git decides, not the file


def test_kernel_script_header_runs_with_pinned_ollama(monkeypatch):
    """config remote.kaggle.ollama_version: the pushed script used os before importing it."""
    import os
    monkeypatch.delenv("RAGZOO_OLLAMA_VERSION", raising=False)
    from ragzoo.util import ROOT
    src = (ROOT / "ragzoo" / "remote" / "kernel_template.py").read_text(encoding="utf-8")
    for k, v in (("COMMANDS", "[]"), ("MODELS", "[]"), ("TIMEOUT", "1"), ("OLLAMA", "0.13.0")):
        src = src.replace(f"__{k}__", v)
    exec(compile(src.split("WORK =")[0], "run.py", "exec"), {})
    assert os.environ.pop("RAGZOO_OLLAMA_VERSION") == "0.13.0"


def test_job_runs_every_command_and_records_the_exit_codes(tmp_path, monkeypatch):
    """The notebook job with every external program replaced: packages, GPU split, Ollama and per-command results."""
    import json
    import subprocess
    from types import SimpleNamespace
    from ragzoo.remote import kaggle_job
    shell, runs, servers = [], [], []

    def run(cmd, **kw):
        if cmd == ["nvidia-smi", "-L"]:
            return SimpleNamespace(stdout="GPU 0: T4\nGPU 1: T4\n")
        if cmd == ["ollama", "--version"]:
            return SimpleNamespace(stdout="ollama version is 0.13.0\n")
        if cmd == ["ollama", "list"]:
            return SimpleNamespace(stdout="NAME ID SIZE\nqwen2.5:7b-instruct abc 4GB\n")
        if "ragzoo" in cmd:
            runs.append((cmd[4:], kw["env"], kw["timeout"]))
            if "dense" in cmd:
                raise subprocess.TimeoutExpired(cmd, kw["timeout"])
            return SimpleNamespace(returncode=0)
        shell.append(cmd if isinstance(cmd, str) else " ".join(cmd))
    monkeypatch.setattr(kaggle_job, "OUT", str(tmp_path / "out"))
    monkeypatch.setattr(kaggle_job, "subprocess", SimpleNamespace(   # this module only: asyncio subclasses the real Popen
        run=run, Popen=lambda cmd, env, **kw: servers.append((cmd, env)), STDOUT=subprocess.STDOUT,
        TimeoutExpired=subprocess.TimeoutExpired))
    monkeypatch.setattr(kaggle_job.urllib.request, "urlopen",
                        lambda *a, **k: SimpleNamespace(read=lambda: b'{"prompt_eval_count": 9, "prompt_eval_duration": 1000}'))
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    commands = [["run", "-d", "example", "-s", "mem0~llm"], ["run", "-d", "example", "-s", "dense"]]
    assert kaggle_job.main(commands, ["qwen2.5:7b-instruct"], 5, "/work") == 124
    assert [r[0] for r in runs] == commands and all(r[2] == 300 for r in runs)
    env = runs[0][1]
    assert env["RAGZOO_TARGET"] == "kaggle" and env["RAGZOO_CONFIG"] == "/work/config.yaml"
    assert env["CUDA_VISIBLE_DEVICES"] == "1" and servers[0][1]["CUDA_VISIBLE_DEVICES"] == "0"
    assert env["RAGZOO_OLLAMA_VERSION_USED"] == "0.13.0" and "abc" in env["RAGZOO_OLLAMA_MODELS"]
    assert any("mem0ai[nlp]==" in s for s in shell) and not any("graphiti" in s for s in shell)
    assert "ollama pull qwen2.5:7b-instruct" in shell
    job = json.loads((tmp_path / "out" / "job.json").read_text())
    assert [s["returncode"] for s in job["steps"]] == [0, 124] and job["returncode"] == 124
    kaggle_job.main([], ["qwen3.6:35b"], 0, "/work")   # larger than one GPU: Ollama may use both
    assert "CUDA_VISIBLE_DEVICES" not in servers[1][1]
