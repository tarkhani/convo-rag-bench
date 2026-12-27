"""Custom-dataset checks, readable errors and the Kaggle bundle: offline, no models."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ragzoo.datasets import custom


def _write(tmp_path, name, conv):
    p = tmp_path / name
    p.write_text(json.dumps(conv) + "\n", encoding="utf-8")
    return p


BASE = {"sessions": [{"turns": [{"speaker": "A", "text": "hi there"}]}]}


@pytest.mark.parametrize("questions, msg", [
    ([{"id": "q1", "question": "a", "answer": "x"}, {"id": "q1", "question": "b", "answer": "y"}], "used twice"),
    ([{"question": "a", "answer": ""}], "is empty"),
    ([{"question": "a", "answer": "x", "evidence": "S1:1"}], "must be a list"),
    ([{"question": "a", "answer": "x", "evidence": ["S1:9"]}], "not turn ids"),
])
def test_custom_rejects_bad_questions(tmp_path, questions, msg):
    p = _write(tmp_path, "bad.jsonl", {**BASE, "questions": questions})
    with pytest.raises(SystemExit) as e:
        custom._parse(p)
    assert msg in str(e.value) and "line 1" in str(e.value)


def test_builtin_name_is_refused_before_copy(tmp_path, monkeypatch):
    monkeypatch.setattr(custom, "ROOT", tmp_path)
    p = _write(tmp_path, "locomo.jsonl", {**BASE, "questions": [{"question": "a", "answer": "x"}]})
    with pytest.raises(SystemExit) as e:
        custom.resolve_arg(str(p))
    assert "built-in" in str(e.value)
    assert not (tmp_path / "custom_datasets" / "locomo.jsonl").exists()


def test_clashing_file_does_not_break_the_registry(tmp_path, monkeypatch, capsys):
    from ragzoo import registry
    d = tmp_path / "custom_datasets"
    d.mkdir()
    _write(d, "qmsum.jsonl", {**BASE, "questions": [{"question": "a", "answer": "x"}]})
    monkeypatch.setattr(custom, "ROOT", tmp_path)
    registry._load.cache_clear()
    try:
        ds = registry.all_of("datasets")
        assert ds["qmsum"]["adapter"] == "qmsum"            # the built-in one wins
        assert "ignored" in capsys.readouterr().err
    finally:
        registry._load.cache_clear()


def test_files_in_the_legacy_folder_are_still_found(tmp_path, monkeypatch, capsys):
    from ragzoo.remote import kaggle
    conv = {**BASE, "questions": [{"question": "a", "answer": "x"}]}
    old, new = tmp_path / custom.LEGACY_CUSTOM_DATASETS_DIR, tmp_path / custom.CUSTOM_DATASETS_DIR
    old.mkdir()
    a, b = _write(old, "a.jsonl", conv), _write(old, "b.jsonl", conv)
    monkeypatch.setattr(custom, "ROOT", tmp_path)
    assert {k: e["path"] for k, e in custom.entries().items()} == {"a": str(a), "b": str(b)}
    assert "move the files to custom_datasets/" in capsys.readouterr().err
    new.mkdir()
    a2 = _write(new, "a.jsonl", conv)
    assert custom.custom_dataset_files(tmp_path) == {"a": a2, "b": b}   # the new folder wins
    monkeypatch.setattr(kaggle, "ROOT", tmp_path)
    (tmp_path / "config.yaml").write_text("backend: local\n")
    cfg = {"paths": {"data": tmp_path / "data", "cache": tmp_path / "cache"},
           "remote": {"kaggle": {"llm": "m", "judge_model": "j"}}}
    files = kaggle._bundle_files(cfg, [["run", "-d", "b", "-s", "bm25-baseline"]])
    assert files["custom_datasets/b.jsonl"] == b and "custom_datasets/a.jsonl" not in files


def test_bad_chunk_settings_give_a_message():
    from ragzoo.stages import build
    with pytest.raises(SystemExit) as e:
        build("segmenter", {"type": "fixed_words", "chunk_size": -5})
    assert "chunk_size must be > 0" in str(e.value)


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


def test_viewer_escapes_ids_and_types(tmp_path):
    from ragzoo import viewer
    src = Path(viewer.__file__).read_text(encoding="utf-8")
    assert "${c}</option>" not in src and "<option>${t}</option>" not in src and "onclick=\"go(" not in src


def test_locomo_evidence_ids():
    from ragzoo.datasets.locomo import _evidence_id
    assert _evidence_id("D30:05") == "D30:5" and _evidence_id("D:11:26") == "D11:26"
    assert _evidence_id("D10:5:2") == "D10:5" and _evidence_id("D") is None and _evidence_id("D4:6") == "D4:6"


def test_ndcg_is_fair_across_chunkings():
    from ragzoo.metrics import retrieval_metrics
    from ragzoo.schema import Unit
    U = lambda i, turns: Unit(f"u{i}", "x", "w " * 5, turns, "S1", [])
    gold = ["t1", "t2", "t3"]
    small = [U(i, [t]) for i, t in enumerate(gold + ["t4", "t5"])]          # one turn per unit
    big = [U(0, gold + ["t4"]), U(1, ["t5"])]                               # one unit holds all gold
    assert retrieval_metrics(small, gold, ["S1"], 10, all_units=small)["ndcg@10"] == 1.0
    assert retrieval_metrics(big, gold, ["S1"], 10, all_units=big)["ndcg@10"] == 1.0
    worse = small[3:] + small[:3]
    assert retrieval_metrics(worse, gold, ["S1"], 10, all_units=small)["ndcg@10"] < 1.0
    assert "session_recall@10" not in retrieval_metrics(small, gold, ["S1"], 10, multi_session=False)


@pytest.mark.parametrize("pred, abst", [
    ("I don't know.", True), ("Unknown", True), ("Not mentioned in the conversation.", True),
    ("The excerpts provide no information about that.", True),
    ("The cause of the fire was unknown to the neighbours, but Ana said it started in the kitchen.", False),
    ("Lisbon", False),
])
def test_abstain_detection(pred, abst):
    from ragzoo.metrics import is_abstain
    assert is_abstain(pred) is abst


def test_f1_keeps_and():
    from ragzoo.metrics import token_f1
    assert token_f1("running and pottery", "running, pottery") < 1.0


def test_report_ranks_only_same_questions_and_pairs(tmp_path):
    from ragzoo import report
    logs = tmp_path / "logs"

    def rec(run_id, qset, acc_by_q, judge="j#1"):
        (logs / run_id).mkdir(parents=True)
        with open(logs / run_id / "items.jsonl", "w") as f:
            for q, v in acc_by_q.items():
                f.write(json.dumps({"qid": q, "metrics": {"accuracy": v}}) + "\n")
        acc = sum(acc_by_q.values()) / len(acc_by_q)
        return {"run_id": run_id, "tag": f"bm25-baseline@{run_id}", "name": "bm25-baseline", "dataset": "locomo",
                "n_questions": len(acc_by_q), "primary_metric": "accuracy", "metrics": {"accuracy": acc},
                "stages": {"segmenter": {"type": "fixed_words"}}, "validity": {"leaderboard_valid": True, "reasons": []},
                "qset": qset, "judge_key": judge, "key_version": 2}

    qs = [f"q{i}" for i in range(40)]
    a = rec("a", "S1", {q: 1.0 for q in qs})
    b = rec("b", "S1", {q: float(i % 2) for i, q in enumerate(qs)})
    c = rec("c", "S2", {q: 1.0 for q in qs[:10]})                          # other questions: own table
    old = {**rec("d", "S1", {q: 1.0 for q in qs}), "key_version": None}    # legacy
    tbs = report.tables({"paths": {"logs": logs}}, [a, b, c, old])
    titles = [t for t, _ in tbs]
    assert len(tbs) == 3 and "Legacy" in titles[-1]
    s1 = next(rows for t, rows in tbs if "set S1" in t)
    assert [r["run_id"] for r in s1] == ["a", "b"] and s1[1]["vs_leader"].startswith("-0.500") and "tie" not in s1[1]["vs_leader"]
    files = report.build({"paths": {"logs": logs, "reports": tmp_path / "reports"}}, [a, b, c, old])
    assert all(p.exists() for p in files)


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
