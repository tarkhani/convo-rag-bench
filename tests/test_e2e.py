"""End to end, offline: the runner, judge, baselines, resume and leaderboard against the mock LLM server."""
import sys
import threading
from http.server import HTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))


@pytest.fixture()
def cfg(tmp_path):
    import mock_llm
    srv = HTTPServer(("127.0.0.1", 0), mock_llm.H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    from ragzoo.config import load_config
    c = load_config()
    c["backend"] = "local"
    c["backends"]["local"] = {"base_url": f"http://127.0.0.1:{srv.server_port}/v1", "llm": "mock", "api_key_env": None}
    c["judge"] = {"backend": "local", "model": None}
    c["paths"] = {k: tmp_path / k for k in ("data", "cache", "results", "logs", "reports")}
    yield c
    srv.shutdown()


def _plan(cfg, strategies, judge=True):
    from ragzoo import runner
    return runner.plan(cfg, ["example"], strategies, judge=judge)


def test_run_judge_resume_and_report(cfg):
    from ragzoo import report, runner
    jobs = _plan(cfg, ["bm25-baseline~llm", "bm25-baseline", "oracle"])
    assert [j.status for j in jobs] == ["todo"] * 3
    recs = [runner.run_job(cfg, j, log=lambda *a: None) for j in jobs]
    llm, ret, oracle = recs
    assert llm["primary_metric"] == "accuracy" and 0 <= llm["metrics"]["accuracy"] <= 1
    assert "accuracy_answerable" in llm["metrics"] and llm["judge_key"].startswith("mock#")
    assert ret["primary_metric"] == "recall@10" and ret["metrics"]["recall@10"] > 0.5
    assert "recall@10" not in oracle["metrics"] and oracle["metrics"]["context_tokens"] > 0
    assert all(r["key_version"] == 2 and r["qset"] for r in recs)
    # resume: the same plan is done; another judge is a new job
    assert all(j.status == "done" for j in _plan(cfg, ["bm25-baseline~llm"]))
    cfg["judge"]["model"] = "other-judge"
    assert _plan(cfg, ["bm25-baseline~llm"])[0].status == "todo"
    files = report.build(cfg, runner.latest_records(cfg))
    md = files[0].read_text(encoding="utf-8")
    assert "ranked by accuracy" in md and "ranked by recall@10" in md and "leader" in md


def test_judge_check_roundtrip(cfg, tmp_path):
    import csv
    from ragzoo import judgecheck, runner
    rec = runner.run_job(cfg, _plan(cfg, ["bm25-baseline~llm"])[0], log=lambda *a: None)
    out = judgecheck.sample(cfg, [rec["run_id"]], n=8)
    rows = list(csv.DictReader(open(out, encoding="utf-8")))
    assert 0 < len(rows) <= 8
    for r in rows:
        r["human"] = r["judge"]          # people agree with every verdict
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=judgecheck.FIELDS)
        w.writeheader()
        w.writerows(rows)
    assert judgecheck.agree(out)["agreement"] == 1.0


def test_judge_runs_after_all_answers(cfg, monkeypatch):
    """Answer model and judge must not alternate: on one GPU every switch reloads a model."""
    from ragzoo import runner
    from ragzoo.judge import Judge
    from ragzoo.stages.generators import LLMGenerator
    order, answer, judge = [], LLMGenerator.answer, Judge.__call__
    monkeypatch.setattr(LLMGenerator, "answer", lambda self, *a, **k: (order.append("answer"), answer(self, *a, **k))[1])
    monkeypatch.setattr(Judge, "__call__", lambda self, *a, **k: (order.append("judge"), judge(self, *a, **k))[1])
    rec = runner.run_job(cfg, _plan(cfg, ["bm25-baseline~llm"])[0], log=lambda *a: None)
    n = rec["n_questions"]
    assert order == ["answer"] * n + ["judge"] * n and rec["n_scored"] == n


def test_pull_keeps_forced_rerun_once(cfg, monkeypatch):
    from ragzoo import runner
    from ragzoo.remote import kaggle
    from ragzoo.util import read_jsonl, write_jsonl
    old = runner.run_job(cfg, _plan(cfg, ["bm25-baseline"])[0], log=lambda *a: None)
    rerun = {**old, "run_id": "rerun", "created": "2099-01-01T00:00:00+00:00"}

    class Api:
        def kernels_output(self, kid, out, **_):
            write_jsonl(Path(out) / "out" / "results" / "runs" / "x.jsonl", [old, rerun])
            (Path(out) / "out" / "job.json").write_text("{}")
    monkeypatch.setattr(kaggle, "_api", Api)
    monkeypatch.setattr(kaggle, "username", lambda c: "someone")
    kaggle.pull(cfg)
    kaggle.pull(cfg)
    ids = [r["run_id"] for p in (cfg["paths"]["results"] / "runs").glob("*.jsonl") for r in read_jsonl(p)]
    assert sorted(ids) == sorted([old["run_id"], "rerun"])
    assert runner.latest_records(cfg)[0]["run_id"] == "rerun"


def test_wait_survives_a_network_blip(cfg, monkeypatch):
    from ragzoo.remote import kaggle
    replies, pulled = iter([ConnectionError("blip"), "running", ConnectionError("blip"), "complete"]), []

    def status(_):
        r = next(replies)
        if isinstance(r, Exception):
            raise r
        return r
    monkeypatch.setattr(kaggle, "status", status)
    monkeypatch.setattr(kaggle, "pull", pulled.append)
    kaggle.wait_and_pull(cfg, poll_s=0)
    assert len(pulled) == 1


def test_remote_batch_collects_every_command(tmp_path, monkeypatch):
    from ragzoo import cli
    from ragzoo.remote import kaggle
    f, sent, submit = tmp_path / "jobs.txt", [], kaggle.submit

    def fake(cfg, args, models, wait=True):   # collecting is the real code; only the push is replaced
        if kaggle.COLLECT is not None:
            return submit(cfg, args, models, wait)
        sent.append((args, models, cfg["remote"]["kaggle"]["command_timeout_min"]))
    monkeypatch.setattr(kaggle, "submit", fake)
    f.write_text("# comment\nrun -d example -s bm25-baseline --limit 7 --seed 991\n"
                 "zoo run -d example -s oracle --llm qwen2.5-7b --judge --limit 7 --seed 991\n", encoding="utf-8")
    assert cli.main(["remote", "batch", str(f), "--timeout", "42"]) == 0
    (cmds, models, timeout), = sent
    assert [c[4] for c in cmds] == ["bm25-baseline", "oracle"] and timeout == 42
    assert models == ["qwen2.5:7b-instruct", "qwen2.5:14b-instruct"]
