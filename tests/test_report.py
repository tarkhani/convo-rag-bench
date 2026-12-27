"""Leaderboard grouping and ranking."""
import json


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
    old = {**rec("d", "S1", {q: 1.0 for q in qs}), "key_version": None}    # older scoring version
    tbs = report.tables({"paths": {"logs": logs}}, [a, b, c, old])
    titles = [t for t, _ in tbs]
    assert len(tbs) == 3 and "older scoring version" in titles[-1]
    s1 = next(rows for t, rows in tbs if "set S1" in t)
    assert [r["run_id"] for r in s1] == ["a", "b"] and s1[1]["vs_leader"].startswith("-0.500") and "tie" not in s1[1]["vs_leader"]
    files = report.build({"paths": {"logs": logs, "reports": tmp_path / "reports"}}, [a, b, c, old])
    assert all(p.exists() for p in files)
