"""Custom datasets, dataset adapters and the viewer."""
import json
from pathlib import Path

import pytest

from ragzoo.datasets import custom


def _write(tmp_path, name, conv):
    p = tmp_path / name
    p.write_text(json.dumps(conv) + "\n", encoding="utf-8")
    return p


BASE = {"sessions": [{"turns": [{"speaker": "A", "text": "hi there"}]}]}


def test_custom_dataset_format():
    import tempfile
    from ragzoo.datasets.custom import FormatError, _parse
    from ragzoo.util import ROOT
    corpora, qs, notes = _parse(ROOT / "custom_datasets" / "example.jsonl")
    assert set(corpora) == {"ana-ben", "team-sync"} and len(qs) == 11
    q = next(q for q in qs if q.qid == "ana-ben-q4")
    assert q.evidence == ["S2:4", "S3:4"] and q.evidence_sessions == ["S2", "S3"] and q.qtype == "multi-hop"
    assert not next(q for q in qs if q.qid == "ana-ben-q7").answerable
    assert notes and "no \"evidence\"" in notes[0]   # team-sync q4 has none: retrieval metrics skip it
    d = Path(tempfile.mkdtemp())
    for line, msg in [({"sessions": []}, "non-empty list"),
                      ({"sessions": [{"turns": [{"speaker": "A", "text": "hi"}]}],
                        "questions": [{"question": "q?", "answer": "a", "evidence": ["S1:2"]}]}, "not turn ids")]:
        (d / "bad.jsonl").write_text(json.dumps(line) + "\n")
        try:
            _parse(d / "bad.jsonl")
            raise AssertionError("bad file accepted")
        except FormatError as e:
            assert msg in str(e) and "line 1" in str(e), e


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


def test_locomo_evidence_ids():
    from ragzoo.datasets.locomo import _evidence_id
    assert _evidence_id("D30:05") == "D30:5" and _evidence_id("D:11:26") == "D11:26"
    assert _evidence_id("D10:5:2") == "D10:5" and _evidence_id("D") is None and _evidence_id("D4:6") == "D4:6"


def test_viewer_escapes_ids_and_types(tmp_path):
    from ragzoo import viewer
    src = Path(viewer.__file__).read_text(encoding="utf-8")
    assert "${c}</option>" not in src and "<option>${t}</option>" not in src and "onclick=\"go(" not in src
