"""Command line parsing and output."""
import sys


def test_cli_prints_emoji_on_cp1252(monkeypatch):
    import io
    from ragzoo import cli
    out = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", out)
    cli.main(["list", "suites"])
    print("\U0001f600")
    out.flush()


def test_kaggle_gets_the_command_without_the_local_options(capsys):
    from ragzoo import cli
    sent = []
    argv = ["--device=cpu", "run", "-d", "example", "-s", "oracle", "--llm", "qwen2.5-7b", "--limit", "7", "--seed", "991"]

    def submit(cfg, command, llms, wait=True):
        sent.append((command, llms, wait))
    for target in (["--target", "kaggle"], ["--on", "kaggle"], ["--target=kaggle"]):
        assert cli.main(argv + target + ["--no-wait"], submit=submit) == 0
    assert sent == [(argv[1:], ["qwen2.5:7b-instruct"], False)] * 3
    assert cli.main(argv + ["--target", "kaggle", "--dry-run"], submit=submit) == 0 and len(sent) == 3


def test_former_option_names_still_work():
    from ragzoo.cli import build_parser
    parse = build_parser().parse_args
    old = parse(["run", "-d", "x", "-s", "y", "--evidence-tokens", "9", "--type", "t", "--conv", "c", "--on", "pod"])
    new = parse(["run", "-d", "x", "-s", "y", "--evidence-words", "9", "--question-type", "t", "--conversation", "c",
                 "--target", "pod"])
    assert old == new


def test_every_command_has_help(capsys):
    import pytest
    from ragzoo.cli import build_parser
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--help"])
    text = capsys.readouterr().out
    assert text.startswith("usage: zoo ")
    for name in ("list", "show", "prepare", "run", "sweep", "browse", "context", "doctor", "remote", "judge", "report", "inspect"):
        line = next(l for l in text.splitlines() if l.startswith(f"    {name} ") or l.strip() == name)
        assert len(line.split()) > 2, name
