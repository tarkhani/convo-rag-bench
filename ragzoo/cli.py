"""Command line interface: `zoo <command>`, or `python -m ragzoo <command>`."""
from __future__ import annotations

import argparse
import itertools
import json
import shlex
import sys
from pathlib import Path

from ragzoo import registry
from ragzoo.config import load_config
from ragzoo.metrics import METRIC_LABELS
from ragzoo.util import parse_value, read_jsonl

DESCRIPTION = "Compare retrieval strategies and memory systems on questions over long conversations."

EXAMPLES = """examples:
  zoo list                                               datasets, strategies, chunkers, models, suites
  zoo show bm25-baseline --chunk turns:3                 resolved stage config and tag
  zoo run -d locomo -s bm25-baseline --limit 100         run a strategy on 100 questions
  zoo run -d locomo -s hybrid-rerank --target kaggle     run it on a free Kaggle GPU
  zoo sweep bm25-parameters --dry-run                    job plan of a suite from registry/suites.yaml
  zoo inspect <run_id> --misses                          questions where retrieval missed the gold turns
  zoo browse locomo --question conv-26-q3                one question with its gold turns in context

`zoo <command> --help` lists the options of a command."""

TARGETS = ["local", "kaggle", "pod", "api"]


# ---- parser ----

def _add_target_option(parser):
    parser.add_argument("--target", "--on", dest="target", choices=TARGETS, default="local",
                        help="where every model runs: local (this machine, GPU if possible) | kaggle (free GPU notebook) "
                             "| pod | api (config.yaml backends)")
    parser.add_argument("--no-wait", action="store_true", help="with --target kaggle: submit and return")


def _add_job_options(parser):
    """Options shared by `run` and `sweep`."""
    add = parser.add_argument
    add("--set", action="append", help="stage.param=value, e.g. retriever.k=20")
    add("--chunk", action="append",
        help="chunking, repeatable: words:512 | fullturn:256 | turns:3,max_words=128 (zoo list chunkers)")
    add("--embedder", action="append",
        help="embedding model, repeatable: bge-small | bge-m3 | minilm | wordllama ... (zoo list models)")
    add("--reranker", action="append",
        help="reranker model, repeatable: minilm | jina-tiny | bge-m3 | none ... (zoo list models)")
    add("--llm", action="append", help="answer model, repeatable: qwen2.5-1.5b | qwen2.5-7b ... (turns answering on)")
    add("--top-n", action="append", type=int,
        help="how many retrieved chunks the LLM gets, repeatable (turns answering on)")
    add("--prompt", action="append", choices=["default", "strict"],
        help="answer prompt: default | strict (short answers, says \"I don't know\" instead of guessing)")
    add("--dates", action="append", choices=["on", "off"],
        help="write the real date next to 'yesterday', 'last year' in the chunks")
    add("--evidence-words", "--evidence-tokens", dest="evidence_words", action="append", type=int,
        help="max words of chunks given to the LLM (default 2000)")
    add("--answer-tokens", action="append", type=int, help="max tokens the LLM may answer with")
    add("--judge", action="store_true", help="score answers with the LLM judge (config.yaml judge:)")
    add("--judge-model", help="judge model for --judge (default: config.yaml judge.model)")
    add("--context", action="append", nargs="?", const="on",
        help="LLM note per chunk before indexing: --context (on); --context off --context on compares both")
    add("--context-llm", action="append", help="model that writes the context notes, repeatable (zoo list models)")
    add("--memory-llm", action="append",
        help="model that builds the memory for -s mem0 / -s zep, repeatable (zoo list models)")
    add("--limit", type=int, help="number of questions (stratified sample over question types)")
    add("--question-type", "--type", dest="qtypes", action="append", help="only this question type (repeatable)")
    add("--conversation", "--conv", dest="conv", action="append",
        help="only this conversation / meeting id, e.g. conv-26 (repeatable; ids: zoo browse <dataset>)")
    add("--seed", type=int, help="sample seed for --limit (default config.yaml run.seed)")
    add("--force", action="store_true", help="re-run even if results exist")
    add("--dry-run", action="store_true", help="show the job plan only")
    add("--allow-large", action="store_true", help="allow large dataset downloads (longmemeval-s)")
    _add_target_option(parser)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="zoo", description=DESCRIPTION, epilog=EXAMPLES,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend", help="LLM server from config.yaml backends for a local run (local | pod | api)")
    parser.add_argument("--device", choices=["auto", "gpu", "cpu"],
                        help="device for embeddings and reranking (default: config.yaml compute.device)")
    sub = parser.add_subparsers(dest="cmd", required=True, metavar="<command>")

    def command(name, handler, help):
        p = sub.add_parser(name, help=help, description=help[0].upper() + help[1:] + ".")
        p.set_defaults(handler=handler)
        return p

    p = command("list", cmd_list, "list datasets, strategies, chunkers, models and suites")
    p.add_argument("kind", nargs="?", default="all",
                   choices=["all", "datasets", "strategies", "chunkers", "models", "suites"])

    p = command("show", cmd_show, "print the resolved stage config and tag of a strategy")
    p.add_argument("strategy", help="id or id~variant")
    p.add_argument("--set", action="append", help="stage.param=value, e.g. retriever.k=20")
    p.add_argument("--chunk", help="chunking, e.g. turns:3 (zoo list chunkers)")

    p = command("prepare", cmd_prepare, "download datasets ahead of a run")
    p.add_argument("dataset", nargs="+")
    p.add_argument("--allow-large", action="store_true", help="allow large downloads (longmemeval-s)")

    p = command("run", cmd_run, "run strategies on one or more datasets")
    p.add_argument("-d", "--dataset", action="append", required=True, help="dataset id or JSONL file, repeatable")
    p.add_argument("-s", "--strategy", action="append", required=True, help="id or id~variant, repeatable")
    p.add_argument("--sweep", action="append", help="stage.param=v1,v2,v3 (repeatable)")
    _add_job_options(p)

    p = command("sweep", cmd_run, "run a suite from registry/suites.yaml")
    p.add_argument("suite", help="suite id (zoo list suites)")
    _add_job_options(p)

    p = command("browse", cmd_browse, "show dataset statistics and example questions")
    p.add_argument("dataset")
    p.add_argument("--html", action="store_true", help="write reports/datasets/<dataset>.html and open it")
    p.add_argument("--question", "--q", dest="qid", help="show this question id")
    p.add_argument("--conversation", "--conv", dest="conv", help="only this conversation id")
    p.add_argument("--question-type", "--type", dest="qtype", help="only this question type")
    p.add_argument("-n", type=int, default=0, help="print n example questions with evidence")
    p.add_argument("--max-convs", type=int, help="HTML: only the first N conversations (for large datasets)")
    p.add_argument("--allow-large", action="store_true", help="allow large downloads (longmemeval-s)")

    p = command("context", cmd_context, "build or list context notes (stored in data/context/, reused by runs)")
    p.add_argument("action", choices=["build", "list"])
    p.add_argument("-d", "--dataset", action="append", help="dataset id, repeatable")
    p.add_argument("--context-llm", action="append", help="model that writes the notes (repeatable)")
    p.add_argument("-s", "--strategy", default="bm25-baseline",
                   help="strategy whose default chunking is used without --chunk (default bm25-baseline)")
    p.add_argument("--chunk", action="append", help="chunking to write notes for (repeatable)")
    p.add_argument("--conversation", "--conv", dest="conv", action="append",
                   help="only this conversation / meeting id (repeatable)")
    p.add_argument("--allow-large", action="store_true", help="allow large downloads (longmemeval-s)")
    _add_target_option(p)

    command("doctor", cmd_doctor, "show the GPU / CPU setup and what each stage will run on")

    p = command("remote", cmd_remote, "manage Kaggle jobs: setup | status | pull | batch <file>")
    p.add_argument("action", choices=["setup", "status", "pull", "batch"])
    p.add_argument("file", nargs="?",
                   help="batch: text file with one zoo command per line (e.g. run -d locomo -s dense), run in one notebook")
    p.add_argument("--no-wait", action="store_true", help="batch: submit and return")
    p.add_argument("--timeout", type=int, help="batch: stop any command still running after this many minutes "
                                               "(default config.yaml remote.kaggle.command_timeout_min)")

    p = command("judge", cmd_judge, "check the judge against human labels: sample <run_id...> | evaluate <csv>")
    p.add_argument("action", choices=["sample", "evaluate", "agree"], metavar="{sample,evaluate}")
    p.add_argument("targets", nargs="+", help="sample: run ids; evaluate: the labelled CSV")
    p.add_argument("-n", type=int, default=150, help="sample: number of answers (default 150)")

    command("report", cmd_report, "rebuild reports/leaderboard.{md,csv,html}")

    p = command("inspect", cmd_inspect, "show the per-question log of a run")
    p.add_argument("run_id")
    p.add_argument("--misses", action="store_true", help="only questions with no gold turn in the top 10")
    p.add_argument("-n", type=int, default=10, help="number of questions to print (default 10)")
    return parser


# ---- shared helpers ----

def _overrides(sets):
    out = {}
    for s in sets or []:
        if "=" not in s:
            raise SystemExit(f"--set expects stage.param=value, got '{s}'")
        k, v = s.split("=", 1)
        out[k.strip()] = parse_value(v)
    return out


def _apply_target(args, cfg):
    cfg["target"] = args.target
    if args.target in ("pod", "api"):
        cfg["backend"] = args.target


def _notebook_command(argv) -> list[str]:
    """The command line as the Kaggle notebook runs it: without the options that choose where to run."""
    with_value, out, skip = {"--target", "--on", "--backend", "--device"}, [], False
    for x in argv:
        if skip:
            skip = False
        elif x in with_value:
            skip = True
        elif x != "--no-wait" and x.partition("=")[0] not in with_value:
            out.append(x)
    return out


def _print_plan(jobs):
    for j in jobs:
        extra = f"  ({j.reason})" if j.reason else ""
        print(f"  {j.status:5}  {j.dataset:20} {j.spec.name:50} {j.spec.tag}{extra}")
    todo = sum(j.status == "todo" for j in jobs)
    print(f"{len(jobs)} jobs: {todo} to run, {sum(j.status == 'done' for j in jobs)} done, "
          f"{sum(j.status == 'skip' for j in jobs)} skipped")


def _print_summary(rec):
    m = rec["metrics"]
    keys = [k for k in ("accuracy", "recall@5", "recall@10", "recall@1000tok", "hit@10", "mrr", "ndcg@10",
                        "context_tokens", "f1", "abstain_correct") if k in m]

    def values(scores, names):
        return "  ".join(f"{METRIC_LABELS.get(k, k)}={scores[k]}" for k in names)
    ci = rec.get("ci95")
    print(f"  {rec['primary_metric']} = {m.get(rec['primary_metric'])}" + (f"  (95% CI {ci[0]}-{ci[1]})" if ci else ""))
    print("  " + values(m, keys))
    for g, v in rec["per_group"].items():
        print(f"    {g:28} n={v['n']:4}  " + values(v, [k for k in keys if k in v and k != "context_tokens"]))
    print(f"  latency p50/p95 ms: {rec['latency_ms']['p50']}/{rec['latency_ms']['p95']}   "
          f"index: built {rec['index']['built']}, reused {rec['index']['reused']}   wall {rec['wall_s']}s")


# ---- commands: each takes (args, cfg) and returns the exit code ----

def cmd_doctor(args, cfg):
    from ragzoo.device import doctor
    doctor(cfg)
    return 0


def cmd_remote(args, cfg):
    from ragzoo.remote import kaggle
    if args.action == "setup":
        kaggle.setup(cfg)
    elif args.action == "status":
        print(kaggle.status(cfg))
    elif args.action == "pull":
        kaggle.pull(cfg)
    else:
        _submit_batch(args, cfg)
    return 0


def _submit_batch(args, cfg):
    """Plan every command of the file, then send the ones with work left as a single Kaggle job."""
    from ragzoo.remote import kaggle
    if not args.file:
        raise SystemExit("usage: zoo remote batch <file>   (one zoo command per line, # for comments)")
    commands, models = [], []

    def collect(cfg, command, llms, wait=True):
        commands.append(command)
        models.extend(llms)
    for line in Path(args.file).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            line = line.removeprefix("zoo ").strip()
            print(f"\n## {line}")
            main(shlex.split(line) + ["--target", "kaggle"], submit=collect)
    if not commands:
        print("nothing to run: every job in the file is already done")
        return
    if args.timeout:
        cfg["remote"]["kaggle"]["command_timeout_min"] = args.timeout
    print(f"\n{len(commands)} command(s) in one Kaggle notebook")
    kaggle.submit(cfg, commands, list(dict.fromkeys(models)), wait=not args.no_wait)


def cmd_context(args, cfg):
    from ragzoo import context
    if args.action == "list":
        _list_context_notes(cfg)
        return 0
    example = "zoo context build -d locomo --chunk turns:3 --context-llm qwen2.5-3b"
    if not args.dataset:
        raise SystemExit(f"zoo context build needs -d <dataset>, e.g. {example}")
    from ragzoo import stages
    from ragzoo.datasets import adapter_for
    from ragzoo.models import llm_name_for
    from ragzoo.runner import default_llm
    from ragzoo.spec import model_labels, resolve
    from ragzoo.stages.segmenters import parse_chunk
    _apply_target(args, cfg)
    llms = args.context_llm or [default_llm(cfg)]
    if args.target == "kaggle":
        command = _notebook_command(args.argv)
        if not args.context_llm:
            command += ["--context-llm", llms[0]]
        args.submit(cfg, command, [llm_name_for(m, "local") for m in llms], wait=not args.no_wait)
        return 0
    for ds in args.dataset:
        adapter = adapter_for(ds, cfg)
        adapter.prepare(allow_large=args.allow_large)
        corpora, _ = adapter.load()
        for llm in llms:
            conf = {**context.parse_context("on"), "model": llm}
            for chunk in [parse_chunk(c) for c in args.chunk or []] or [{}]:
                segmenter = resolve(args.strategy, chunk).stages["segmenter"]
                notes = context.ContextNotes(cfg, ds, adapter.data_version(), conf, segmenter)
                todo = []
                for cid, sessions in corpora.items():
                    if not args.conv or cid in args.conv:
                        todo += notes.scopes(cid, sessions, stages.build("segmenter", segmenter).split(sessions))
                stored = sum(k in notes.notes for k, _ in todo)
                chunking = model_labels({"segmenter": segmenter}, only={"segmenter"}).strip()
                print(f"{ds} {chunking} context={context.label(conf)}: {len(todo)} notes needed, {stored} stored")
                notes.build(todo)
    return 0


def _list_context_notes(cfg):
    from ragzoo import context
    from ragzoo.compat import canonical
    from ragzoo.stages.segmenters import chunk_label
    sets = context.list_sets(cfg)
    print("Stored context note sets (data/context/):" if sets else
          "No context notes yet. Build: zoo context build -d locomo --chunk turns:3 --context-llm qwen2.5-3b")
    for folder, m in sets:
        chunking = ""
        if m.get("segmenter"):
            chunking = "chunk=" + chunk_label(canonical({"segmenter": m["segmenter"]})["segmenter"])
        unused = "" if m["level"] == "chunk" else f"  ({m['level']}-level set, no longer used)"
        print(f"  {m['dataset']:12} {context.label(m):16} {m['notes']:6} notes  {chunking}{unused}   {folder.name}")


def cmd_list(args, cfg):
    sections = {"datasets": _list_datasets, "strategies": _list_strategies, "chunkers": _list_chunkers,
                "models": _list_models, "suites": _list_suites}
    for kind, show in sections.items():
        if args.kind in ("all", kind):
            show()
    return 0


def _list_datasets():
    print("Datasets (-d):")
    for d in registry.all_of("datasets").values():
        large = "  [large: needs --allow-large]" if d.get("large") else ""
        print(f"  {d['id']:20} {d['name']}  ~{d.get('download_mb')} MB, {d.get('questions')} questions{large}")


def _list_strategies():
    from ragzoo.spec import resolve
    from ragzoo.stages.segmenters import describe
    print("Strategies (-s id or id~variant):")
    for st in registry.all_of("strategies").values():
        base = resolve(st["id"]).stages
        print(f"  {st['id']:20} {st.get('description', '')}")
        print(f"      {'(base)':17} chunks: {describe(base['segmenter'])}")
        models = []
        if (base["index"].get("embedder") or {}).get("model"):
            models.append(f"embedder {base['index']['embedder']['model']}")
        if (base.get("reranker") or {}).get("model"):
            models.append(f"reranker {base['reranker']['model']}")
        if models:
            print(f"      {'':17} models: {', '.join(models)}")
        for variant, changes in st.get("variants", {}).items():
            bits = []
            if "segmenter" in changes:
                bits.append(f"chunks: {describe(resolve(st['id'] + '~' + variant).stages['segmenter'])}")
            bits += [f"{k}: {json.dumps(v)}" for k, v in changes.items() if k != "segmenter"]
            print(f"      ~{variant:16} {'; '.join(bits)}")


def _list_chunkers():
    from ragzoo.stages.segmenters import CHUNKERS, COMMON
    print("Chunkers (--chunk <name>[:N][,param=value...]; repeat --chunk to compare several):")
    for name, (_, _, what) in CHUNKERS.items():
        print(f"  {name:10} {what}")
    print(f"  {COMMON}")
    print("  e.g. --chunk words:512,overlap=64   --chunk fullturn:256   --chunk turns:3   "
          "--chunk turns:3,max_words=128   --chunk turns:6,stride=3")


def _list_models():
    from ragzoo.models import EMBEDDERS, LLMS, RERANKERS
    print("Models (--embedder / --reranker / --llm; where they run is set only by --target):")
    for title, flag, catalog in (("embedders", "--embedder", EMBEDDERS), ("rerankers", "--reranker", RERANKERS),
                                 ("answer / judge LLMs", "--llm / --judge-model", LLMS)):
        print(f"  {title} ({flag}):")
        for name, e in catalog.items():
            print(f"    {name:12} ~{e['ram_mb']:>5} MB  {e.get('hf') or ''}  {e.get('note', '')}".rstrip())
    print("  Any other Hugging Face id (embedder/reranker) or Ollama tag (llm) also works. "
          "--reranker none turns reranking off.")


def _list_suites():
    print("Suites (zoo sweep <id>):")
    for suite in registry.all_of("suites").values():
        print(f"  {suite['id']:20} {suite.get('description', '')}")


def cmd_show(args, cfg):
    import yaml
    from ragzoo.spec import resolve
    from ragzoo.stages.segmenters import parse_chunk
    spec = resolve(args.strategy, {**_overrides(args.set), **(parse_chunk(args.chunk) if args.chunk else {})})
    print(f"tag: {spec.tag}")
    print(yaml.safe_dump(spec.stages, sort_keys=False))
    return 0


def cmd_prepare(args, cfg):
    from ragzoo.datasets import adapter_for
    for ds in args.dataset:
        adapter = adapter_for(ds, cfg)
        adapter.prepare(allow_large=args.allow_large)
        corpora, questions = adapter.load()
        print(f"{ds}: {len(corpora)} corpora, {len(questions)} questions, data_version {adapter.data_version()}")
    return 0


def cmd_run(args, cfg):
    """`run` and `sweep`: plan the jobs, then run them here or send them to Kaggle."""
    _apply_target(args, cfg)
    _apply_judge(args, cfg)
    use_judge = args.judge or (cfg.get("judge") or {}).get("enabled", False)
    jobs = _plan_jobs(args, cfg, use_judge)
    print("Plan:" + ("  (runs on Kaggle; skip/done reasons below are for this machine)" if args.target == "kaggle" else ""))
    _print_plan(jobs)
    if args.target == "local":
        _warn_heavy_models(jobs)
    if args.dry_run:
        return 0
    if args.target == "kaggle":
        return _submit_run(args, cfg, jobs, use_judge)
    return _run_jobs(args, cfg, jobs)


def _apply_judge(args, cfg):
    judge = dict(cfg.get("judge") or {})
    if args.target in ("pod", "api"):
        judge["backend"] = args.target
    if args.judge_model:
        judge["model"] = args.judge_model
    elif args.target == "kaggle":   # the notebook judges with remote.kaggle.judge_model; plan with the same id
        judge["model"] = cfg["remote"]["kaggle"]["judge_model"]
    cfg["judge"] = judge


def _embedder_axis(names):
    from ragzoo.models import embedder_conf
    return [{"index.embedder": embedder_conf(n)} for n in names or []]


def _reranker_axis(names):
    from ragzoo.models import reranker_conf
    return [{"reranker": reranker_conf(n)} for n in names or []]


def _context_axis(args):
    from ragzoo.context import parse_context
    out = []
    for value in args.context or []:
        conf = parse_context(value)
        llms = args.context_llm if args.context_llm and conf["type"] != "none" else [None]
        out += [{"context": {**conf, **({"model": m} if m else {})}} for m in llms]
    return out


def _plan_jobs(args, cfg, use_judge):
    """Every combination of the repeated options is one set of overrides, crossed with datasets and strategies."""
    from ragzoo import runner
    from ragzoo.stages.segmenters import parse_chunk
    suite = registry.get("suites", args.suite) if args.cmd == "sweep" else {}
    overrides = {**suite.get("settings", {}), **_overrides(args.set)}
    if suite:
        datasets, strategies = suite["datasets"], suite["strategies"]
        limit = args.limit if args.limit is not None else suite.get("limit")
        sweep = suite.get("sweep") or {}
    else:
        datasets, strategies, limit, sweep = args.dataset, args.strategy, args.limit, {}
        for s in args.sweep or []:
            k, v = s.split("=", 1)
            sweep[k] = [parse_value(x) for x in v.split(",")]
    seed = args.seed if args.seed is not None else suite.get("seed", cfg["run"]["seed"])
    axes = [
        [parse_chunk(c) for c in args.chunk or suite.get("chunks") or []],
        _embedder_axis(args.embedder or suite.get("embedders")),
        _reranker_axis(args.reranker or suite.get("rerankers")),
        [{"generator.model": m} for m in args.llm or suite.get("llms") or []],
        [{"index.model": m} for m in args.memory_llm or []],
        _context_axis(args),
        [{"generator.top_n": v} for v in args.top_n or []],
        [{"generator.prompt": v} for v in args.prompt or []],
        [{"generator.max_evidence_tokens": v} for v in args.evidence_words or []],
        [{"generator.max_tokens": v} for v in args.answer_tokens or []],
        [{"segmenter.normalize_dates": v == "on"} for v in args.dates or []],
    ]
    combinations = [{k: v for part in parts for k, v in part.items()}
                    for parts in itertools.product(*[axis or [{}] for axis in axes])]
    return runner.plan(cfg, datasets, strategies, overrides, sweep, limit, seed, args.qtypes, args.force, use_judge,
                       chunks=combinations, convs=args.conv)


def _warn_heavy_models(jobs):
    from ragzoo.models import HEAVY_MB, ram_mb
    heavy = set()
    for j in jobs:
        if j.status != "todo":
            continue
        for kind, conf in (("embedder", j.spec.stages["index"].get("embedder")), ("reranker", j.spec.stages.get("reranker"))):
            name = (conf or {}).get("model")
            if name and (ram_mb(kind, name) or 0) >= HEAVY_MB:
                heavy.add(f"{kind} {name} (~{ram_mb(kind, name)} MB)")
    if heavy:
        print(f"note: heavy for this machine: {', '.join(sorted(heavy))}. It will be slow on CPU; "
              "--target kaggle runs it on a free GPU.")


def _submit_run(args, cfg, jobs, use_judge):
    from ragzoo.models import llm_name_for
    todo = [j.spec.stages for j in jobs if j.status == "todo"]
    if not todo:
        print("nothing to send to Kaggle: every job is already done")
        return 0
    answering = [s for s in todo if s["generator"].get("type") == "llm"]
    names = {s["generator"]["model"] for s in answering}
    names |= {s["context"]["model"] for s in todo if (s.get("context") or {}).get("model")}
    names |= {s["index"]["model"] for s in todo if s["index"].get("type") in ("mem0", "graphiti")}
    llms = sorted({llm_name_for(n, "local") for n in names})
    if answering and use_judge:
        llms.append(llm_name_for(args.judge_model or cfg["remote"]["kaggle"]["judge_model"], "local"))
    args.submit(cfg, _notebook_command(args.argv), llms, wait=not args.no_wait)
    return 0


def _run_jobs(args, cfg, jobs):
    from ragzoo import report, runner
    failed = 0
    for j in jobs:
        if j.status != "todo":
            continue
        try:
            _print_summary(runner.run_job(cfg, j, allow_large=args.allow_large))
        except Exception as e:   # one failing job must not stop a sweep
            failed += 1
            print(f"  FAILED {j.spec.name} on {j.dataset}: {type(e).__name__}: {e}", file=sys.stderr)
    files = report.build(cfg, runner.latest_records(cfg))
    if files:
        print(f"report: {files[-1]}")
    return 1 if failed else 0


def cmd_report(args, cfg):
    from ragzoo import report, runner
    files = report.build(cfg, runner.latest_records(cfg))
    print("\n".join(map(str, files)) or "no results yet")
    return 0


def cmd_browse(args, cfg):
    from ragzoo import viewer
    if args.html:
        out = viewer.build_html(cfg, args.dataset, args.allow_large, args.max_convs)
        print(f"open in a browser: {out}")
        try:
            import webbrowser
            webbrowser.open(out.as_uri())
        except Exception:
            pass
    elif args.qid or args.conv or args.qtype or args.n:
        viewer.print_question(cfg, args.dataset, args.qid, args.conv, args.n or 1, args.qtype)
    else:
        viewer.summary(cfg, args.dataset)
        print(f"\nnext:  zoo browse {args.dataset} --html   (browser viewer)   or   "
              f"zoo browse {args.dataset} -n 3   (examples here)")
    return 0


def cmd_judge(args, cfg):
    from ragzoo import judge_agreement
    if args.action == "sample":
        out = judge_agreement.sample(cfg, args.targets, args.n)
        print(f"wrote {out}: fill the `human` column with 1 (correct) or 0 (wrong), then:  zoo judge evaluate {out}")
        return 0
    r = judge_agreement.evaluate(Path(args.targets[0]))
    print(f"judge vs human labels on {r['n']} answers: agreement {r['agreement']}, Cohen's kappa {r['kappa']}")
    print(f"  marked correct: judge {r['judge_yes_rate']}, human {r['human_yes_rate']}; "
          f"false positives {r['false_positives']}, false negatives {r['false_negatives']}")
    for qtype, agreement in r["by_type"].items():
        print(f"  {qtype:28} agreement {agreement}")
    return 0


def cmd_inspect(args, cfg):
    path = cfg["paths"]["logs"] / args.run_id / "items.jsonl"
    if not path.exists():
        raise SystemExit(f"no log at {path}")
    items = list(read_jsonl(path))
    if args.misses:
        items = [i for i in items if i["metrics"].get("hit@10") == 0.0]
        print(f"{len(items)} questions where no gold turn was in the top 10")
    for it in items[: args.n]:
        print(f"- [{it['qtype']}] {it['question']}\n    gold: {it['gold']}   gold turns: {it['gold_turns']}")
        print(f"    retrieved: {it['retrieved'][:5]}   metrics: { {k: round(v, 3) for k, v in it['metrics'].items()} }")
        if it.get("pred") is not None:
            print(f"    pred: {it['pred']}")
    return 0


def main(argv=None, submit=None):
    """submit: what sends a Kaggle job (default: kaggle.submit); `zoo remote batch` passes one that only collects."""
    for stream in (sys.stdout, sys.stderr):   # an emoji in a dataset must not crash a Windows (cp1252) terminal or pipe
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv)
    if submit is None:
        from ragzoo.remote.kaggle import submit
    args.argv, args.submit = argv, submit
    cfg = load_config(args.backend, args.device)
    if getattr(args, "dataset", None):   # -d path/to/file.jsonl: check it, keep a copy in custom_datasets/
        from ragzoo.datasets.custom import resolve_arg
        args.dataset = ([resolve_arg(x) for x in args.dataset] if isinstance(args.dataset, list)
                        else resolve_arg(args.dataset))
    return args.handler(args, cfg)
