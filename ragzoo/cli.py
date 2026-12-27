"""Command line.  python -m ragzoo <command>   (or zoo.bat <command> on Windows)

  list [datasets|strategies|suites]     available components
  show bm25-baseline --chunk turns:3    resolved stage config + tag
  prepare locomo                        download a dataset once
  run -d locomo -s bm25-baseline --limit 100 --chunk turns:3 --chunk fullturn:256
  list chunkers                         chunking choices for --chunk
  sweep quick [--dry-run]               run a suite from registry/suites.yaml
  report                                rebuild reports/leaderboard.{md,csv,html}
  inspect <run_id> [--misses]           per-question view of a run
  browse locomo [--html]                look at a dataset: summary, or an HTML viewer in reports/datasets/
  browse locomo --q conv-26-q3          one question with its gold evidence turns in context
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ragzoo import registry
from ragzoo.config import load_config
from ragzoo.util import parse_value, read_jsonl


def _overrides(sets):
    out = {}
    for s in sets or []:
        if "=" not in s:
            raise SystemExit(f"--set expects stage.param=value, got '{s}'")
        k, v = s.split("=", 1)
        out[k.strip()] = parse_value(v)
    return out


def _print_plan(jobs):
    for j in jobs:
        extra = f"  ({j.reason})" if j.reason else ""
        print(f"  {j.status:5}  {j.dataset:20} {j.spec.name:50} {j.spec.tag}{extra}")
    todo = sum(j.status == "todo" for j in jobs)
    print(f"{len(jobs)} jobs: {todo} to run, {sum(j.status == 'done' for j in jobs)} done, "
          f"{sum(j.status == 'skip' for j in jobs)} skipped")


def _summary(rec):
    m = rec["metrics"]
    keys = [k for k in ("accuracy", "recall@5", "recall@10", "recall@1000tok", "hit@10", "mrr", "ndcg@10", "context_tokens", "f1", "abstain_correct") if k in m]
    ci = rec.get("ci95")
    print(f"  {rec['primary_metric']} = {m.get(rec['primary_metric'])}" + (f"  (95% CI {ci[0]}-{ci[1]})" if ci else ""))
    print("  " + "  ".join(f"{k}={m[k]}" for k in keys))
    for g, v in rec["per_group"].items():
        print(f"    {g:28} n={v['n']:4}  " + "  ".join(f"{k}={v[k]}" for k in keys if k in v and k != "context_tokens"))
    print(f"  latency p50/p95 ms: {rec['latency_ms']['p50']}/{rec['latency_ms']['p95']}   "
          f"index: built {rec['index']['built']}, reused {rec['index']['reused']}   wall {rec['wall_s']}s")


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):   # an emoji in a dataset must not crash a Windows (cp1252) terminal or pipe
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    p = argparse.ArgumentParser(prog="ragzoo", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backend", help="override config.yaml backend (local|pod|api)")
    p.add_argument("--device", choices=["auto", "gpu", "cpu"], help="embeddings/reranker device (default: config compute.device = auto)")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("list"); s.add_argument("kind", nargs="?", default="all", choices=["all", "datasets", "strategies", "chunkers", "models", "suites"])
    s = sub.add_parser("show"); s.add_argument("strategy"); s.add_argument("--set", action="append"); s.add_argument("--chunk")
    s = sub.add_parser("prepare"); s.add_argument("dataset", nargs="+"); s.add_argument("--allow-large", action="store_true")

    for name in ("run", "sweep"):
        s = sub.add_parser(name)
        if name == "run":
            s.add_argument("-d", "--dataset", action="append", required=True, help="repeatable")
            s.add_argument("-s", "--strategy", action="append", required=True, help="id or id~variant, repeatable")
            s.add_argument("--sweep", action="append", help="stage.param=v1,v2,v3 (repeatable)")
        else:
            s.add_argument("suite")
        s.add_argument("--set", action="append", help="stage.param=value, e.g. retriever.k=20")
        s.add_argument("--chunk", action="append", help="chunking, repeatable: words:512 | fullturn:256 | turns:3,max_words=128 (zoo list chunkers)")
        s.add_argument("--embedder", action="append", help="embedding model, repeatable: bge-small | bge-m3 | minilm | wordllama ... (zoo list models)")
        s.add_argument("--reranker", action="append", help="reranker model, repeatable: minilm | jina-tiny | bge-m3 | none ... (zoo list models)")
        s.add_argument("--llm", action="append", help="answer model, repeatable: qwen2.5-1.5b | qwen2.5-7b ... (turns answering on)")
        s.add_argument("--top-n", action="append", type=int, help="how many retrieved chunks the LLM gets, repeatable (turns answering on)")
        s.add_argument("--prompt", action="append", choices=["default", "strict"], help="answer prompt: default | strict (says I don't know, short)")
        s.add_argument("--dates", action="append", choices=["on", "off"], help="write real dates next to 'yesterday', 'last year'...")
        s.add_argument("--evidence-tokens", action="append", type=int, help="max words of chunks given to the LLM (default 2000)")
        s.add_argument("--answer-tokens", action="append", type=int, help="max tokens the LLM may answer with")
        s.add_argument("--judge-model", help="judge model for --judge (default: config.yaml judge.model)")
        s.add_argument("--context", action="append", nargs="?", const="on",
                       help="LLM note per chunk before indexing: --context (on); --context off --context on compares both")
        s.add_argument("--context-llm", action="append", help="model that writes the context notes, repeatable (zoo list models)")
        s.add_argument("--memory-llm", action="append", help="model that builds the memory for -s mem0 / -s zep, repeatable (zoo list models)")
        s.add_argument("--limit", type=int, help="number of questions (stratified sample over question types)")
        s.add_argument("--type", dest="qtypes", action="append", help="only this question type (repeatable)")
        s.add_argument("--conv", action="append", help="only this conversation / meeting id, e.g. conv-26 (repeatable; ids: zoo browse <dataset>)")
        s.add_argument("--seed", type=int, help="sample seed for --limit (default config.yaml run.seed)")
        s.add_argument("--force", action="store_true", help="re-run even if results exist")
        s.add_argument("--dry-run", action="store_true", help="show the job plan only")
        s.add_argument("--allow-large", action="store_true", help="allow big dataset downloads (longmemeval-s)")
        s.add_argument("--judge", action="store_true", help="score answers with the LLM judge (config.yaml judge:)")
        s.add_argument("--on", choices=["local", "kaggle", "pod", "api"], default="local",
                       help="where every model runs: local (this machine, GPU if possible) | kaggle (free GPU notebook) | pod | api (config.yaml backends)")
        s.add_argument("--no-wait", action="store_true", help="with --on kaggle: submit and return")

    s = sub.add_parser("browse", help="look at a dataset")
    s.add_argument("dataset")
    s.add_argument("--html", action="store_true", help="write reports/datasets/<dataset>.html and print its path")
    s.add_argument("--q", dest="qid", help="show this question id")
    s.add_argument("--conv", help="only this conversation id")
    s.add_argument("--type", dest="qtype", help="only this question type")
    s.add_argument("-n", type=int, default=0, help="print n example questions with evidence")
    s.add_argument("--max-convs", type=int, help="HTML: only the first N conversations (for big datasets)")
    s.add_argument("--allow-large", action="store_true")

    s = sub.add_parser("context", help="contextual notes: build | list   (stored in data/context/, reused by runs)")
    s.add_argument("action", choices=["build", "list"])
    s.add_argument("-d", "--dataset", action="append", help="which datasets (repeatable)")
    s.add_argument("--context-llm", action="append", help="model that writes the notes (repeatable)")
    s.add_argument("-s", "--strategy", default="bm25-baseline", help="whose default chunking, if no --chunk (default bm25-baseline)")
    s.add_argument("--chunk", action="append", help="chunking to write notes for (repeatable)")
    s.add_argument("--conv", action="append", help="only this conversation / meeting id (repeatable)")
    s.add_argument("--on", choices=["local", "kaggle", "pod", "api"], default="local")
    s.add_argument("--no-wait", action="store_true")
    s.add_argument("--allow-large", action="store_true")

    sub.add_parser("doctor", help="show GPU / CPU setup and what each stage will run on")
    s = sub.add_parser("remote", help="Kaggle jobs: setup | status | pull | batch <file>")
    s.add_argument("action", choices=["setup", "status", "pull", "batch"])
    s.add_argument("file", nargs="?", help="batch: text file with one zoo command per line (e.g. run -d locomo -s dense), run in one notebook")
    s.add_argument("--no-wait", action="store_true")
    s.add_argument("--timeout", type=int, help="batch: stop any command still running after this many minutes (default config remote.kaggle.command_timeout_min, 180)")

    s = sub.add_parser("judge", help="check the judge against human labels: sample <run_id...> | agree <csv>")
    s.add_argument("action", choices=["sample", "agree"]); s.add_argument("targets", nargs="+")
    s.add_argument("-n", type=int, default=150)
    sub.add_parser("report")
    s = sub.add_parser("inspect"); s.add_argument("run_id"); s.add_argument("--misses", action="store_true"); s.add_argument("-n", type=int, default=10)

    a = p.parse_args(argv)
    cfg = load_config(a.backend, a.device)
    if getattr(a, "dataset", None):   # -d path/to/file.jsonl: check it, keep a copy in custom_datasets/
        from ragzoo.datasets.custom import resolve_arg
        a.dataset = [resolve_arg(x) for x in a.dataset] if isinstance(a.dataset, list) else resolve_arg(a.dataset)

    if a.cmd == "doctor":
        from ragzoo.device import doctor
        doctor(cfg)
        return 0

    if a.cmd == "remote":
        from ragzoo.remote import kaggle
        if a.action == "setup":
            kaggle.setup(cfg)
        elif a.action == "status":
            print(kaggle.status(cfg))
        elif a.action == "batch":
            import shlex
            if not a.file:
                raise SystemExit("usage: zoo remote batch <file>   (one zoo command per line, # for comments)")
            lines = [l.strip() for l in Path(a.file).read_text(encoding="utf-8").splitlines()]
            lines = [l[4:].strip() if l.startswith("zoo ") else l for l in lines if l and not l.startswith("#")]
            cmds, models = [], []
            kaggle.COLLECT = []
            try:
                for l in lines:
                    print(f"\n## {l}")
                    main(shlex.split(l) + ["--on", "kaggle"])
                    for args, llms in kaggle.COLLECT:
                        cmds.append(args)
                        models += llms
                    kaggle.COLLECT.clear()
            finally:
                kaggle.COLLECT = None
            if not cmds:
                print("nothing to run: every job in the file is already done")
                return 0
            if a.timeout:
                cfg["remote"]["kaggle"]["command_timeout_min"] = a.timeout
            print(f"\n{len(cmds)} command(s) in one Kaggle notebook")
            kaggle.submit(cfg, cmds, list(dict.fromkeys(models)), wait=not a.no_wait)
        else:
            kaggle.pull(cfg)
        return 0

    if a.cmd == "context":
        from ragzoo import context as C
        if a.action == "list":
            sets = C.list_sets(cfg)
            print("Stored context note sets (data/context/):" if sets else "No context notes yet. Build: zoo context build -d locomo --chunk turns:3 --context-llm qwen2.5-3b")
            for d, m in sets:
                seg = ""
                if m.get("segmenter"):
                    from ragzoo.stages.segmenters import chunk_label
                    from ragzoo.spec import canonical
                    seg = "chunk=" + chunk_label(canonical({"segmenter": m["segmenter"]})["segmenter"])
                old = "" if m["level"] == "chunk" else f"  (old {m['level']}-level set, no longer used)"
                print(f"  {m['dataset']:12} {C.label(m):16} {m['notes']:6} notes  {seg}{old}   {d.name}")
            return 0
        if not a.dataset:
            raise SystemExit("zoo context build needs -d <dataset>, e.g. zoo context build -d locomo --chunk turns:3 --context-llm qwen2.5-3b")
        from ragzoo import models as M
        from ragzoo.datasets import adapter_for
        from ragzoo.runner import default_llm
        from ragzoo.spec import resolve
        from ragzoo.stages.segmenters import parse_chunk
        from ragzoo import stages as ST
        cfg["where"] = a.on
        if a.on in ("pod", "api"):
            cfg["backend"] = a.on
        llms = a.context_llm or [default_llm(cfg)]
        if a.on == "kaggle":
            from ragzoo.remote import kaggle
            raw = list(argv if argv is not None else sys.argv[1:])
            args = [x for i, x in enumerate(raw) if x not in ("--on", "--no-wait") and not (i and raw[i - 1] == "--on")]
            if not a.context_llm:
                args += ["--context-llm", llms[0]]
            kaggle.submit(cfg, args, [M.llm_name_for(m, "local") for m in llms], wait=not a.no_wait)
            return 0
        for ds in a.dataset:
            ad = adapter_for(ds, cfg)
            ad.prepare(allow_large=a.allow_large)
            corpora, _ = ad.load()
            for m in llms:
                conf = {**C.parse_context("on"), "model": m}
                for ch in [parse_chunk(c) for c in a.chunk or []] or [{}]:
                    seg = resolve(a.strategy, ch).stages["segmenter"]
                    notes = C.ContextNotes(cfg, ds, ad.data_version(), conf, seg)
                    todo = []
                    for cid, sessions in corpora.items():
                        if a.conv and cid not in a.conv:
                            continue
                        todo += notes.scopes(cid, sessions, ST.build("segmenter", seg).split(sessions))
                    have = sum(k in notes.notes for k, _ in todo)
                    from ragzoo.spec import model_labels
                    print(f"{ds} {model_labels({'segmenter': seg}, only={'segmenter'}).strip()} context={C.label(conf)}: "
                          f"{len(todo)} notes needed, {have} stored")
                    notes.build(todo)
        return 0

    if a.cmd == "list":
        if a.kind in ("all", "datasets"):
            print("Datasets (-d):")
            for d in registry.all_of("datasets").values():
                big = "  [large: needs --allow-large]" if d.get("large") else ""
                print(f"  {d['id']:20} {d['name']}  ~{d.get('download_mb')} MB, {d.get('questions')} q{big}")
        if a.kind in ("all", "strategies"):
            print("Strategies (-s id or id~variant):")
            from ragzoo.spec import resolve
            from ragzoo.stages.segmenters import describe as seg_describe
            for st in registry.all_of("strategies").values():
                base = resolve(st["id"]).stages
                print(f"  {st['id']:20} {st.get('description', '')}")
                print(f"      {'(base)':17} chunks: {seg_describe(base['segmenter'])}")
                bits = []
                if (base["index"].get("embedder") or {}).get("model"):
                    bits.append(f"embedder {base['index']['embedder']['model']}")
                if (base.get("reranker") or {}).get("model"):
                    bits.append(f"reranker {base['reranker']['model']}")
                if bits:
                    print(f"      {'':17} models: {', '.join(bits)}")
                for v, ov in st.get("variants", {}).items():
                    stg = resolve(f"{st['id']}~{v}").stages
                    other = {k: val for k, val in ov.items() if k != "segmenter"}
                    bits = [f"chunks: {seg_describe(stg['segmenter'])}"] if "segmenter" in ov else []
                    bits += [f"{k}: {json.dumps(val)}" for k, val in other.items()]
                    print(f"      ~{v:16} {'; '.join(bits)}")
                if st.get("variant_aliases"):
                    print("      old names: " + ", ".join(f"~{a} = ~{b}" for a, b in st["variant_aliases"].items()))
        if a.kind in ("all", "chunkers"):
            from ragzoo.stages.segmenters import CHUNKERS, COMMON
            print("Chunkers (--chunk <name>[:N][,param=value...]; repeat --chunk to compare several):")
            for n, (_, param, what) in CHUNKERS.items():
                print(f"  {n:10} {what}")
            print(f"  {COMMON}")
            print("  e.g. --chunk words:512,overlap=64   --chunk fullturn:256   --chunk turns:3   --chunk turns:3,max_words=128   --chunk turns:6,stride=3")
        if a.kind in ("all", "models"):
            from ragzoo import models as M
            print("Models (pick with --embedder / --reranker / --llm; where they run is set only by --on):")
            for title, flag, cat in (("embedders", "--embedder", M.EMBEDDERS), ("rerankers", "--reranker", M.RERANKERS),
                                     ("answer / judge LLMs", "--llm / --judge-model", M.LLMS)):
                print(f"  {title} ({flag}):")
                for n, e in cat.items():
                    print(f"    {n:12} ~{e['ram_mb']:>5} MB  {e.get('hf') or ''}  {e.get('note', '')}".rstrip())
            print("  Any other Hugging Face id (embedder/reranker) or Ollama tag (llm) also works. --reranker none turns reranking off.")
        if a.kind in ("all", "suites"):
            print("Suites (sweep <id>):")
            for su in registry.all_of("suites").values():
                print(f"  {su['id']:20} {su.get('description', '')}")
        return 0

    if a.cmd == "show":
        from ragzoo.spec import resolve
        from ragzoo.stages.segmenters import parse_chunk
        spec = resolve(a.strategy, {**_overrides(a.set), **(parse_chunk(a.chunk) if a.chunk else {})})
        print(f"tag: {spec.tag}")
        import yaml
        print(yaml.safe_dump(spec.stages, sort_keys=False))
        return 0

    if a.cmd == "prepare":
        from ragzoo.datasets import adapter_for
        for d in a.dataset:
            ad = adapter_for(d, cfg)
            ad.prepare(allow_large=a.allow_large)
            corpora, qs = ad.load()
            print(f"{d}: {len(corpora)} corpora, {len(qs)} questions, data_version {ad.data_version()}")
        return 0

    if a.cmd in ("run", "sweep"):
        from ragzoo import runner, report
        from ragzoo.stages.segmenters import parse_chunk
        from ragzoo import models as M
        cfg["where"] = a.on
        if a.on in ("pod", "api"):
            cfg["backend"] = a.on
            cfg["judge"] = {**(cfg.get("judge") or {}), "backend": a.on}
        if a.judge_model:
            cfg["judge"] = {**(cfg.get("judge") or {}), "model": a.judge_model}
        elif a.on == "kaggle":   # the notebook judges with remote.kaggle.judge_model; plan with the same id
            cfg["judge"] = {**(cfg.get("judge") or {}), "model": cfg["remote"]["kaggle"]["judge_model"]}
        overrides = _overrides(a.set)
        chunks = [parse_chunk(c) for c in (a.chunk or [])]
        model_axes = [[{"index.embedder": M.embedder_conf(e)} for e in a.embedder or []],
                      [{"reranker": M.reranker_conf(r)} for r in a.reranker or []],
                      [{"generator.model": m} for m in a.llm or []]]
        model_axes.append([{"index.model": m} for m in a.memory_llm or []])
        from ragzoo.context import parse_context
        ctx_axis = []
        for c in a.context or []:
            conf = parse_context(c)
            for m in (a.context_llm or [None]) if conf["type"] != "none" else [None]:
                ctx_axis.append({"context": {**conf, **({"model": m} if m else {})}})
        model_axes.append(ctx_axis)
        for flag, key in (("top_n", "generator.top_n"), ("prompt", "generator.prompt"), ("evidence_tokens", "generator.max_evidence_tokens"),
                          ("answer_tokens", "generator.max_tokens")):
            model_axes.append([{key: v} for v in getattr(a, flag) or []])
        model_axes.append([{"segmenter.normalize_dates": v == "on"} for v in a.dates or []])
        sweep = {}
        if a.cmd == "run":
            datasets, strategies, limit = a.dataset, a.strategy, a.limit
            for sw in a.sweep or []:
                k, v = sw.split("=", 1)
                sweep[k] = [parse_value(x) for x in v.split(",")]
            seed = a.seed if a.seed is not None else cfg["run"]["seed"]
        else:
            su = registry.get("suites", a.suite)
            datasets, strategies = su["datasets"], su["strategies"]
            limit = a.limit if a.limit is not None else su.get("limit")
            sweep = su.get("sweep") or {}
            chunks = chunks or [parse_chunk(c) for c in su.get("chunks", [])]
            for i, key in enumerate(("embedders", "rerankers", "llms")):
                if not model_axes[i] and su.get(key):
                    model_axes[i] = [[{"index.embedder": M.embedder_conf(e)} for e in su[key]],
                                     [{"reranker": M.reranker_conf(r)} for r in su[key]],
                                     [{"generator.model": m} for m in su[key]]][i]
            overrides = {**su.get("settings", {}), **overrides}
            seed = a.seed if a.seed is not None else su.get("seed", cfg["run"]["seed"])
        import itertools
        combos = [{k: v for d in c for k, v in d.items()} for c in itertools.product(*[ax or [{}] for ax in [chunks, *model_axes]])]
        jobs = runner.plan(cfg, datasets, strategies, overrides, sweep, limit, seed, a.qtypes, a.force, a.judge or (cfg.get("judge") or {}).get("enabled", False),
                           chunks=combos, convs=a.conv)
        print("Plan:" + ("  (runs on Kaggle; skip/done reasons below are for this machine)" if a.on == "kaggle" else ""))
        _print_plan(jobs)
        if a.on == "local":
            heavy = set()
            for j in jobs:
                if j.status != "todo":
                    continue
                emb = (j.spec.stages["index"].get("embedder") or {}).get("model")
                rr = (j.spec.stages.get("reranker") or {}).get("model")
                for kind, n in (("embedder", emb), ("reranker", rr)):
                    if n and (M.ram_mb(kind, n) or 0) >= M.HEAVY_MB:
                        heavy.add(f"{kind} {n} (~{M.ram_mb(kind, n)} MB)")
            if heavy:
                print("note: heavy for this machine: " + ", ".join(sorted(heavy)) + ". It will be slow on CPU; --on kaggle runs it on a free GPU.")
        if a.dry_run:
            return 0
        if a.on == "kaggle":
            from ragzoo.remote import kaggle
            raw = list(argv if argv is not None else sys.argv[1:])
            drop, args, skip = {"--on", "--backend", "--device"}, [], False
            for i, x in enumerate(raw):
                if skip:
                    skip = False
                    continue
                if x in drop:
                    skip = True
                    continue
                if x == "--no-wait" or x.startswith(("--on=", "--backend=", "--device=")):
                    continue
                args.append(x)
            todo = [j for j in jobs if j.status == "todo"]
            if not todo:
                print("nothing to send to Kaggle: every job is already done")
                return 0
            llms = sorted({M.llm_name_for(j.spec.stages["generator"]["model"], "local") for j in todo
                           if j.spec.stages["generator"].get("type") == "llm"}
                          | {M.llm_name_for(j.spec.stages["context"]["model"], "local") for j in todo
                             if (j.spec.stages.get("context") or {}).get("model")}
                          | {M.llm_name_for(j.spec.stages["index"]["model"], "local") for j in todo
                             if j.spec.stages["index"].get("type") in ("mem0", "graphiti")})
            if any(j.spec.stages["generator"].get("type") == "llm" for j in todo) and (a.judge or (cfg.get("judge") or {}).get("enabled")):
                jm = a.judge_model or cfg["remote"]["kaggle"]["judge_model"]
                llms.append(M.llm_name_for(jm, "local"))
            kaggle.submit(cfg, args, llms, wait=not a.no_wait)
            return 0
        failed = 0
        for j in jobs:
            if j.status != "todo":
                continue
            try:
                rec = runner.run_job(cfg, j, allow_large=a.allow_large)
                _summary(rec)
            except SystemExit:
                raise
            except Exception as e:   # keep going; one broken job should not kill a sweep
                failed += 1
                print(f"  FAILED {j.spec.name} on {j.dataset}: {type(e).__name__}: {e}", file=sys.stderr)
        files = report.build(cfg, runner.latest_records(cfg))
        if files:
            print(f"report: {files[-1]}")
        return 1 if failed else 0

    if a.cmd == "report":
        from ragzoo import runner, report
        files = report.build(cfg, runner.latest_records(cfg))
        print("\n".join(map(str, files)) or "no results yet")
        return 0

    if a.cmd == "browse":
        from ragzoo import viewer
        if a.html:
            out = viewer.build_html(cfg, a.dataset, a.allow_large, a.max_convs)
            print(f"open in a browser: {out}")
            try:
                import webbrowser
                webbrowser.open(out.as_uri())
            except Exception:
                pass
        elif a.qid or a.conv or a.qtype or a.n:
            viewer.print_question(cfg, a.dataset, a.qid, a.conv, a.n or 1, a.qtype)
        else:
            viewer.summary(cfg, a.dataset)
            print("\nnext:  zoo browse %s --html   (browser viewer)   or   zoo browse %s -n 3   (examples here)" % (a.dataset, a.dataset))
        return 0

    if a.cmd == "judge":
        from ragzoo import judgecheck
        if a.action == "sample":
            out = judgecheck.sample(cfg, a.targets, a.n)
            print(f"wrote {out}: fill the `human` column with 1 (correct) or 0 (wrong), then:  zoo judge agree {out}")
        else:
            r = judgecheck.agree(Path(a.targets[0]))
            print(f"judge vs people on {r['n']} answers: agreement {r['agreement']}, Cohen's kappa {r['kappa']}")
            print(f"  judge says yes {r['judge_says_yes']}, people say yes {r['people_say_yes']}; "
                  f"false yes {r['false_yes']}, false no {r['false_no']}")
            for t, v in r["by_type"].items():
                print(f"  {t:28} agreement {v}")
        return 0

    if a.cmd == "inspect":
        path = cfg["paths"]["logs"] / a.run_id / "items.jsonl"
        if not path.exists():
            raise SystemExit(f"no log at {path}")
        items = list(read_jsonl(path))
        if a.misses:
            items = [i for i in items if i["metrics"].get("hit@10") == 0.0]
            print(f"{len(items)} questions where no gold turn was in the top 10")
        for it in items[: a.n]:
            print(f"- [{it['qtype']}] {it['question']}\n    gold: {it['gold']}   gold turns: {it['gold_turns']}")
            print(f"    retrieved: {it['retrieved'][:5]}   metrics: { {k: round(v, 3) for k, v in it['metrics'].items()} }")
            if it.get("pred") is not None:
                print(f"    pred: {it['pred']}")
        return 0
    return 0
