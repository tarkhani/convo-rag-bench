# convo-rag-bench

The RAG zoo: a benchmark of RAG and memory strategies on conversations. The command is `zoo`, the package `ragzoo`.

Compare retrieval strategies for questions over long, multi-session conversations and meetings.
A strategy is one component per stage (segmenter, index, retriever, generator), picked from a registry
and tweakable from the command line. Every run lands on the same scorecard and leaderboard.

Design: a YAML registry of strategies, a settings hash on every run (changed settings never mix with old results),
a resumable runner, cached indexes, and a static leaderboard.

## Setup (once)

```
git clone https://github.com/tarkhani/convo-rag-bench.git
cd convo-rag-bench
python -m pip install -r requirements.txt     # exact tested versions (Python 3.11-3.13)
python -m pip install -e .                    # adds the `zoo` command (or use `python -m ragzoo`)
```
On Windows `py -3` works in place of `python`, and `zoo.bat` runs the zoo without installing.
BM25 alone needs only `PyYAML` (`pip install -e .`). Dense, hybrid and reranker strategies add `fastembed` (CPU ONNX,
~60 MB) and download small models on first use (bge-small 67 MB, MiniLM reranker 80 MB). Peak RAM stays under ~700 MB.
Extras: `pip install -e ".[dense]"`, `".[kaggle]"`, `".[memory]"` (Mem0 + Graphiti), `".[all]"`, `".[dev]"` (tests).

Settings for one machine (for example `compute: {device: cpu}` when the GPU driver misbehaves) go in
`config.local.yaml` next to `config.yaml`. It is read after `config.yaml` and is not committed.

Tests: `python -m pytest` (offline, about 2 seconds, uses the mock LLM in `tests/mock_llm.py`).

## Look at the data

Raw files are in `data\<dataset>\` (e.g. `data\locomo\locomo10.json`, `data\qmsum\val.jsonl`).
```
zoo browse locomo                      # size, question types, conversation ids
zoo browse locomo --html               # opens reports\datasets\locomo.html: pick a question, evidence turns are highlighted
zoo browse locomo --type temporal -n 3 # a few questions printed with their evidence turns in context
zoo browse locomo --q conv-26-q0       # one question
```

## Everyday use

```
zoo list                                   # datasets, strategies, chunkers, models, suites
zoo run -d locomo -s bm25-baseline --limit 200
zoo run -d locomo -s bm25-baseline --chunk turns:1 --limit 200  # pick the chunking (1 turn per chunk)
zoo run -d locomo -s bm25-baseline --set segmenter.chunk_size=512 --set retriever.k=5
zoo run -d locomo -s bm25-baseline --sweep segmenter.chunk_size=128,256,512
zoo run -d locomo -s bm25-baseline --type temporal --type multi-hop   # only some question types
zoo sweep quick --dry-run                  # show the job plan, then drop --dry-run to run it
zoo show bm25-baseline --chunk turns:3     # full resolved config + tag
zoo inspect <run_id> --misses              # questions where retrieval missed the gold turns
```
(`zoo` is `zoo.bat`, which runs `py -3 -m ragzoo`; elsewhere use `python -m ragzoo ...`.)

Datasets download on first use into `data/`. `longmemeval-s` (278 MB) needs `--allow-large`.
Finished jobs are skipped on re-run (use `--force`), indexes are cached in `cache/`, LLM calls in `cache/responses.sqlite`.

Open `reports/leaderboard.html` for the leaderboard (also `.md` and `.csv`). Raw records: `results/runs/*.jsonl`,
per-question logs: `logs/<run_id>/items.jsonl`.

## Your own data (`-d your.jsonl`)

Put your conversations and questions in a JSONL file, one conversation per line, and pass the file to `-d`:

```
zoo run -d path\to\mydata.jsonl -s bm25-baseline -s hybrid-rerank          # checks the file, then runs
zoo run -d mydata -s hybrid-rerank~llm --llm qwen2.5-7b --judge --on kaggle  # later: by name, here or on Kaggle
```

The first run checks the file (errors name the line and field) and keeps a copy in `my_datasets/` (not committed:
only `example.jsonl` is in the repository; `--on kaggle` uploads only the files a job names), so afterwards
`-d mydata` works like any built-in dataset: `zoo list datasets`, `zoo browse mydata`, `--limit`, the leaderboard,
`--on kaggle`. Editing the file gives a new data version, so old results are never mixed with new ones.

One line (formatted here for reading; ids are optional):

```json
{"id": "ana-ben",
 "sessions": [{"id": "S1", "date": "2024-03-02 18:10",
               "turns": [{"speaker": "Ana", "text": "I accepted the job offer in Lisbon."},
                         {"speaker": "Ben", "text": "Congratulations!"}]}],
 "questions": [{"question": "Which city did Ana move to?", "answer": "Lisbon", "type": "single-hop",
                "evidence": ["S1:1"]},
               {"question": "What is Ana's sister called?", "answer": null, "type": "unanswerable"}]}
```

| field | required | meaning |
|---|---|---|
| `sessions[].turns[].speaker`, `.text` | yes | who said what, in order |
| `sessions[].id`, `.date` | no | default `S1`, `S2`, ...; the date is used by date-aware settings (`--dates on`) |
| `turns[].id` | no | default `<session id>:<n>`, counting from 1 (`S1:1`, `S1:2`, ...) |
| `questions[].question` | yes | the question |
| `questions[].answer` | no | gold answer; `null` = the conversation doesn't say, so the right reply is to abstain |
| `questions[].type` | no | any label; scores are broken down by it (default `general`) |
| `questions[].evidence` | no | ids of the turns holding the answer. Without it, retrieval metrics (recall@k ...) skip the question; answer accuracy (`--judge`) still counts it |

A complete example with 2 conversations and 11 questions is in `my_datasets/example.jsonl` (`zoo run -d example -s bm25-baseline`).

## Chunking (`--chunk`)

A *turn* is one person's message. Chunking is not baked into strategies. Every strategy has a default, and you
override it with `--chunk <chunker>[:N][,param=value...]`. Repeat `--chunk` to compare several in one go.

| chunker | what a chunk is | params (N sets the first one) |
|---|---|---|
| `words` | strict cut every N words, even mid-turn; a chunk counts every turn it touches | `chunk_size` (256), `overlap` (32) |
| `fullturn` | whole turns (never split) packed until ~N words; next chunk starts `overlap` words back | `chunk_size` (256), `overlap` (32) |
| `turns` | N turns per chunk. Strict by default: exactly N whatever the word count | `turns`, `stride` (= turns, no overlap), `max_words` (0 = off: stop early before passing it), `min_words` (0 = off: keep adding turns until reached) |

Any chunker also takes `header=true|false` and `normalize_dates=true|false`.

```
zoo run -d locomo -s bm25-baseline --chunk turns:3                                   # exactly 3 turns
zoo run -d locomo -s bm25-baseline --chunk turns:3,max_words=128                     # up to 3 turns, never past 128 words
zoo run -d locomo -s bm25-baseline --chunk turns:6,stride=3                          # 6 turns, overlapping by 3
zoo run -d locomo -s bm25-baseline --chunk words:256 --chunk fullturn:256 --chunk turns:1 --chunk turns:3
zoo run -d locomo -s hybrid-rerank --chunk turns:6,stride=3                          # works with any strategy
zoo run -d locomo -s bm25-baseline --chunk turns --sweep segmenter.turns=1,2,3,4,6   # sweep one param
zoo list chunkers                                                                    # this table in the terminal
```

Earlier results keep counting (same settings = same job, whatever they were called), and the leaderboard has a
`chunking` column that says in plain words how each run was cut.

## Context notes (`--context`)

With `--context`, an LLM writes a short note for every chunk of the chunking you chose with `--chunk` (who is talking,
when, what it is about), and the note is put in front of the chunk before indexing. So a chunk like "yeah, with my
sister!" becomes findable by what it is about. Nothing is built unless you ask for it.

```
zoo run -d locomo -s hybrid-rerank --chunk turns:1 --context --context-llm qwen2.5-7b --on kaggle
zoo run -d locomo -s bm25-baseline --chunk turns:3 --context off --context on --context-llm qwen2.5-3b   # without vs with
zoo context build -d locomo -d qmsum --chunk turns:3 --context-llm qwen2.5-3b     # build ahead of time (any --on)
zoo run -d locomo -s bm25-baseline --chunk turns:1 --context --conv conv-26       # one conversation only (--conv)
zoo context list                                                                  # what is stored
```

`--context-llm` picks the model that writes the notes (any name from `zoo list models`, an Ollama tag or a HF id);
`--on` decides where it runs, like every other model. One note per chunk means the number of notes = number of chunks
(LoCoMo: ~5,900 with `--chunk turns:1`, fewer with bigger chunks), so big builds are best done `--on kaggle`.
If a run needs notes that are not stored yet, it writes them first. Notes are saved in `data/context/<dataset>/` as
they are written (an interrupted build resumes), keyed by dataset version, chunking, model and prompt, and reused by
every later run with the same chunking, here or on Kaggle (notes written on Kaggle are pulled back). Whether notes were
used, and by which model, is part of the run's settings, so results never mix.

## Strategies

| id | what (default models) | local RAM |
|---|---|---|
| `bm25-baseline` | strict 256-word cuts, BM25 keyword search (variant: llm) | ~100 MB |
| `dense` | embedding search, bge-small | ~400 MB |
| `hybrid` | BM25 + embeddings, reciprocal rank fusion, bge-small (variant: bm25-heavy) | ~400 MB |
| `hybrid-rerank` | hybrid top 50 re-scored by a cross-encoder, bge-small + minilm (variant: llm) | ~600 MB |
| `mem0` | Mem0 memory: an LLM turns each turn into memories, search over memories, bge-small (variant: llm) | ~400 MB + LLM |
| `zep` | Zep's Graphiti knowledge graph: an LLM extracts entities and dated facts, search over facts, bge-small (variant: llm) | ~400 MB + LLM |

`zoo sweep retrievers` compares the first four on 300 LoCoMo questions.

### Baseline

Read every other row against this (it needs an answer model: `--llm`, and `--judge` for accuracy):

| id | what the answer model gets |
|---|---|
| `oracle` | exactly the gold evidence turns, taken from the dataset's own annotations (LoCoMo `evidence`, LongMemEval `has_answer`, QMSum spans; questions without them get nothing): the upper bound for the answer model + judge |

```
zoo run -d locomo -s oracle -s hybrid-rerank~llm --llm qwen2.5-7b --judge --on kaggle
```

## Memory systems (`-s mem0`, `-s zep`)

These run the official open-source packages, unchanged. The numbers are comparable inside the zoo, not with the
papers: the answer model, answer prompt, judge and question set differ (see "Differences" below and "Comparing
with published numbers").

| | package (pinned) | what it does with a conversation | search |
|---|---|---|---|
| `mem0` | `mem0ai[nlp]==2.2.1` | `Memory.add` per turn: its own extraction prompt writes memories, its own dedup and entity linking | `Memory.search` (semantic + BM25 + entity boost), default threshold 0.1 |
| `zep` | `graphiti-core[relate]==0.32.1` | `add_episode` per turn (message episode, session date as reference time): its own entity / fact / date extraction and resolution | `graphiti.search` (BM25 + vector over facts, RRF), the out-of-the-box search |

Install only if you use them: `py -3 -m pip install "mem0ai[nlp]==2.2.1" "graphiti-core[relate]==0.32.1"` and
`py -3 -m spacy download en_core_web_sm`. The Kaggle notebook installs them by itself.

```
zoo run -d locomo -s mem0 -s zep --memory-llm qwen2.5-7b --embedder bge-base --conv conv-26 --on kaggle
zoo run -d locomo -s mem0~llm -s zep~llm --memory-llm qwen2.5-7b --llm qwen2.5-7b --judge --conv conv-26 --on kaggle
```

- **What is swapped:** only the models. `--memory-llm` builds the memory (default: the run's default LLM),
  `--embedder` embeds, `--llm` answers. Everything else (prompts, pipelines, search) is the package's own.
- **Fed like their LoCoMo setups:** one turn per call, in order, as `Speaker: text` (Mem0: first speaker = user,
  other = assistant, one user id per conversation, like Mem0's memory-benchmarks; Zep: one message episode per turn
  with the session date). `--chunk turns:N` feeds N turns per call instead.
- **Built once:** the memory of each conversation is stored under `cache/memory/` and reused by later runs (other
  answer models, other top-k). A stopped build resumes where it stopped, on Kaggle too: `zoo remote pull` brings
  the stores back and the next run sends them along, so a build cut off by `--timeout` continues there.
- **Slow to build:** Mem0 makes one LLM call per turn (a ~7k-token prompt), Graphiti several. A LoCoMo conversation
  has 400-700 turns, so start with `--conv` on one or two conversations. With Ollama, start it with
  `OLLAMA_CONTEXT_LENGTH=16384`: the default window cuts these prompts off (the Kaggle notebook sets it).
- **Scoring:** each memory / fact keeps the turns it came from, so recall@k works as for chunks (a fact is a hit
  for the turns that produced it). With `~llm --judge` the headline is answer accuracy. Facts are much shorter than
  chunks: compare `recall@1000tok` and `ctx tok` for an equal text budget.
- **Differences from their own evals:**
  - Answers use the zoo's answer prompt, the same as every other strategy, so only retrieval differs.
    Mem0's and Zep's evals use their own answer prompts.
  - The zoo's judge is used, not theirs.
  - Mem0's open-source package has no timestamp parameter (the hosted one does), so the session date goes
    to its extractor as a custom instruction.
  - Graphiti's graph lives in its embedded Relate database file instead of a Neo4j server.
    For Neo4j, use `--set index.db=neo4j` and set the env `NEO4J_URI`, `NEO4J_USER` and `NEO4J_PASSWORD`.
  - Both use a local LLM instead of OpenAI models. For Graphiti the zoo sets temperature 0 (its default is 1.0).
  - The zoo caps every Graphiti LLM reply at 1,024 tokens to stop runaway output, which Graphiti's own 16,384-token
    limit on edge extraction allows, and lets each fact name only one source episode (it is sent one at a time).
    Change with `--set index.temperature=...`, `index.max_tokens=...` or `index.one_episode_index=false`.
  - The zoo searches without Graphiti's group filter: with it, Relate's keyword search only finds facts that contain
    the question's first word (it ignores the parentheses in the query). A store holds one conversation, so nothing
    else can match. `--set index.group_filter=true` puts it back.
  - A turn whose LLM call fails is skipped and counted, as in Mem0's own benchmark (`[mem0] ... N failed` in the log,
    `failed.json` next to the stored memory).
  - Mem0 with a small local model: its extractor reply is reshaped before Mem0 reads it, and nothing else changes.
    A 7B model often writes facts as plain strings (`{"memory": ["fact", ...]}`), and Mem0 then crashes on that
    turn ('str' object has no attribute 'get'). Those strings become `{"text": "fact"}`. A reply cut off by the
    token limit keeps its complete facts, where Mem0 would drop the whole turn. No fact is added or reworded.
    The log line shows `N replies reshaped`, and `reshaped.json` / `stats.json` hold the counts by kind.
  - Mem0's extractor may write at most 1000 tokens per turn (its default is 2000). A 7B model that starts repeating
    itself otherwise fills all 2000 (about 70 s for one turn). Change with `--set index.max_tokens=...`.

## Models (`--embedder`, `--reranker`, `--llm`)

Models are not tied to a place. Pick them by name on any strategy, and they run wherever `--on` says:

```
zoo run -d locomo -s hybrid-rerank --embedder bge-m3 --reranker bge-m3              # on this PC
zoo run -d locomo -s hybrid-rerank --embedder bge-m3 --reranker bge-m3 --on kaggle  # same job, free Kaggle GPU
zoo run -d locomo -s hybrid-rerank --embedder bge-m3 --reranker bge-m3 --on pod     # same job, your GPU pod
zoo run -d locomo -s hybrid-rerank~llm --llm qwen2.5-7b --top-n 5 --prompt strict --dates on --judge --judge-model qwen2.5-14b --on kaggle
zoo run -d locomo -s hybrid --embedder bge-small --embedder bge-base --embedder wordllama   # compare three
zoo run -d locomo -s bm25-baseline --reranker minilm                                # add a reranker to any strategy
zoo list models                                                                     # names, RAM, notes
```

| flag | what | examples (`zoo list models` for all) |
|---|---|---|
| `--embedder` | embedding model (dense / hybrid) | `wordllama` (instant), `minilm`, `bge-small` (default), `bge-base`, `bge-large`, `nomic`, `qwen3-0.6b`, `bge-m3` |
| `--reranker` | cross-encoder that re-scores the top hits | `jina-tiny`, `minilm` (default), `minilm-12`, `bge-base`, `bge-m3`, `none` |
| `--llm` | answer model (turns answering on) | `qwen2.5-1.5b`, `qwen2.5-3b`, `qwen2.5-7b`, `qwen2.5-14b`, `llama3.1-8b` |
| `--judge-model` | judge for `--judge` | same names; keep it fixed across runs you compare |

Repeat a flag to compare models; it combines with `--chunk` (every combination runs). Any other Hugging Face id or
Ollama tag works too. The model is part of a run's settings, so runs with different models never mix. If you don't pass
`--llm`, the answer model is the default for that place (config.yaml: 1.5B here, `remote.kaggle.llm` on Kaggle), and
the leaderboard name shows which one ran.

## Answer settings

`~llm` turns answering on with plain settings. Everything else is a flag (each one also turns answering on, and each
can be repeated to compare values):

| flag | what | default |
|---|---|---|
| `--top-n N` | how many retrieved chunks the LLM gets | all retrieved (k, 10) |
| `--prompt default\|strict` | strict = short answer, says "I don't know" instead of guessing, dates made absolute | default |
| `--dates on\|off` | writes the real date next to "yesterday", "last year" in the chunks | off |
| `--evidence-tokens N` | max words of chunks given to the LLM | 2000 |
| `--answer-tokens N` | max length of the answer | 256 |

```
zoo run -d locomo -s hybrid-rerank --llm qwen2.5-7b --top-n 3 --top-n 5 --top-n 10 --judge --on kaggle   # compare
zoo run -d locomo -s hybrid-rerank --llm qwen2.5-7b --top-n 5 --prompt strict --answer-tokens 48 --dates on --evidence-tokens 1200
```
The second line is what the old `~llm-best` preset did; old results from the removed presets keep counting and show
their settings by name (e.g. `top_n=5 prompt=strict`).

## Where it runs (`--on`)

**`--on local`** (default): this PC. Embeddings and rerankers run in-process with fastembed (GPU when onnxruntime can use
one, else CPU). Models fastembed lacks (e.g. `bge-m3` embedder) need `py -3 -m pip install sentence-transformers` (big, pulls torch),
or run them with `--on kaggle`. Heavy models get a warning in the plan. LLMs go to Ollama on this PC.
`zoo doctor` shows CPU/GPU; force with `--device cpu|gpu`.

**`--on kaggle`** (free GPU hours, ~30 h/week):
```
python -m pip install -e ".[kaggle]"      # or: pip install kaggle six
zoo remote setup                         # once: asks for your Kaggle username + API token (hidden input)
```
What happens on each run:

1. **Code + data → a private Kaggle dataset** (`<you>/ragzoo-run-code`). The zoo code, your `config.yaml`, stored
   context notes and memory stores go in one zip. It is uploaded only when something changed (a hash of the
   contents decides), so most runs upload nothing.
2. **A short notebook script → a private notebook** (`<you>/ragzoo-run`) on a T4 x2 GPU, with the dataset attached.
   The script is about 30 readable lines: the commands to run, the LLMs, the time limit, and the dataset version it
   expects. Everything else lives in `ragzoo/remote/kaggle_job.py`.
3. **On Kaggle:** installs what the chosen strategies and models need, pulls the LLMs into Ollama, runs the commands
   in order with timestamped progress (`[alive]` every 5 minutes with GPU use), and copies results after each command.
4. **Back home:** waits, then pulls the results into `results/` and the leaderboard (column `where`), plus new context
   notes and memory stores. `--no-wait` returns at once; then `zoo remote status` and `zoo remote pull`.

Several commands in one notebook (models are pulled once, notes are shared): put one zoo command per line in a text
file and run `zoo remote batch jobs.txt` (`--timeout MIN` per command, `--no-wait`). A command that times out is
stopped and the rest still run; finished results are kept.

Settings (`config.yaml` → `remote.kaggle`): `kernel_slug` (notebook name), `dataset_slug` (default
`<kernel_slug>-code`), `machine_shape` (GPU; default `NvidiaTeslaT4` = T4 x2), `llm` / `judge_model` (Ollama tags),
`command_timeout_min`. Needs a phone-verified Kaggle account (for GPU and internet). Don't open the notebook in the
Kaggle editor while a job runs: an editor session can cancel it. Watch it from the notebook's version page.

**`--on pod` / `--on api`**: embeddings (`/embeddings`), reranking (`/rerank`) and LLM calls go to the OpenAI-compatible
server in `config.yaml` `backends.pod` / `backends.api` (vLLM on Runpod: `https://<POD_ID>-8000.proxy.runpod.net/v1`),
using the Hugging Face names of the models you picked. Keys go in `.env` (e.g. `POD_API_KEY=...`).

## Scorecard

Retrieval metrics are turn-level: a chunk only gets credit for the gold turns it contains, so chunkers of different sizes are comparable.

| metric | meaning |
|---|---|
| recall@k (1, 5, 10, 20) | share of gold evidence turns inside the top k units |
| recall@1000tok | same, but filling a fixed 1,000-word context budget: the fairest chunk-size comparison |
| hit@10 | at least one gold turn in the top 10 |
| mrr, ndcg@10 | how high the evidence ranks. nDCG credits only newly covered gold turns and is divided by the best this chunking allows, so 1.0 is reachable with any chunk size |
| session_recall@10 | did the right sessions appear at all |
| context_tokens | words handed to the generator (cost proxy) |
| accuracy | LLM judge says the answer matches the gold answer (or correctly abstains). Needs an `llm` generator and `--judge` |
| accuracy_answerable / _unanswerable | the same, split: questions with an answer vs questions the model should decline (LoCoMo adversarial). A system that declines often wins the second and loses the first |
| f1, em, abstain_correct | cheap answer overlap scores, with an LLM generator |
| latency p50/p95 | per question |

Every number is reported overall and per question type, with a bootstrap 95% CI on the primary metric.

**How the leaderboard compares runs.** A run's identity covers its settings, the prompt texts, the pinned memory
packages, the judge (model + prompt) and the scoring version, so a changed judge or prompt is a new run, never a
reused score. Runs are ranked only against runs on the same questions (dataset, question set, metric, judge): each
such group is its own table. `vs_leader` is the paired difference to the top row on the shared questions with a 95%
bootstrap interval; `tie` means the interval includes 0. Runs scored before the 2026-12-09 fixes are listed apart
as legacy and are not ranked. A run is leaderboard-valid only on the full question set from a clean git checkout.
For `--on kaggle` that is the checkout you push from: commit first, or the push warns and the results are marked.

**Comparing with published numbers.** LoCoMo papers usually drop the adversarial category (5), use GPT-class answer
models and their own judge prompt. The zoo keeps category 5 (scored as "should decline", and split out in
`accuracy_unanswerable`), and uses the models you pick. Quote zoo numbers against zoo baselines, not against papers.

### Judge agreement

The judge was checked against one person's labels on 150 answers. The judge is qwen2.5-14b with the current judge
prompt (`qwen2.5-14b#f3ca7175`); the answers come from the full LoCoMo `hybrid-rerank~llm` run with qwen2.5-7b as the
answer model (`20261223-225456_locomo_hybrid-rerank-llm-5efaa7cd`).

The sample is not random. About half of it is drawn from harder cases (dates and numbers, and answers where the judge
and token F1 disagree), and the rest is spread over the question types. So this is not the judge's agreement over a
whole run.

| rows | n | agreement | Cohen's kappa |
|---|---|---|---|
| all | 150 | 0.807 (121/150) | 0.545 |
| without bare relative times | 124 | 0.823 (102/124) | 0.604 |

- The judge says yes more often than the labeller (0.340 vs 0.267): 20 false yes, 9 false no.
- Agreement per question type: adversarial 0.933, temporal 0.861, open-domain 0.750, multi-hop 0.739, single-hop 0.667.
- 26 answers give only a relative time ("last week", "last year"). The labeller marked all of them wrong, which is
  stricter than the judge's rule: a relative time is correct if, counted from the date of the conversation it refers
  to, it gives the right date. The judge accepted 7 of the 26. The second row of the table leaves these answers out.

The labels and verdicts are in [`judge_check/judge_labels_public.csv`](judge_check/judge_labels_public.csv), so the
table can be recalculated: `zoo judge agree judge_check/judge_labels_public.csv` gives the first row, and the same
command on a copy without the rows where `bare_relative_time` is 1 gives the second. The file holds only ids, question
types, the judge's verdicts, the labels and that 0/1 marker, with no dataset text or model answers. `qid` is the
conversation id plus the question's position in LoCoMo's own list, counted from 0 (`conv-26-q5`).

Repeat the check when the judge model or its prompt changes: `zoo judge sample <run_id> -n 150` writes
`reports/judge_labels.csv`, you fill in the `human` column (1 = right, 0 = wrong), and
`zoo judge agree reports/judge_labels.csv` prints the agreement. `zoo judge sample` overwrites that file, so copy your
labels somewhere else before running it again.

## Adding things

- **A dataset**: write an adapter in `ragzoo/datasets/` that returns sessions + questions in `ragzoo/schema.py` form,
  add it to `ADAPTERS`, add an entry to `registry/datasets.yaml`.
- **A stage component** (e.g. dense index, reranker): a class in `ragzoo/stages/<stage>.py`, one line in that file's
  registry dict, then use `type: <name>` in `registry/strategies.yaml`. Optional `unavailable_reason(conf, cfg)` lets the
  planner explain skips. A new model only needs a line in `ragzoo/models.py` (or just pass its Hugging Face id).
- **A strategy**: an entry (or a variant) in `registry/strategies.yaml`. Never rename an id once it has results.

## Status

Done: skeleton, BM25, chunkers via --chunk, models via --embedder/--reranker/--llm on local/kaggle/pod, hybrid RRF, LLM generator,
LLM judge; LoCoMo / LongMemEval / QMSum adapters; metrics; leaderboard. Endpoint stages are tested against
`tests/mock_llm.py`; the local fastembed models are first exercised on your machine.
Ideas not built yet: self-query date/speaker filters, time-aware retrieval.

## License

The code is MIT (see `LICENSE`). The datasets keep their own licenses and are downloaded, not shipped; check them
before using results commercially, and do not publish files that contain their text (logs, `zoo browse --html`
pages, context notes):

| dataset | license | source |
|---|---|---|
| LoCoMo | CC BY-NC 4.0 (non-commercial) | https://github.com/snap-research/locomo |
| LongMemEval | MIT | https://github.com/xiaowu0162/LongMemEval |
| QMSum | MIT (the AMI, ICSI and parliament transcripts underneath have their own terms) | https://github.com/Yale-LILY/QMSum |
