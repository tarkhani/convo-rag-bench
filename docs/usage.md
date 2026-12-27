# Usage reference

[Back to the README](../README.md)

## Setup notes

On Windows `py -3` works in place of `python`, and `zoo.bat` runs the benchmark without installing.
BM25 alone needs only `PyYAML` (`pip install -e .`). Dense, hybrid and reranker strategies add `fastembed` (CPU ONNX,
~60 MB) and download small models on first use (bge-small 67 MB, MiniLM reranker 80 MB). Peak RAM stays under ~700 MB.
Extras: `pip install -e ".[dense]"`, `".[kaggle]"`, `".[memory]"` (Mem0 + Graphiti), `".[wordllama]"`, `".[sentence-transformers]"` (installs torch),
`".[all]"` (all of these), `".[dev]"` (tests).

Settings for one machine (for example `compute: {device: cpu}` when the GPU driver misbehaves) go in
`config.local.yaml` next to `config.yaml`. It is read after `config.yaml` and is not committed.

Tests: `python -m pytest` (offline, under a minute, uses the mock LLM in `tests/mock_llm.py`).

## Inspecting datasets

Raw files are in `data/<dataset>/` (e.g. `data/locomo/locomo10.json`, `data/qmsum/val.jsonl`).
```
zoo browse locomo                      # size, question types, conversation ids
zoo browse locomo --html               # opens reports/datasets/locomo.html: pick a question, evidence turns are highlighted
zoo browse locomo --question-type temporal -n 3   # a few questions printed with their evidence turns in context
zoo browse locomo --question conv-26-q0            # one question
```

## Common commands

```
zoo list                                   # datasets, strategies, chunkers, models, suites
zoo run -d locomo -s bm25-baseline --limit 200
zoo run -d locomo -s bm25-baseline --chunk turns:1 --limit 200  # pick the chunking (1 turn per chunk)
zoo run -d locomo -s bm25-baseline --set segmenter.chunk_size=512 --set retriever.k=5
zoo run -d locomo -s bm25-baseline --sweep segmenter.chunk_size=128,256,512
zoo run -d locomo -s bm25-baseline --question-type temporal --question-type multi-hop   # only some question types
zoo sweep bm25-parameters --dry-run        # show the job plan, then drop --dry-run to run it
zoo show bm25-baseline --chunk turns:3     # full resolved config + tag
zoo inspect <run_id> --misses              # questions where retrieval missed the gold turns
```
`zoo` is installed by `pip install -e .`. Without installing, use `python -m ragzoo ...`, or `zoo.bat` on Windows.

Datasets download on first use into `data/`. `longmemeval-s` (278 MB) needs `--allow-large`.
Finished jobs are skipped on re-run (use `--force`), indexes are cached in `cache/`, LLM calls in `cache/responses.sqlite`.

Open `reports/leaderboard.html` for the leaderboard (also `.md` and `.csv`). Raw records: `results/runs/*.jsonl`,
per-question logs: `logs/<run_id>/items.jsonl`.

## Custom datasets

Write the conversations and questions to a JSONL file, one conversation per line, and pass the file to `-d`:

```
zoo run -d path/to/conversations.jsonl -s bm25-baseline -s hybrid-rerank          # checks the file, then runs
zoo run -d conversations -s hybrid-rerank~llm --llm qwen2.5-7b --judge --target kaggle  # later: by name, locally or on Kaggle
```

The first run checks the file (errors name the line and field) and keeps a copy in `custom_datasets/` (not committed:
only `example.jsonl` is in the repository; `--target kaggle` uploads only the files a job names), so afterwards
`-d conversations` works like any built-in dataset: `zoo list datasets`, `zoo browse conversations`, `--limit`, the leaderboard,
`--target kaggle`. Editing the file gives a new data version, so old results are never mixed with new ones.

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

A complete example with 2 conversations and 11 questions is in `custom_datasets/example.jsonl` (`zoo run -d example -s bm25-baseline`).

## Chunking (`--chunk`)

A *turn* is one person's message. Chunking is independent of the strategy. Every strategy has a default;
override it with `--chunk <chunker>[:N][,param=value...]`. Repeat `--chunk` to compare several in one go.

| chunker | what a chunk is | params (N sets the first one) |
|---|---|---|
| `words` | strict cut every N words, even mid-turn; a chunk is credited with a turn when it holds at least half of it, or when the turn fills at least half the chunk | `chunk_size` (256), `overlap` (32) |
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

The leaderboard has a `chunking` column that describes how each run was cut.

## Context notes (`--context`)

With `--context`, an LLM writes a short note for every chunk of the chunking you chose with `--chunk` (who is talking,
when, what it is about), and the note is put in front of the chunk before indexing. So a chunk like "yeah, with my
sister!" becomes findable by what it is about. Nothing is built unless you ask for it.

```
zoo run -d locomo -s hybrid-rerank --chunk turns:1 --context --context-llm qwen2.5-7b --target kaggle
zoo run -d locomo -s bm25-baseline --chunk turns:3 --context off --context on --context-llm qwen2.5-3b   # without vs with
zoo context build -d locomo -d qmsum --chunk turns:3 --context-llm qwen2.5-3b     # build ahead of time (any --target)
zoo run -d locomo -s bm25-baseline --chunk turns:1 --context --conversation conv-26       # one conversation only (--conversation)
zoo context list                                                                  # what is stored
```

`--context-llm` picks the model that writes the notes (any name from `zoo list models`, an Ollama tag or a HF id);
`--target` decides where it runs, like every other model. One note per chunk means the number of notes = number of chunks
(LoCoMo: ~5,900 with `--chunk turns:1`, fewer with bigger chunks), so big builds are best done `--target kaggle`.
If a run needs notes that are not stored yet, it writes them first. Notes are saved in `data/context/<dataset>/` as
they are written (an interrupted build resumes), keyed by dataset version, chunking, model and prompt, and reused by
every later run with the same chunking, here or on Kaggle (notes written on Kaggle are pulled back). Whether notes were
used, and by which model, is part of the run's settings, so results never mix.

## Models (`--embedder`, `--reranker`, `--llm`)

Models are not tied to a place. Pick them by name on any strategy, and they run wherever `--target` says:

```
zoo run -d locomo -s hybrid-rerank --embedder bge-m3 --reranker bge-m3              # local
zoo run -d locomo -s hybrid-rerank --embedder bge-m3 --reranker bge-m3 --target kaggle  # same job, free Kaggle GPU
zoo run -d locomo -s hybrid-rerank --embedder bge-m3 --reranker bge-m3 --target pod     # same job, a GPU pod
zoo run -d locomo -s hybrid-rerank~llm --llm qwen2.5-7b --top-n 5 --prompt strict --dates on --judge --judge-model qwen2.5-14b --target kaggle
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
| `--evidence-words N` | max words of chunks given to the LLM | 2000 |
| `--answer-tokens N` | max length of the answer | 256 |

```
zoo run -d locomo -s hybrid-rerank --llm qwen2.5-7b --top-n 3 --top-n 5 --top-n 10 --judge --target kaggle   # compare
zoo run -d locomo -s hybrid-rerank --llm qwen2.5-7b --top-n 5 --prompt strict --answer-tokens 48 --dates on --evidence-words 1200
```
The leaderboard shows these settings by name (e.g. `top_n=5 prompt=strict`).

## Execution targets (`--target`)

**`--target local`** (default): the local machine. Embeddings and rerankers run in-process with fastembed (GPU when onnxruntime can use
one, else CPU). Models fastembed lacks (e.g. `bge-m3` embedder) need `python -m pip install sentence-transformers` (large: installs torch),
or run them with `--target kaggle`. Heavy models get a warning in the plan. LLMs go to the local Ollama.
`zoo doctor` shows CPU/GPU; force with `--device cpu|gpu`.

**`--target kaggle`**: a free Kaggle GPU, see [Kaggle runs](kaggle.md).

**`--target pod` / `--target api`**: embeddings (`/embeddings`), reranking (`/rerank`) and LLM calls go to the OpenAI-compatible
server in `config.yaml` `backends.pod` / `backends.api` (vLLM on Runpod: `https://<POD_ID>-8000.proxy.runpod.net/v1`),
using the Hugging Face names of the models you picked. Keys go in `.env` (e.g. `POD_API_KEY=...`).
