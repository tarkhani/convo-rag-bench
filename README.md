# convo-rag-bench

Which retrieval method finds the right part of a long conversation, and does it lead to a better answer?
This benchmark runs keyword search, embeddings, hybrid search, reranking and two memory systems (Mem0 and Zep's
Graphiti) on the same questions and scores them the same way. Use the built-in datasets (LoCoMo, LongMemEval, QMSum)
or custom JSONL datasets, on a local machine or a free Kaggle GPU.

## How it works

```
conversation → chunks → index → search → (rerank) → (LLM answer) → (LLM judge) → leaderboard
```

- **Strategies:** a strategy picks one component for each step. You can change any step from the command line.
- **Retrieval scores:** the datasets mark which messages hold each answer, so the benchmark measures how many of them were found.
  This needs no LLM.
- **Answer scores:** with `--llm` a model answers from what was found, and with `--judge` a second model marks the answers.
- **Repeat runs:** finished jobs are skipped. Changed settings count as a new job, so old and new results never mix.
- **Execution:** local by default. Add `--on kaggle` to run the same job on a free GPU.

## Install

Needs Python 3.11 to 3.13.

```
git clone https://github.com/tarkhani/convo-rag-bench.git
cd convo-rag-bench
python -m pip install -r requirements.txt   # the exact tested versions
python -m pip install -e .                  # adds the `zoo` command
```

`python -m ragzoo` works in place of `zoo`. Datasets and small models download on first use.

## Quick start

```
zoo list                                                  # datasets, strategies, models
zoo run -d example -s bm25-baseline                       # tiny built-in example, takes seconds
zoo run -d locomo -s bm25-baseline -s hybrid-rerank --limit 200   # compare two strategies
zoo inspect <run_id> --misses                             # questions where the search failed
```

Then open `reports/leaderboard.html` to compare runs.

**With answers, on a free Kaggle GPU** (the setup command asks for your Kaggle username and API token, once):

```
python -m pip install -e ".[kaggle]"
zoo remote setup
zoo run -d locomo -s hybrid-rerank~llm --llm qwen2.5-7b --judge --on kaggle
```

**With a custom dataset:** write the conversations and questions to a JSONL file like
[`custom_datasets/example.jsonl`](custom_datasets/example.jsonl) ([format](docs/usage.md#custom-datasets)) and pass the file:

```
zoo run -d conversations.jsonl -s bm25-baseline -s hybrid-rerank
```

## Strategies

| id | what it does |
|---|---|
| `bm25-baseline` | keyword search (BM25) over 256-word chunks |
| `dense` | embedding search |
| `hybrid` | keyword and embedding search combined |
| `hybrid-rerank` | hybrid search, then a cross-encoder re-scores the top 50 |
| `mem0` | Mem0: an LLM turns messages into short memories, then searches them |
| `zep` | Zep's Graphiti: an LLM builds a graph of dated facts, then searches it |
| `oracle` | not a search method: the answer model gets exactly the right messages, as an upper bound |

Add `--llm qwen2.5-7b` to any strategy to have a model answer the questions. Mem0 and Zep are slow to build because they
call an LLM for every message, so start with one conversation (`--conv conv-26`).

## Results

**Retrieval on LoCoMo** (all 1,986 questions). Recall@10 is the share of the right messages found in the top 10 results.

| strategy | recall@10 | nDCG@10 |
|---|---|---|
| `hybrid-rerank` | **0.915** | 0.798 |
| `hybrid` | 0.882 | 0.721 |
| `bm25-baseline` | 0.875 | 0.773 |
| `dense` | 0.785 | 0.598 |

**Answers on LoCoMo** (all 1,986 questions, answered by qwen2.5-7b, judged by qwen2.5-14b).

| strategy | accuracy |
|---|---|
| `oracle` (upper bound) | 0.655 |
| `hybrid-rerank~llm` | 0.566 |

**Memory systems** (one conversation, conv-26, 199 questions, same answer model and judge).

| strategy | accuracy | recall@10 | words given to the answer model |
|---|---|---|---|
| `hybrid-rerank~llm` | 0.503 | 0.928 | 2,338 |
| `mem0~llm` | 0.477 (tie with the first row) | 0.478 | 200 |
| `zep~llm` | 0.387 | 0.560 | 124 |

All scores of these runs: [view the leaderboard page](https://htmlpreview.github.io/?https://github.com/tarkhani/convo-rag-bench/blob/main/results_public/leaderboard.html),
or get the files: [HTML](results_public/leaderboard.html) (download and open it), [CSV](results_public/leaderboard.csv).

How to read these:

- Mem0 and Zep built their memories with qwen2.5-7b, not the larger models their makers use, and one conversation is
  a small test. Compare these numbers with each other, [not with published papers](docs/metrics.md#comparing-with-published-numbers).
- On a sample of 150 answers, weighted towards hard cases, the judge agreed with a person 81% of the time
  ([details](docs/metrics.md#judge-agreement)).
- These runs were made before the project's first commit, so the leaderboard doesn't mark them as
  [valid](docs/metrics.md#how-the-leaderboard-compares-runs).

## Documentation

- [Usage](docs/usage.md): all commands, custom datasets, chunking, context notes, models and answer settings
- [Strategies](docs/strategies.md): details, and how the Mem0 and Zep setups differ from their own benchmarks
- [Kaggle runs](docs/kaggle.md): what gets uploaded, batches and settings
- [Metrics](docs/metrics.md): what each score means, how runs are ranked, and the judge check
- [Extending](docs/extending.md): add a dataset, component or strategy

## License

The code is [MIT](LICENSE). The datasets keep their own licenses and are downloaded, not shipped; check them
before using results commercially, and do not publish files that contain their text (logs, `zoo browse --html`
pages, context notes):

| dataset | license | source |
|---|---|---|
| LoCoMo | CC BY-NC 4.0 (non-commercial) | https://github.com/snap-research/locomo |
| LongMemEval | MIT | https://github.com/xiaowu0162/LongMemEval |
| QMSum | MIT (the AMI, ICSI and parliament transcripts underneath have their own terms) | https://github.com/Yale-LILY/QMSum |
