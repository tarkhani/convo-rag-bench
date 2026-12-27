# Strategies and memory systems

[Back to the README](../README.md)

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

## Baseline

Read every other row against this (it needs an answer model: `--llm`, and `--judge` for accuracy):

| id | what the answer model gets |
|---|---|
| `oracle` | exactly the gold evidence turns, taken from the dataset's own annotations (LoCoMo `evidence`, LongMemEval `has_answer`, QMSum spans; questions without them get nothing): the upper bound for the answer model + judge |

```
zoo run -d locomo -s oracle -s hybrid-rerank~llm --llm qwen2.5-7b --judge --on kaggle
```

## Memory systems (`-s mem0`, `-s zep`)

These run the official open-source packages, unchanged. The numbers are comparable inside this benchmark, not with the
papers: the answer model, answer prompt, judge and question set differ (see "Differences" below and
[Comparing with published numbers](metrics.md#comparing-with-published-numbers)).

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
- **Larger memory models:** `--memory-llm qwen3.6-35b` (also `gemma4-26b`, `qwen3.6-27b`) needs more memory than one T4
  has, so on Kaggle Ollama spreads it over both GPUs. These models think before they answer by default. The benchmark turns
  that off, because the thinking counts against the reply caps below. On conv-26 (419 turns, Kaggle T4 x2), qwen3.6-35b
  built Mem0's memory in 23 minutes and Zep's in 76, with no failed turns, faster than qwen2.5-7b (71 minutes and
  2 h 47 min). `gemma4-26b` was only tried with Mem0 on 12 turns, and `qwen3.6-27b` has not been run.
- **Scoring:** each memory / fact keeps the turns it came from, so recall@k works as for chunks (a fact is a hit
  for the turns that produced it). With `~llm --judge` the headline is answer accuracy. Facts are much shorter than
  chunks: compare `recall@1000tok` and `ctx tok` for an equal text budget.
- **Differences from their own evals:**
  - Answers use the benchmark's answer prompt, the same as every other strategy, so only retrieval differs.
    Mem0's and Zep's evals use their own answer prompts.
  - The benchmark's judge is used, not theirs.
  - Mem0's open-source package has no timestamp parameter (the hosted one does), so the session date goes
    to its extractor as a custom instruction.
  - Graphiti's graph lives in its embedded Relate database file instead of a Neo4j server.
    For Neo4j, use `--set index.db=neo4j` and set the env `NEO4J_URI`, `NEO4J_USER` and `NEO4J_PASSWORD`.
  - Both use a local LLM instead of OpenAI models. For Graphiti the benchmark sets temperature 0 (its default is 1.0).
  - The benchmark caps every Graphiti LLM reply at 1,024 tokens to stop runaway output, which Graphiti's own 16,384-token
    limit on edge extraction allows, and lets each fact name only one source episode (it is sent one at a time).
    Change with `--set index.temperature=...`, `index.max_tokens=...` or `index.one_episode_index=false`.
  - The benchmark searches without Graphiti's group filter: with it, Relate's keyword search only finds facts that contain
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
