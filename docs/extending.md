# Adding datasets, components and strategies

[Back to the README](../README.md)

To test your own conversations you don't need any code: see [Your own data](usage.md#your-own-data--d-yourjsonl).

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
