# Metrics, ranking and judge agreement

[Back to the README](../README.md)

## Metrics

Retrieval metrics are turn-level: a chunk only gets credit for the gold turns it contains, so chunkers of different sizes are comparable.

| metric | meaning |
|---|---|
| recall@k (1, 5, 10, 20) | share of gold evidence turns inside the top k units |
| recall@1000words | same, but filling a fixed 1,000-word context budget: the fairest chunk-size comparison |
| hit@10 | at least one gold turn in the top 10 |
| mrr, ndcg@10 | how high the evidence ranks. nDCG credits only newly covered gold turns and is divided by the best this chunking allows, so 1.0 is reachable with any chunk size |
| session_recall@10 | did the right sessions appear at all |
| context_words | words handed to the generator (cost proxy) |
| accuracy | LLM judge says the answer matches the gold answer (or correctly abstains). Needs an `llm` generator and `--judge` |
| accuracy_answerable / _unanswerable | the same, split: questions with an answer vs questions the model should decline (LoCoMo adversarial). A system that declines often wins the second and loses the first |
| f1, em, abstain_correct | word-overlap scores that need no judge, with an LLM generator |
| latency p50/p95 | per question |

Result files store `recall@1000words` and `context_words` under their original names, `recall@1000tok` and
`context_tokens`. Both count words.

Every number is reported overall and per question type, with a bootstrap 95% CI on the primary metric.

## How the leaderboard compares runs

A run's identity covers its settings, the prompt texts, the pinned memory
packages, the judge (model + prompt) and the scoring version, so a changed judge or prompt is a new run, never a
reused score. Runs are ranked only against runs on the same questions (dataset, question set, metric, judge): each
such group is its own table. `vs_leader` is the paired difference to the top row on the shared questions with a 95%
bootstrap interval; `tie` means the interval includes 0. Runs with an older scoring version are listed apart
and are not ranked. A run is leaderboard-valid only on the full question set from a committed checkout; the
`validity_notes` column says what was missing.
For `--target kaggle` that is the checkout you push from: commit first, or the push warns and the results are marked.

## Comparing with published numbers

LoCoMo papers usually drop the adversarial category (5), use GPT-class answer
models and their own judge prompt. This benchmark keeps category 5 (scored as "should decline", and split out in
`accuracy_unanswerable`), and uses the models you pick. Compare its numbers with its own baselines, not with papers.

## Judge agreement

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

- The judge marks answers correct more often than the labeller (0.340 vs 0.267): 20 false positives, 9 false negatives.
- Agreement per question type: adversarial 0.933, temporal 0.861, open-domain 0.750, multi-hop 0.739, single-hop 0.667.
- 26 answers give only a relative time ("last week", "last year"). The labeller marked all of them wrong, which is
  stricter than the judge's rule: a relative time is correct if, counted from the date of the conversation it refers
  to, it gives the right date. The judge accepted 7 of the 26. The second row of the table leaves these answers out.

The labels and verdicts are in [`published_results/judge_labels.csv`](../published_results/judge_labels.csv), so the
table can be recalculated: `zoo judge evaluate published_results/judge_labels.csv` gives the first row, and the same
command on a copy without the rows where `bare_relative_time` is 1 gives the second. The file holds only ids, question
types, the judge's verdicts, the labels and that 0/1 marker, with no dataset text or model answers. `qid` is the
conversation id plus the question's position in LoCoMo's own list, counted from 0 (`conv-26-q5`).

Repeat the check when the judge model or its prompt changes: `zoo judge sample <run_id> -n 150` writes
`reports/judge_labels.csv`, you fill in the `human` column (1 = right, 0 = wrong), and
`zoo judge evaluate reports/judge_labels.csv` prints the agreement. `zoo judge sample` overwrites that file, so copy your
labels somewhere else before running it again.
