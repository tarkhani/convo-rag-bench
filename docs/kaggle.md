# Kaggle runs

[Back to the README](../README.md)

`--target kaggle` runs a command on a free Kaggle GPU (about 30 hours a week).

## Setup

```
python -m pip install -e ".[kaggle]"      # or: pip install kaggle six
zoo remote setup                         # once: asks for the Kaggle username + API token (hidden input)
```
## What happens on each run

1. **Code + data → a private Kaggle dataset** (`<username>/ragzoo-run-code`). The benchmark code, `config.yaml`, stored
   context notes and memory stores go in one zip. It is uploaded only when something changed (a hash of the
   contents decides), so most runs upload nothing.
2. **A short notebook script → a private notebook** (`<username>/ragzoo-run`) on a T4 x2 GPU, with the dataset attached.
   The script is about 30 readable lines: the commands to run, the LLMs, the time limit, and the dataset version it
   expects. Everything else lives in `ragzoo/remote/kaggle_job.py`.
3. **On Kaggle:** installs what the chosen strategies and models need, pulls the LLMs into Ollama, runs the commands
   in order with timestamped progress (a `[heartbeat]` line every 5 minutes with GPU use), and copies results after each command.
4. **On the local machine:** waits, then pulls the results into `results/` and the leaderboard (column `target`), plus new context
   notes and memory stores. `--no-wait` returns at once; then `zoo remote status` and `zoo remote pull`.

## Several commands in one notebook

Models are pulled once and notes are shared. Put one `zoo` command per line in a text
file and run `zoo remote batch jobs.txt` (`--timeout MIN` per command, `--no-wait`). A command that times out is
stopped and the rest still run; finished results are kept.

## Settings

In `config.yaml` → `remote.kaggle`: `kernel_slug` (notebook name), `dataset_slug` (default
`<kernel_slug>-code`), `machine_shape` (GPU; default `NvidiaTeslaT4` = T4 x2), `llm` / `judge_model` (Ollama tags),
`command_timeout_min`. Needs a phone-verified Kaggle account (for GPU and internet). Don't open the notebook in the
Kaggle editor while a job runs: an editor session can cancel it. Watch it from the notebook's version page.
