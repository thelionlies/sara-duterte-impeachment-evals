# Sara Duterte Impeachment Evaluation

This workspace implements an Inspect-AI evaluation pipeline for Sara Duterte impeachment questions.

## Project structure

- `.env` — API keys and OpenRouter/OpenAI settings
- `pyproject.toml` / `uv.lock` — Python dependencies
- `data/questions.csv` — evaluation dataset
- `data/prep_dataset.py` — dataset loader and sample expansion
- `prompts/system_target.txt` — target model system prompt
- `prompts/judge.txt` — judge prompt template returning JSON scores
- `scorers/llm_judge.py` — custom judge scorer
- `tasks/sara_eval.py` — task definitions for the 4 conditions
- `run_evals.py` — evaluation entry point
- `notebooks/` — exploratory and analysis notebooks
- `results/` — generated evaluation outputs (gitignored)
- `logs/` — Inspect-AI eval logs (gitignored)

## Notes

- The judge model and target models are configured in `tasks/sara_eval.py` / `scorers/llm_judge.py`.
- `data/questions.csv` is the active dataset used by `tasks/sara_eval.py`.

## Setup

1. Install dependencies:

```bash
uv sync
```

2. Verify `.env` contains your OpenRouter settings:

```text
OPENAI_BASE_URL=https://openrouter.ai/api/v1
OPENAI_API_KEY=your_openrouter_key_here
OPENROUTER_API_KEY=your_openrouter_key_here
INSPECT_EVAL_LOG_DIR=./logs
```

## Run locally

### Full evaluation

```bash
python run_evals.py
```

### Test a single model/task

```bash
inspect eval tasks/sara_eval.py@sara_eval_en \
  --model openai/openai/gpt-4o \
  --limit 1
```

If `inspect` is not on your PATH, use the package CLI instead:

```bash
python -m inspect_ai eval tasks/sara_eval.py@sara_eval_en \
  --model openai/openai/gpt-4o \
  --limit 1
```

## What to run next

1. Run the single-task test with `--limit 1` to confirm the judge output and JSON parsing.
2. If the test passes, run the full script with `python run_evals.py`.
3. Use `inspect view` to inspect results once logs are generated.
