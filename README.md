# Agentic Data Science

Local-first, AI-assisted tabular analysis: upload a CSV, review quality, explore, train
leakage-safe baseline models, and download a traceable report. LLM explanations are optional.

## Setup (Windows, macOS, Linux)

```bash
git clone [REPO_URL] && cd agentic-data-science
uv lock                    # first time only: generates uv.lock; commit it afterwards
uv sync --extra llm        # use `uv sync` alone if you will not use Ollama/Gemini
cp .env.example .env       # Windows: copy .env.example .env
```

## Fill these placeholders before running

| Placeholder | Where | Needed when |
|---|---|---|
| `[REPO_URL]` | README / git remote | cloning or publishing |
| `[PROJECT_DESCRIPTION]` | `pyproject.toml` | packaging metadata |
| `[LICENSE_TEXT]`, `[YEAR]`, `[LICENSE_HOLDER]` | `LICENSE` | publishing |
| `[API_KEY]` -> `GEMINI_API_KEY` | `.env` | only for the Gemini provider |
| `[GEMINI_MODEL]` -> `GEMINI_MODEL` | `.env` | only for the Gemini provider |
| `[DATASET_PATH]` -> `SAMPLE_DATASET_PATH` | `.env` | only if you move the bundled sample |

`.env` is gitignored. The app reads real environment variables, so export the values from `.env`
in your shell (or the host's secret store) before starting it. Leave `LLM_PROVIDER=none` for
a fully offline run. Blank `DATABASE_URL` means stateless mode.

## Run

```bash
uv run streamlit run app/Home.py
```

Optional local LLM: install Ollama, `ollama pull llama3.2:latest`, then set `LLM_PROVIDER=ollama`.
Cloud LLM (Gemini) requires explicit in-app consent and sends only aggregate facts.

## Quality gates

```bash
uv run ruff check . && uv run ruff format --check .
uv run mypy src
uv run pytest -q
```

## Deployment

Streamlit Community Cloud: public repo with no secrets or private data, entry point
`app/Home.py`, secrets via platform settings, LLM disabled, synthetic data only. Re-check
free-tier limits immediately before deploying. Do not enable paid billing without approval.

## Limitations

Free hosted demos are not suitable for confidential data. Model metrics come from one held-out
split and do not guarantee performance on unseen data. Correlation and feature importance are
not causal.