# AGENTS.md

Instructions for AI coding assistants working on this project.

## Project overview

This is an open-source educational tutorial that teaches journalists how to use large-language models to organize and analyze datasets. The primary deliverable is **Sphinx documentation** (in `docs/`), which is published at https://palewi.re/docs/first-llm-classifier/. The documentation includes Python code blocks that readers can copy and run themselves.

This is not a library or application.

## Tech stack

- **Python 3.13** (pinned in `.python-version`)
- **uv** for dependency management (`uv sync` to install)
- **Sphinx** with **MyST parser** for documentation (Markdown, not reStructuredText)
- **ruff** for linting and formatting, **ty** for type checks, **zizmor** for workflow checks
- **pytest** for testing
- **pre-commit** for git hooks

## Setup

```bash
make bootstrap   # Prepare this checkout and install locked dependencies
make serve       # Start live-preview docs server at localhost:8000
make check       # Fast lint, format, type and workflow checks
make verify      # Everything CI runs: checks, tests and a strict docs build
```

## Rules for this repository

- **Do not change tutorial text, code samples, or the commands the tutorial teaches** unless the task asks for it. If a lint or type rule would rewrite teaching code, exclude the file in `pyproject.toml` (see `[tool.ruff]` and `[tool.ty.src]`) and say so in the pull request. `download.py`, the docs pages, the README and `tests/notebook.ipynb` are left out of Ruff and the pre-commit style hooks for that reason.
- The `Documentation` workflow deploys to S3 on every push to `main`. Never dispatch it or merge to `main` without a person's approval.
- The tutorial uses LLM services (OpenAI, Anthropic, Groq, Hugging Face). Tests never call them. Never commit `.env` files or API keys, and never put a key in a docs page that gets built.

## Documentation conventions

Documentation lives in `docs/` as Markdown files parsed by MyST.

### Code blocks

Use fenced Python code blocks:

````
```python
print("hello")
```
````

### Highlighting new lines

When adding new lines of code to an existing block, use the `{emphasize-lines}` directive to highlight them so readers can see what changed:

````
```{emphasize-lines="3,4"}
```python
existing_line = True
new_line_one = True
new_line_two = True
```
````

### MyST extensions

The project enables `attrs_block` and `colon_fence` MyST extensions. Use `{note}`, `{warning}`, and other standard directives as needed.

## Python conventions

- **Keep code as simple as possible.** This is a tutorial for journalists, not a showcase for advanced Python. Favor clarity over cleverness.
- Use modern shorthand type hints (`list[str]`, `dict[str, int]`, `X | None` instead of `Optional[X]`).
- Use `pydantic.BaseModel` for structured data and LLM response schemas.
- Use `stamina` for retry logic.
- Use `tqdm` for console output formatting.
- Handle secrets via environment variables, never hardcode them.

## Notebook sync rule

**Always update `tests/notebook.ipynb` when you change documentation in `docs/`.** The notebook mirrors the tutorial content and must stay in sync with the docs.

## Testing

Run tests with:

```bash
make test
```

The test suite (`tests/test_docs_python.py`) validates that every Python code block in the documentation is syntactically valid. It parses all ` ```python ` blocks from `docs/*.md` and runs `ast.parse` on each one. Partial snippets (all-indented blocks or single-line definitions) are automatically skipped.

If you add or modify code blocks in the docs, run the tests to verify they parse correctly.

## Pre-commit hooks

Always run pre-commit hooks after making changes:

```bash
make hooks
```

Configured hooks: ruff lint + format, actionlint, detect-secrets, codespell, zizmor, ty (on push), and the usual whitespace, YAML/TOML/JSON/AST, private key and large file checks (99 MB limit). The tutorial text is left out of the style hooks.

Suppressing a lint rule needs a reason in `pyproject.toml` (per-file ignores), and `make check` fails if suppressions grow past `scripts/suppression_baseline.json`.

## CI pipeline

GitHub Actions (`.github/workflows/docs.yaml`) runs on every push:

1. **Test** — `uv run pytest tests/ -v`
2. **Build** — `sphinx-build -M html ./docs ./_build/`
3. **Deploy** — uploads to S3 (main branch only)

`.github/workflows/checks.yaml` runs `make check` and `make test`. CodeQL, Scorecard and an agent-skill validation workflow also run.
