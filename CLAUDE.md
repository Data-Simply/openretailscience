# OpenRetailScience Development Guide

## Simplicity Criterion

Weigh every change as improvement magnitude vs. complexity cost. A marginal gain that brings in a new abstraction,
parameter or layer of indirection is rarely worth it, and removing code while preserving behavior is one of the best
outcomes available. Prefer deleting a code path to guarding it, write three similar lines rather than a helper for one
caller, and choose flat, explicit code over dispatch tables and extension points. If a refactor needs more special
cases or justifying comments as it goes, stop and look for a smaller change.

## Agent Skill Maintenance

The package ships an AI-agent-facing skill at `openretailscience/.agents/skills/using-openretailscience/`
(`SKILL.md`, `references/*.md`, `scripts/example_*.py`). Agents read it as API documentation, so a stale example
silently teaches a broken or outdated pattern. When a change touches public API surface (a renamed, added or removed
parameter, a changed default, a new recommended utility, a deprecated pattern), update the affected skill files.
`tests/test_skills.py::TestExampleScripts` only catches scripts that raise, not ones that still run but no longer
reflect best practice.

The `Examples:` section of each class and function exported by `analysis`, `segmentation` and `utils`, and of each
plot module's `plot()`, is the other place agents learn the API (via `help()` or `__doc__`). Update it with the skill,
using the same call pattern as the matching `example_*.py` script. Keep it to about five lines: the call and what a
user does next with the result, with no display-only steps (`.iloc`, column listings, rounding to fit). Show at most a
few rows of a printed table and end it with a `...` line. Put a class's example in the class docstring, not
`__init__`'s; that is the one `__doc__` returns. `tests/test_docstring_examples.py` fails if one is missing,
and runs each with ELLIPSIS and with `pd`, `ibis` and sample `transactions` in scope: an Ibis table, or a DataFrame for
the plots.

Except for plots, examples and scripts start from an Ibis table named for what it holds (`transactions`, never `df`),
and keep joins, filters and per-customer results in the database with `.table`. Call `.df` or `.execute()` only on small
results.

## Build & Test Commands

Always run Python through `uv run` so the project's environment is used.

- Tests: `uv run pytest` (skips `tests/integration`, which needs backend drivers and services; see its README). For
  one test, use `uv run pytest -k "test_name"` unless you already know its full node path; don't guess it.
- Lint and format: `uv run ruff check --fix` and `uv run ruff format`
- Docs: `uv run python docs/scripts/build_docs.py` builds the site and runs every `markdown-exec` block. Check with
  this, not `zensical build --strict`, which passes when a block raises

## Git and PRs

- Do not stage files or commit unless asked. Unrequested commits get pushed and run up CI costs, and some review
  commands only inspect uncommitted changes.
- When asked to commit, first run `uv run pre-commit install`; the hooks (ruff and conventional commits on commit,
  pytest on push when package code changes) catch most CI failures locally.
- PR titles must be conventional commits, and every PR needs exactly one of the `major-change` (a release-notes
  headline) or `minor-change` labels.
- `main` uses a merge queue. When asked to merge:
  1. Wait for the checks, then fix the Claude review's findings (`claude-review` passes even with findings).
  2. Ask the user about any finding you disagree with or that needs their decision.
  3. Queue the PR with the command below, not `gh pr merge`, which relies on auto-merge (off in this repo).
  4. Watch until `gh pr view <number> --json state` shows `MERGED`; a failed check or conflict drops it from the queue.

  ```bash
  gh api graphql -f id="$(gh pr view <number> --json id -q .id)" \
    -f query='mutation($id: ID!) { enqueuePullRequest(input: {pullRequestId: $id}) { clientMutationId } }'
  ```

## Code Style

Follow the Google Python Style Guide. Ruff enforces its docstring convention, annotations and import rules. Fix its
findings; add a `noqa` with the code and reason only where a rule cannot be met (e.g. `ANN401` on forwarded
`**kwargs`), and never for `TC003`: move the import into an `if TYPE_CHECKING:` block instead.

Beyond that:

- Docstrings have Args, Returns and Raises sections where they apply, and specify argument and return types.
- Prefix private functions and methods with `_`.
- Comments, docstrings and docs say only what the reader cannot get from the code. Cut restatements of the code,
  change history (it belongs in the commit message) and self-justification. A public API's `Examples:` section is
  load-bearing; never remove it because the skill has the same example.
- Check for None with `my_var is not None` and for empty lists with `len(my_list) > 0`, not `if my_var:`.
- Validate inputs at public API boundaries with specific exceptions and descriptive messages. Private functions do not
  re-validate. Every code path returns or raises; if/elif chains dispatching on a parameter end with an explicit
  `raise`.
- Shared validation helpers belong in `openretailscience/core/validation.py`, not in metric-specific modules.
- Assume Ibis datasets can be 1B–10B rows. Avoid redundant operations (e.g. `.nunique()` on already-deduplicated
  data) and prefer the cheapest correct operation. Keep pandas and numpy code vectorized: no row-wise loops,
  `.apply()`, `.iterrows()` or converting a Series to a list to iterate it.
- Use specific types in annotations, not `Any` or `object`.
- Keep annotations Python 3.11-compatible: use `from __future__ import annotations` and import newer typing
  constructs like `Self` inside `if TYPE_CHECKING:` blocks.
- No nested `def` or `async def` inside another function. Lift helpers to module scope and pass outer state as
  explicit parameters. Lambdas are fine.

## Tests

Use red/green TDD for features, bug fixes and significant refactors: write the failing test, run it with `uv run pytest`
and see it fail, then make it pass. Pyright diagnostics are not a substitute for running the tests. Skip it for
trivial changes. The rest of the test-writing rules live in `tests/CLAUDE.md`.
