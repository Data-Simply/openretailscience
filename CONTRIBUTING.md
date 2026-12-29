# Welcome Contributors

Hi there! Thank you for even being interested in contributing to OpenRetailScience.
As an open-source project in a rapidly developing field, we are extremely open to contributions—
whether they involve new features, improved infrastructure, better documentation, or bug fixes.

## Guidelines

### Ways to contribute

There are many ways to contribute to OpenRetailScience. Here are some common ways people contribute:

* Documentation: Help improve our docs, including this one!
* Code: Help us write code, fix bugs, or improve our infrastructure.
* Integrations: Help us integrate with your favorite vendors and tools.
* Discussions: Help answer usage questions and discuss issues with users.

### GitHub Issues

Our issues page is kept up to date with bugs, improvements, and feature requests.

If you start working on an issue, please assign it to yourself.

If you are adding an issue, please try to keep it focused on a single, modular bug, improvement, or feature.
If two issues are related or blocking, please link them rather than combining them.

We will try to keep these issues as up-to-date as possible.
With the rapid rate of development in this field, some may get out of date.
If you notice this happening, please let us know.

### GitHub Discussions

We have a [discussions](https://github.com/Data-Simply/openretailscience/discussions) page
where users can ask usage questions, discuss design decisions, and propose new features.

If you are able to help answer questions, please do so!
This will allow the maintainers to spend more time focused on development and bug fixing.

### Development setup

```bash
uv sync
uv run pre-commit install  # the hooks mirror CI: ruff and conventional commits on commit, pytest on push
uv run pytest
```

To test every supported Python version (uv downloads any that are missing, and leaves `.venv` alone):

```bash
for v in 3.11 3.12 3.13 3.14; do uv run --isolated --locked --python $v pytest; done
```

Integration tests run the analyses against PySpark, BigQuery, Snowflake, Databricks, SQL Server and Oracle. See
[tests/integration/README.md](tests/integration/README.md) for credentials and commands.

### Keeping the agent skill and docstring examples current

AI agents read the public API in two places. OpenRetailScience ships an AI-agent skill at
`openretailscience/.agents/skills/using-openretailscience/` (installed by
`openretailscience.skills.install_skills`). Its `SKILL.md` and `references/*.md`
describe the public API — analyses, plots, options, and how to connect to data.
Agents that haven't loaded the skill read docstrings instead, through `help()`, so
every class and function exported by `analysis`, `segmentation` and `utils`, and
each plot module's `plot()`, has an `Examples:` section showing the call.

If you add, rename, or remove a public class, function, plot, or option, update
the skill and the docstring example in the same PR. Write the example with the
same call pattern as the matching `scripts/example_*.py`, in about five lines.
`tests/test_skills.py` re-executes every skill import example and every bundled
example script, and it requires the reference files under `references/` and the
links pointing at them to match exactly, so a new reference file must also be
linked from the skill. `tests/test_docstring_examples.py` fails when an
exported class or function, or a `plot()`, has no example, and runs each one
with `pd`, `ibis` and a sample `transactions` frame in scope. Run both before
pushing.

### Getting Help

Our goal is to have the simplest developer setup possible.
Should you experience any difficulty getting setup, please contact a maintainer!
Not only do we want to help get you unblocked, but we also want to make sure that the process is smooth for future contributors.

In a similar vein, we do enforce certain linting, formatting, and documentation standards in the codebase.
If you are finding these difficult (or even just annoying) to work with, feel free to contact a maintainer for help.
We do not want these to get in the way of getting good code into the codebase.

### Recognition

If your contribution has been included in a release, we will add you to the README.md and note you as a contributor.
