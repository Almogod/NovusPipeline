# Contributing

Everyone taking part is expected to follow the [Code of Conduct](CODE_OF_CONDUCT.md). Use the
issue forms for bugs and feature requests, and report vulnerabilities privately ([SECURITY.md](SECURITY.md)).

## Setup

```shell
git clone https://github.com/Almogod/NovusPipeline && cd NovusPipeline
python -m venv .venv && .venv/Scripts/activate        # source .venv/bin/activate on macOS/Linux
pip install torch --index-url https://download.pytorch.org/whl/cpu   # Linux/Windows: avoids CUDA wheels
pip install -e ".[gnn]" build twine ruff mypy coverage
```

Or, with the exact versions CI uses (core install, no torch):

```shell
pip install -r .github/ci/requirements-uv.txt
uv sync                       # creates .venv from uv.lock, including the dev tools
```

To run the checks below automatically before each commit:

```shell
pip install pre-commit && pre-commit install
```

## Checks (CI runs the same)

```shell
ruff check src tests
mypy                                        # settings in pyproject.toml; CI also runs --platform win32 and darwin
coverage run -m unittest discover -s tests -v   # git and file tests run in throwaway repositories
coverage report                             # fails below [tool.coverage.report] fail_under
python -m build && twine check dist/*
```

All of them must pass before merging. CI also runs:

```shell
python benchmarks/index_benchmark.py --check benchmarks/budgets.json   # index time and memory budgets
python -m novuspipeline.eval_gnn --gate                                # GNN quality (needs the [gnn] extra)
HYPOTHESIS_PROFILE=deep python -m unittest discover -s tests -p test_properties.py   # weekly: more examples
```

A property test that fails prints the smallest failing input: fix the bug, then add that input to
the test with `@example(...)` so it stays covered. When coverage goes up, raise `fail_under` in
`pyproject.toml` to the new level so it cannot slip back; never lower it to make a change pass.
New code should be typed: mypy checks function bodies even without annotations
(`check_untyped_defs`), but annotated signatures are what make the check useful.

## Documentation

The documentation in `docs/` builds into an MkDocs site; CI builds and checks it on every change.
It is not published (`pages.yml` can publish it with the landing page in `website/`, when run by hand).
The pages under `docs/reference/` are generated from the code and list the public interface
([docs/versioning.md](docs/versioning.md)): every tool, prompt, command, option, environment
variable, policy key and metric. After changing any of them:

```shell
python docs/gen_reference.py          # rewrite docs/reference/; CI fails (--check) when they are stale
pip install -r .github/ci/requirements-docs.txt
mkdocs serve                          # preview at http://127.0.0.1:8000/NovusPipeline/docs/
mkdocs build --strict -d /tmp/site && python docs/check_site.py /tmp/site   # what CI runs
```

The diff in `docs/reference/` is the interface change reviewers see. Renaming or removing an
item, or changing a default, follows the deprecation rules in `docs/versioning.md`, and the
CHANGELOG says what users must do. A new environment variable or policy key also needs a
description in `docs/gen_reference.py`, which fails when one is missing.

## Dependencies

`uv.lock` pins every dependency, with hashes, for the container image and the `locked` CI job;
the package itself keeps the version ranges in `pyproject.toml`. After changing dependencies in
`pyproject.toml`, regenerate the lock with the uv version in `.github/ci/requirements-uv.txt`
and commit both files (CI fails when they disagree):

```shell
pip install -r .github/ci/requirements-uv.txt
uv lock
``` Tests must not touch this repository, the
user's data directory or the network; use `WorkspaceTestCase` in
`tests/test_server.py` for anything that needs a workspace. New tools go in the matching
`novuspipeline/tools/` module (see docs/architecture.md, "Server modules").

## Design rules

These constraints are what makes the tool safe to point at production code;
changes that weaken them need a design discussion first.

- **Behavior preservation**: automatic rewrites must keep behavior. Anything
  that might not (LLM output, learned or standard fixes) is validated and
  verified by the project's tests before it is committed.
- **API stability**: never remove or rename a symbol other modules import; the
  pipeline rejects changes that would.
- **Scoped, isolated changes**: the pipeline works in a disposable worktree and
  commits only the file it modernized; it never edits the working copy, the
  checked-out branch, or pushes.
- **Sandboxed execution**: project code (tests) only runs through `sandbox.run`.
- **Workspace boundary**: file paths are resolved and checked against the workspace.
- **Clean stdio**: under the stdio transport, stdout is the JSON-RPC channel;
  log to stderr.
- **Honest output**: tools report what was actually done and which protections
  were active; failures raise MCP errors instead of returning success text.
- **Governed entry points**: register every tool with `_tool(kind)` and choose the
  kind honestly (`read`, `write`, `destructive`); roles, policy and the audit log
  all depend on it. New policy settings must fail closed and can only restrict.

## GNN and LLM

- `python -m novuspipeline.train_gnn --device auto` retrains the GNN;
  `python -m novuspipeline.eval_gnn` stress-tests a checkpoint. Record results
  in `docs/design-history.md` when replacing the bundled checkpoint.
- `python -m novuspipeline.eval_llm` compares the base LLM with a LoRA adapter.
  The LLM worker can run from a separate GPU environment: create a venv with
  CUDA torch and `pip install -e ".[llm]"`, then set `NOVUS_LLM_PYTHON` to its
  interpreter (a `.venv-llm` in the repository root is found automatically).

## Releases

Version numbers, deprecation and the support window follow [docs/versioning.md](docs/versioning.md).

1. Update `__version__` in `src/novuspipeline/__init__.py` and `CHANGELOG.md`.
2. Tag `vX.Y.Z` and publish a GitHub release; the `publish` workflow builds,
   checks that the tag matches the version, and uploads to PyPI with trusted
   publishing.
