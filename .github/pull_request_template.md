## What and why

<!-- What changes, and the problem it solves. Link the issue: Fixes #123 -->

## How it was tested

<!-- Commands you ran and their results; new tests. -->

## Checklist

- [ ] `ruff check src tests`, `mypy`, `coverage run -m unittest discover -s tests` and `coverage report` pass (or `pre-commit run --all-files`)
- [ ] Tests cover the change; a fixed bug has a test that fails without the fix
- [ ] `CHANGELOG.md` has an entry under "Unreleased" for anything users or administrators notice
- [ ] Public interface changes follow [docs/versioning.md](../docs/versioning.md): the generated reference is regenerated (`python docs/gen_reference.py`), and anything removed or renamed was deprecated first
- [ ] Docs updated (README, `docs/`, `SECURITY.md`) where behavior or settings changed
- [ ] No secrets, tokens or proprietary code in the diff, tests or fixtures
