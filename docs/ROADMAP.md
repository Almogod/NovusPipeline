# Roadmap

What the project still needs to be ready for production use in organizations, in priority
order. Tick items off as they land and link the pull request.

## 1. Release readiness

- [x] Pin CI and release tooling (ruff, build, twine, pip-audit, cyclonedx-bom) in
      `.github/ci/requirements-*.txt`, updated by Dependabot
- [x] Test on Python 3.14 (CI matrix and classifiers)
- [x] Version 0.2.0 and CHANGELOG cut (0.1.0 is on PyPI)
- [ ] Protect `main` with a ruleset: pull requests required, force pushes and deletion
      blocked, required status checks (`lint`, `build`, `dependency-audit`, `container`,
      `test (…)`, CodeQL `analyze (…)`)
- [ ] Required reviewer on the `pypi` environment, so every upload is approved
- [ ] Publish the `v0.2.0` GitHub release (runs `publish.yml`)

## 2. Reproducibility and supply chain

- [ ] Lockfile or constraints file for CI and the Docker image (the package keeps ranges)
- [ ] Pin the Docker base image by digest (`python:3.13-slim@sha256:…`)
- [ ] Scan the container image (Trivy or Grype): `pip-audit` does not cover Debian packages
- [ ] OpenSSF Scorecard workflow and badge
- [ ] Consider replacing ChromaDB with SQLite + NumPy for the small TF-IDF guideline store:
      ChromaDB accounts for most of the install and carries unfixed advisories
      (see SECURITY.md, "Dependency advisories")

## 3. Code quality gates

- [ ] Coverage measurement in CI with a minimum threshold
- [ ] Type checking (mypy or pyright) in CI
- [ ] `pre-commit` configuration (ruff, type checker)
- [ ] Split `server.py` (about 2,100 lines) into modules by tool area

## 4. Operating as a shared service

- [ ] Reference deployment: docker-compose with Caddy or nginx (TLS, rate and body-size
      limits); Helm chart or Kubernetes manifests
- [ ] Metrics (Prometheus `/metrics` or OpenTelemetry): tool calls, latency, errors,
      sandbox timeouts; a readiness endpoint next to `/healthz`
- [ ] Reload API tokens without a restart
- [ ] More than one workspace per server process

## 5. Testing depth

- [ ] End-to-end tests over the HTTP transport with a real MCP client
- [ ] Performance tests on large repositories (indexing time, memory, graph size)
- [ ] Fuzz or property-based tests for source parsing and the sandbox's command checks
- [ ] Run `eval_gnn.py` in CI and fail on model quality regressions

## 6. AI/ML governance

- [ ] Model card for `models/smell_gnn.pt`: training data, metrics, limitations, intended use
- [ ] Statement on what the local LLM sees, model sources and licences, and how to use
      another model

## 7. Project governance

- [ ] `CODEOWNERS`, issue and pull request templates, `CODE_OF_CONDUCT.md`
- [ ] Versioning and deprecation policy (tool names, settings, policy file) and support window
- [ ] Hosted documentation site with a reference for every tool and setting
