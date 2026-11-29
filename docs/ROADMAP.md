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

- [x] `uv.lock` with hashes: the container image installs it, CI tests and audits it
      (the package keeps ranges; the main test matrix still resolves fresh)
- [x] Pin the Docker base images by digest (python, uv), updated by Dependabot
- [x] Scan the container image with Trivy (pinned by digest, not through `trivy-action`);
      justified exceptions in `.trivyignore.yaml`; CI also runs weekly
- [x] OpenSSF Scorecard workflow
- [ ] Scorecard badge in the README, once the first results are published
- [x] Pin GitHub Actions by commit SHA (Scorecard "Pinned-Dependencies"); Dependabot keeps
      the SHA and its version comment current
- [ ] Lock the `[gnn]`/`[llm]` extras in images built with `EXTRAS` (CPU torch comes from a
      separate index, so they are resolved at build time today)
- [x] Replace ChromaDB with a SQLite guideline store (no new dependency; NumPy was not
      needed): core install 434 MB → 82 MB, no ignored advisories; 0.1.x stores migrate

## 3. Code quality gates

- [x] Coverage measured in CI (`locked` job) with a minimum (`fail_under = 68`, from 69.2%);
      raise it as tests are added (item 5)
- [x] mypy in CI for the linux, win32 and darwin code paths (`check_untyped_defs`); fixed the
      118 errors it reported, including two real bugs
- [x] `pre-commit` configuration (ruff, mypy, `uv lock --check`, file checks)
- [ ] Tighten mypy towards `strict` module by module (`disallow_untyped_defs` first)
- [x] Split `server.py` (2,100 lines) into `app.py` (shared MCP app, governance, settings) and
      `tools/` by area (11 modules, the largest about 410 lines); `server.py` is now the entry point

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
