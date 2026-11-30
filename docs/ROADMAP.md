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

- [x] Coverage measured in CI (`locked` job) with a minimum (`fail_under`, now 70 at 71.1%);
      raise it as tests are added (item 5)
- [x] mypy in CI for the linux, win32 and darwin code paths (`check_untyped_defs`); fixed the
      118 errors it reported, including two real bugs
- [x] `pre-commit` configuration (ruff, mypy, `uv lock --check`, file checks)
- [ ] Tighten mypy towards `strict` module by module (`disallow_untyped_defs` first)
- [x] Split `server.py` (2,100 lines) into `app.py` (shared MCP app, governance, settings) and
      `tools/` by area (11 modules, the largest about 410 lines); `server.py` is now the entry point

## 4. Operating as a shared service

- [x] Reference deployments in `deploy/`: Docker Compose with nginx (TLS, rate, connection and
      body-size limits, streaming timeouts) and Kubernetes manifests (restricted Pod Security,
      probes, NetworkPolicy without egress, Ingress limits); tested end to end
- [x] Prometheus metrics at `/metrics` (behind `NOVUS_METRICS_TOKEN`); `/readyz` and `/livez`
- [x] Reload the API tokens file without a restart (fail closed when it becomes invalid)
- [ ] Helm chart, if users ask for one (the kustomize manifests cover the same ground)
- [ ] More than one workspace per server process. Deferred: one server per repository is
      what the deployments and docs prescribe, and it isolates repositories from each other
      by process. What it would take, if per-process overhead becomes the problem:
      - per-request workspace selection (a route or session parameter per workspace), with
        `app.WORKSPACE_ROOT` turned into a context variable (all code already reads it there);
      - a lock, index and caches per workspace instead of per process;
      - tokens and roles scoped to workspaces, and the workspace in every audit record;
      - a policy per workspace, and probes and metrics labelled by workspace.

## 5. Testing depth

- [x] End-to-end tests over stdio and authenticated HTTP with a real MCP client (`tests/test_e2e.py`):
      a whole workflow against a separate server process, checking the repository and the audit log
- [x] Performance benchmark on generated repositories with budgets (`benchmarks/`, CI job
      `performance`). Found and fixed: quadratic codebase analysis (12 s to 0.5 s at 4,000 files) and
      slow index writes (4.7 s to 1.6 s per change at 2,000 files with the GNN)
- [x] Property-based tests (`tests/test_properties.py`) for test-command validation, parsing and
      rewriting, and configuration files; deep profile weekly. Found and fixed: a tokenizer crash on
      Python 3.12+ that broke indexing. Writing them also exposed a ReDoS in rule-pack patterns that
      froze the whole server (`tests/test_regex_safety.py`)
- [x] GNN quality gate in CI (`eval_gnn --gate`, `models/quality_gate.json`)
- [ ] Shard the index file, so a refresh writes only what changed (it rewrites the whole index:
      1.6 s per change at 2,000 files with the GNN, where the index is 59 MB)
- [ ] Reduce indexing memory with the GNN (1.4 GB peak at 2,000 files; 63 MB without)

## 6. AI/ML governance

- [x] Model card for `models/smell_gnn.pt` (`models/MODEL_CARD.md`, shipped with the model): identity and
      SHA-256, intended use, training data, per-label metrics with the real-code evidence behind them,
      limitations; `tests/test_model_card.py` fails when the checkpoint changes and the card does not
- [x] `docs/ai.md`: what the GNN and the local LLM see, what leaves the machine, the gates LLM output
      must pass, models and licences, how to use another model
- [x] Policy `llm_models` allowlist and `NOVUS_LLM_REVISION` pinning; Hugging Face telemetry off
- [x] Training records provenance (packages with versions and licences, interpreter, libraries)
- [ ] Retrain the GNN to record provenance for the shipped checkpoint, and add real-code examples of
      `PY-SMELL-002`, `-004` and `-005` (legacy corpora) so their accuracy is measured, not assumed

## 7. Project governance

- [x] `CODEOWNERS`, issue forms and pull request template, `CODE_OF_CONDUCT.md` (Contributor Covenant 2.1;
      reports through GitHub's "Report content" or a private advisory)
- [x] Versioning and deprecation policy (`docs/versioning.md`): the public interface, deprecation
      before removal, support window (latest minor; security fixes for the previous one for 3 months)
- [x] Documentation site (MkDocs Material, `pages.yml`) with a reference generated from the code for
      every tool, prompt, option, setting, metric and endpoint; CI fails when it is stale
- [ ] Enable "Reported content" moderation (code of conduct reports). The site is not published;
      `pages.yml` publishes it when run by hand, after enabling Pages
- [ ] Move the site to Zensical, Material's successor, before Material's end of maintenance
      (May 2027); the configuration carries over

## 8. Modernization coverage

- [x] Python upgrade readiness (`python_compat.py`): standard-library APIs removed or deprecated up to 3.14,
      found through import aliases, exact rewrites where they exist, verified against each CPython version in CI
- [ ] A target Python setting (`requires-python`, or the version being upgraded to), so findings for APIs
      removed after the target are warnings, not errors
- [ ] Third-party APIs removed in major releases (pandas 2, NumPy 2, SQLAlchemy 2, Django), as built-in rule packs
- [ ] JavaScript/TypeScript: a real parser (tree-sitter), so more than `var` can be rewritten safely
