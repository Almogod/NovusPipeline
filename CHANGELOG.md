# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- **Python upgrade readiness**: finds standard-library APIs that newer Pythons removed or deprecated (`imp`,
  `distutils`, `asyncore` in 3.12; `cgi`, `pipes`, `telnetlib` and the other PEP 594 modules in 3.13; `ast.Num`,
  `pkgutil.find_loader`, `urllib.request.URLopener` in 3.14; `collections.Mapping`, `base64.encodestring`,
  `inspect.getargspec` and others from earlier releases), resolving import aliases and skipping code that already
  handles the removal. Each finding (`PY-REMOVED-<name>` or `PY-DEPRECATED-<name>`) says what replaces it. The
  automatic modernizer rewrites the uses that have an exact equivalent (`collections.abc.*`, `base64.encodebytes`,
  `importlib.reload`, `shlex.quote`, `html.escape(s, quote=False)`, `logging.warning`, …) and removes the import of
  a removed module once nothing uses it; local-LLM proposals that use removed APIs are rejected.
- **Documentation** in `docs/` (an MkDocs site, built and checked in CI), with a reference generated from the code for every MCP tool and prompt, command-line
  option, environment variable, policy key, rule-pack field, endpoint and metric. CI fails when the reference
  and the code disagree, so interface changes show up in review.
- **Versioning, deprecation and support policy** (`docs/versioning.md`): what the public interface is, how it
  may change before and after 1.0, and which releases get bug and security fixes.
- Project governance: `CODE_OF_CONDUCT.md` (Contributor Covenant 2.1), `CODEOWNERS`, issue forms and a pull
  request template.

## [0.2.0]

### Added (organizations)
- **Organization policy** (`policy.toml` in the site config directory, plus `NOVUS_POLICY_FILE`; most
  restrictive wins): `disabled_tools`, `allow_destructive_tools`, `allow_untested`, `allow_llm`, `llm_offline`,
  `require_docker_sandbox`, `required_packs` (loaded last, so projects cannot override or weaken their rules),
  `branch_prefix`, `audit_log` and `require_auth`. Enforced for MCP calls, terminal commands and guided mode.
  An invalid policy fails closed. `novuspipeline policy` shows the effective settings.
- **HTTP authentication and roles**: hashed API tokens with expiry (`NOVUS_AUTH_TOKENS_FILE`,
  `novuspipeline token create`), a shared token (`NOVUS_AUTH_TOKEN`), and OIDC/JWT (`NOVUS_OIDC_JWKS_URI`,
  `NOVUS_OIDC_ISSUER`, `NOVUS_OIDC_AUDIENCE`). Roles `viewer`/`developer`/`admin` (scopes `novus:read`,
  `novus:write`, `novus:admin`) follow the tools' annotations; `tools/list` only shows what the caller may call.
- **Audit log** (`NOVUS_AUDIT_LOG` or the policy's `audit_log`): a hash-chained JSON line per tool call with
  caller, transport, arguments (long values hashed), outcome and duration, including refused calls; safe for
  several processes; `novuspipeline audit-log verify` checks the chain.
- `GET /healthz` for load balancers and orchestrators; `NOVUS_LOG_LEVEL` and `NOVUS_LOG_FORMAT=json`.
- Container image (`Dockerfile`: non-root, health check, JSON logs), published to GHCR on release.
- Releases carry a CycloneDX SBOM and signed build provenance; CI runs CodeQL, `pip-audit` and a container
  smoke test. `docs/enterprise.md` is the deployment guide.

### Changed (organizations)
- **The tokens file is reloaded when it changes**: new, revoked and expired tokens apply within a few
  seconds, without a restart. A file that becomes invalid disables its tokens until it is fixed.
- The container image creates `/home/novus/.local/share` and `/var/log/novuspipeline` owned by the
  server's user, so volumes mounted there are writable without running as root.
- **The HTTP transport refuses to serve a non-loopback address without authentication** (it used to warn).
  Configure authentication, or pass `--allow-unauthenticated` when a gateway in front authenticates.

### Changed
- `server.py` is split into `app.py` (the shared MCP application, governance and settings) and
  `novuspipeline.tools` (tools by area); the MCP tools, their schemas and behavior are unchanged, and
  `novuspipeline.server` still exports every tool. Scripts that set `server.WORKSPACE_ROOT` or
  `server.TEST_TIMEOUT_SECONDS` must set them on `novuspipeline.app` instead.
- **The guideline store is a local SQLite file** (`guidelines.sqlite3` in the data directory) instead of
  ChromaDB, with the same offline TF-IDF embeddings, rankings and RAG tools. A core install drops from
  121 packages (434 MB) to 67 (82 MB). On first use after upgrading, guidelines in the 0.1.x ChromaDB
  store (`chroma/` in the data directory), including added and edited ones, are migrated; the old
  directory is left untouched and can be deleted afterwards.
- **A run where zero tests executed is no longer a pass.** `run_autonomous_modernization_pipeline` used to
  commit when a project without tests exited 0. It now refuses, unless `allow_untested=true`, and even then
  only after a built-in floor check (the file must compile and import in the sandbox; an import that also
  fails on the original file is reported as inconclusive). Every result, PR draft and report starts with a
  `Verification:` line saying how many tests ran, or that none did.

### Added
- **AI governance**: a model card for the bundled GNN (`models/MODEL_CARD.md`: training data, metrics per
  label including which labels lack real-code evidence, limitations, intended use), kept in sync with the
  checkpoint by a test; `docs/ai.md` on what the GNN and the local LLM see, licences, and how to use another
  model; the policy setting `llm_models` (an allowlist of base models, optionally pinned to a revision, checked
  before the worker starts and by the worker); `NOVUS_LLM_REVISION` to pin the model download; Hugging Face
  telemetry disabled; `get_gnn_model_status` reports the checkpoint's SHA-256. New GNN checkpoints record
  their provenance (interpreter, libraries, and every training package with version and licence).
- **Shared-server operations**: Prometheus metrics at `/metrics` (tool calls, latency, denials, sandbox
  runs and timeouts, token reloads), served only when `NOVUS_METRICS_TOKEN` is set and only with that
  bearer token; `/readyz` (policy, workspace, audit log, tokens file, guideline store) and `/livez`
  probes next to `/healthz`; and reference deployments in `deploy/` (Docker Compose with nginx, and
  Kubernetes manifests) with TLS, rate and request-size limits, hardened containers and no egress.
- Python 3.14 support (tested in CI on Linux, Windows and macOS).
- Test depth: end-to-end tests that drive a separate server process through a whole workflow with a real
  MCP client over stdio and over authenticated HTTP; property-based tests (Hypothesis) for test-command
  validation, source parsing and rewriting, and configuration files; an index performance benchmark with
  budgets (`benchmarks/`); and a GNN quality gate (`python -m novuspipeline.eval_gnn --gate`), all in CI.
- Quality gates in CI: mypy (for Linux, Windows and macOS code paths), a minimum test coverage, and a
  pre-commit configuration that runs the same checks locally.
- Supply chain: `uv.lock` pins every dependency with hashes; the container image installs exactly
  that set on digest-pinned base images, applies Debian security updates and upgrades the base
  image's pip (whose vendored urllib3 and msgpack had advisories). CI checks the lock is current,
  runs the tests against it, audits it, scans the image with Trivy, and runs weekly. OpenSSF
  Scorecard publishes a supply-chain score. Every GitHub Action is pinned to a full commit SHA, so
  a moved or hijacked tag cannot change what CI or the release workflow runs.
- Built-in `baseline` security pack, active with no configuration: it blocks commits of files containing
  `verify=False` (S501), binding all interfaces (S104) and `raise` inside `except` without a cause (B904).
  Install a copy with `install_standard_pack baseline` to edit it, set `NOVUS_BASELINE=0` to turn it off, or
  mark a reviewed line `# noqa: S104`. Packs can now list Ruff codes under `[ruff] block`.
- Guided terminal mode: `novuspipeline` in a terminal asks for a project folder, then fixes every
  file it can, each test-gated and committed to a new `novus/modernize-<time>` branch; files whose
  tests failed are retried on top of the other fixes. `novuspipeline fix PATH --yes` does the same
  without questions (`--merge` fast-forwards your branch to the fixes, `--allow-untested` passes
  through to the pipeline).
- Command line interface: `overview`, `audit`, `context`, `modernize`, `apply`, `test`, `standards`,
  `guidelines`, `history`, `index`, `gnn`, `similar`, `status`, backed by the same functions as the MCP
  tools. Launched by an MCP client (no terminal), `novuspipeline` still starts the MCP server.
- `.novus_index/` contains its own `.gitignore`, so it no longer shows up in `git status`.

### Fixed
- **Security (denial of service):** a rule pack could freeze the server. A `pattern` that backtracks
  catastrophically (for example `^(a+)+$`) plus one matching line of code made indexing run for hours
  while holding the interpreter lock, which stopped every other request too, `/healthz` included.
  Project packs come from the repository, so anyone who can commit to it could do this. Such patterns
  are now refused with an explanation, and very long lines are not matched against patterns.
- Indexing on Python 3.12+ failed for a repository containing a file with certain text (for example a
  carriage return followed by U+0080): the tokenizer raised `UnicodeDecodeError`, which the
  string/comment masker did not handle. It now falls back to the unmasked source, as documented.
- Codebase-level analysis (cycles, dead code, clones, untested hotspots) took time quadratic in the
  number of files: 12 s for 4,000 files, now 0.5 s, with identical results.
- Refreshing the index after a change took seconds on large repositories with the GNN (the whole index
  was written with the slow pure-Python JSON encoder): 4.7 s to 1.6 s for 2,000 files; the file is
  byte-identical.
- A bare git repository is refused with a clear message; the pipeline used to report it as
  "no commits yet" and offer to initialize git in it.
- `add_modernization_rule` no longer reports an error for a rule it saved but that another active
  pack (for example one the organization policy requires) overrides; it says so instead.
- Found by the new type check, and harmless so far, but fixed so they cannot become bugs: a modernizer
  variable reused for the organization policy and the rule packs in the same function, and the local
  LLM worker's pipes used without checking that the worker started.

### Security
- **ChromaDB is no longer a dependency.** Its unfixed CVE-2026-45829, -45830, -45831 and -45833 (in
  Chroma's HTTP server, which NovusPipeline never ran) no longer apply, and the audit ignores none.
- Test commands may no longer contain absolute paths, `~` or `..`: they pointed
  out of the sandbox copy at real files (`pytest --basetemp=<dir>` empties that
  directory). Options that start another program are refused (`go test -exec`,
  `-toolexec`, `npm --script-shell`, `cargo --config`, `node -e`, Maven
  `plugin:goal` invocations).
- Sandboxed tests no longer inherit the server's stdin, which is the MCP channel
  under the stdio transport.
- Windows: sandboxed tests run with a low integrity level and cannot write
  outside the sandbox, including through the linked `node_modules`
  (`NOVUS_SANDBOX_LOW_INTEGRITY=0` to disable).
- pytest is detected without importing it from the project directory, which ran
  a `pytest.py` in the workspace outside the sandbox.
- The file tools refuse paths under `.git`.
- The HTTP transport validates `Host` and `Origin` headers on loopback addresses
  (DNS rebinding).
- GNN checkpoints load with `weights_only=True`; the LLM worker log moved from
  the shared temp directory to the user data directory.

### Changed
- A bare `except:` is narrowed to `except Exception:` only where the `try` block
  does not await, yield, exit or parse arguments; a re-raising handler becomes
  `except BaseException:`; other cases are reported for manual review.
- JavaScript/TypeScript: strings, comments, templates and regex literals are
  masked before detection. `var` becomes `let` only where that is provably
  equivalent, and `require()` is no longer rewritten to `import`.
- The pipeline verifies a JavaScript/TypeScript file with `npm test` (or
  `test_command`) and stops when there is neither, instead of running the
  Python tests.

## [0.1.0]

First public release.

### Added
- MCP server (`novuspipeline`, stdio or HTTP) with 27 annotated tools and a
  `modernization_workflow` prompt.
- Detection from five sources: built-in legacy rules, Ruff, a structural GNN
  (optional `[gnn]` extra, checkpoint bundled), codebase-level analysis (import
  cycles, dead code, clones, untested hotspots, god modules, deprecated internal
  APIs, unresolved dynamic imports), and smells learned from the repository's
  git history.
- Modernization standards: TOML rule packs (personal and per project) with
  detection, guidelines, automatic fixes and `warn`/`block` enforcement;
  built-in example packs `secure-defaults` and `python-312-ready`.
- Codebase index: import graph including dynamic imports, dependents and the
  API they use, related tests, per-function findings, risk ranking.
- Rewrites: behavior-preserving built-in rewrites, Ruff safe fixes, learned
  renames, standards fixes, and optional local-LLM proposals (`[llm]` extra)
  behind a validation gate.
- Sandbox for test runs: temporary project copy, scrubbed environment,
  memory/process limits, process-tree kill on timeout, network isolation on
  Linux or with Docker.
- Pipeline that modernizes one file in a disposable git worktree, verifies it
  with the related tests, and commits it to a branch without touching the
  working copy; PR description drafts and Markdown reports.
- Guideline store (ChromaDB, offline TF-IDF embeddings) with custom categories.
