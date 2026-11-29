# Versioning, deprecation and support

NovusPipeline follows [Semantic Versioning](https://semver.org/). This page says what counts
as its public interface, how that interface may change, and which releases get fixes.

## The public interface

These are covered by the rules below. Every item is listed, from the code, in the
[reference](reference/tools.md); CI fails when the code and the reference disagree, so any
change to the interface is visible in review.

| Area | Covered |
|---|---|
| MCP tools and prompts | names; parameter names, types and defaults; annotation kind, and so the role a caller needs |
| Tool results | that a failed call is an MCP error starting with `Error`, and that pipeline results start with a `Verification:` line. The rest of the wording is for people and models and may change in any release |
| Command line | commands, options and their defaults, exit codes |
| Configuration | `NOVUS_*` environment variables, organization policy keys and how they combine, `.novus/config.toml` |
| File formats | rule packs, the tokens file, audit log records and their hash chain |
| HTTP | the endpoints, the probe responses, metric names and labels |
| Container image | entry point, the user it runs as (uid 10001), the paths it reads and writes |

Not covered, and may change in any release: the Python modules themselves (import them at
your own risk; `novuspipeline.server` re-exports the tools for tests and scripts but is not an
API), the index in `.novus_index/` (rebuilt automatically), log message text, and the GNN's
scores (a retrained model changes them; see its model card).

## Releases

- **Patch** (`0.2.1`): fixes only. No interface change, except to close a security hole.
- **Minor** (`0.3.0`): new features. Before 1.0, a minor release may also change or remove
  interface items, following the deprecation rules below; the CHANGELOG lists each one under
  "Changed" or "Removed" with what to do.
- **Major** (from `1.0.0`): from 1.0 on, only a major release changes or removes interface items.

The version is in `src/novuspipeline/__init__.py`; a release is a GitHub release tagged
`vX.Y.Z` with a CHANGELOG section of the same version, which publishes to PyPI and the
container registry.

## Deprecation

An interface item is not removed or renamed without warning:

1. It is marked deprecated in a release: it keeps working, the CHANGELOG lists it under
   "Deprecated" with its replacement, its documentation says so, and using it produces a
   warning where one can be shown (a line on stderr, a note in the tool result, or in
   `novuspipeline policy`).
2. It is removed no earlier than the next minor release before 1.0, or the next major release
   from 1.0 on.

Exceptions, always listed in the CHANGELOG under "Security": a default may become safer
without a deprecation period when the old behavior was unsafe (0.2.0's refusal to serve a
non-loopback address without authentication is an example), and an input that was accepted
but dangerous may start being refused (0.2.0's check for rule-pack patterns that backtrack
catastrophically).

## Supported versions

| Version | Bug fixes | Security fixes |
|---|---|---|
| Latest minor release | yes | yes |
| The minor release before it | no | for 3 months after the latest minor came out |
| Older | no | no |

Fixes ship as patch releases of the supported versions. Report vulnerabilities privately
(see [SECURITY.md](https://github.com/Almogod/NovusPipeline/blob/main/SECURITY.md)).
