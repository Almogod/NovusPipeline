# NovusPipeline

Codebase-aware legacy code modernization as an MCP server: it audits files against your
standards, Ruff, a structural GNN and what your team's git history shows, rewrites them, and
commits a change only after your tests pass in a sandbox, on a separate branch.

--8<-- "README.md:quickstart"

## Where next

- [Organizations and shared servers](enterprise.md): policy, authentication and roles, audit log,
  container image, reference deployments, monitoring.
- [AI and data](ai.md): what the GNN and the optional local LLM see, and how to control them.
- [Reference](reference/tools.md): every MCP tool, [command](reference/cli.md) and
  [setting](reference/settings.md), generated from the code.
- [Versioning and support](versioning.md): what is stable, how things are deprecated, which
  releases get fixes.
