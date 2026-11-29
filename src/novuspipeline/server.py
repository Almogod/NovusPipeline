"""
NovusPipeline MCP server: the entry point (`run_server`, `main`) and the public namespace.

The tools are defined by area in `novuspipeline.tools` and registered on `app.mcp`; they are
re-exported here under their old names, so `from novuspipeline.server import read_legacy_file`
keeps working. Run-time settings (`WORKSPACE_ROOT`, `TEST_TIMEOUT_SECONDS`) live in
`novuspipeline.app` only: set them there.
"""

import inspect
import os
import sys

from . import app, audit, auth, metrics, policy
from .app import (
    _ACCESS,
    _IN_TOOL,
    _LOG_LEVEL,
    _TOOL_KINDS,
    _WORKSPACE_LOCK,
    MAX_READ_FILE_SIZE_BYTES,
    MAX_TOOL_OUTPUT_CHARS,
    QUERY_EXPANSIONS,
    TOOL_KINDS,
    AccessControlMiddleware,
    _format_standard,
    _governed,
    _healthz,
    _is_git_metadata,
    _JsonLogFormatter,
    _read_source,
    _rel,
    _resolve_workspace_path,
    _ruff_settings,
    _standards,
    _tool,
    _truncate,
    _write_source,
    expand_query,
    handler,
    is_path_in_workspace,
    mcp,
    stderr_handler,
)
from .tools.analysis import (
    _broken_api,
    _codebase_context,
    analyze_legacy_codebase,
    generate_llm_modernization_proposal,
    get_local_llm_status,
)
from .tools.codebase import (
    find_similar_code,
    get_codebase_overview,
    get_file_context,
    index_codebase,
)
from .tools.files import (
    read_legacy_file,
)
from .tools.git_pr import (
    _pr_metadata_path,
    _write_pr_draft,
    create_git_migration_pr,
    finalize_git_migration_pr,
)
from .tools.gnn import (
    analyze_code_structure_gnn,
    get_gnn_model_status,
)
from .tools.modernize import (
    _IMPORT_SMOKE,
    _PYTEST_AVAILABLE,
    _SCRIPT_EXTENSIONS,
    _default_test_command,
    _floor_check,
    _has_pytest,
    _modernized_source,
    _test_count,
    apply_code_modernization,
    run_autonomous_modernization_pipeline,
)
from .tools.prompts import (
    modernization_workflow,
)
from .tools.rag import (
    get_rag_stats,
    ingest_rag_document,
    query_rag_guidelines,
    remove_rag_document,
    reset_rag_database,
    search_rag_by_id,
)
from .tools.reports import (
    format_modernization_report,
)
from .tools.rules import (
    add_modernization_rule,
    install_standard_pack,
    learn_from_history,
    list_modernization_standards,
    remove_modernization_rule,
)
from .tools.testing import (
    _ABSOLUTE_PATH,
    _BATCH_METACHARACTERS,
    _PARENT_PATH,
    _PROGRAM_OPTIONS,
    _SHELL_CHAINING,
    ALLOWED_TEST_COMMANDS,
    _execute_test_command,
    _python_interpreter,
    _validate_test_command,
    run_local_tests,
)

__all__ = [
    "ALLOWED_TEST_COMMANDS",
    "MAX_READ_FILE_SIZE_BYTES",
    "MAX_TOOL_OUTPUT_CHARS",
    "QUERY_EXPANSIONS",
    "TOOL_KINDS",
    "_ABSOLUTE_PATH",
    "_ACCESS",
    "_BATCH_METACHARACTERS",
    "_IMPORT_SMOKE",
    "_IN_TOOL",
    "_LOG_LEVEL",
    "_LOOPBACK",
    "_PARENT_PATH",
    "_PROGRAM_OPTIONS",
    "_PYTEST_AVAILABLE",
    "_SCRIPT_EXTENSIONS",
    "_SHELL_CHAINING",
    "_TOOL_KINDS",
    "_WORKSPACE_LOCK",
    "AccessControlMiddleware",
    "StartupError",
    "_JsonLogFormatter",
    "_broken_api",
    "_codebase_context",
    "_default_test_command",
    "_execute_test_command",
    "_floor_check",
    "_format_standard",
    "_governed",
    "_has_pytest",
    "_healthz",
    "_is_git_metadata",
    "_modernized_source",
    "_pr_metadata_path",
    "_python_interpreter",
    "_read_source",
    "_rel",
    "_resolve_workspace_path",
    "_ruff_settings",
    "_standards",
    "_test_count",
    "_tool",
    "_truncate",
    "_validate_test_command",
    "_write_pr_draft",
    "_write_source",
    "add_modernization_rule",
    "analyze_code_structure_gnn",
    "analyze_legacy_codebase",
    "app",
    "apply_code_modernization",
    "create_git_migration_pr",
    "expand_query",
    "finalize_git_migration_pr",
    "find_similar_code",
    "format_modernization_report",
    "generate_llm_modernization_proposal",
    "get_codebase_overview",
    "get_file_context",
    "get_gnn_model_status",
    "get_local_llm_status",
    "get_rag_stats",
    "handler",
    "index_codebase",
    "ingest_rag_document",
    "install_standard_pack",
    "is_path_in_workspace",
    "learn_from_history",
    "list_modernization_standards",
    "main",
    "mcp",
    "modernization_workflow",
    "prepare_server",
    "query_rag_guidelines",
    "read_legacy_file",
    "remove_modernization_rule",
    "remove_rag_document",
    "reset_rag_database",
    "run_autonomous_modernization_pipeline",
    "run_local_tests",
    "run_server",
    "search_rag_by_id",
    "stderr_handler",
]


class StartupError(RuntimeError):
    """The server must not start with this configuration."""


_LOOPBACK = ("127.0.0.1", "localhost", "::1")


def prepare_server(transport: str = "stdio", host: str = "127.0.0.1", allow_unauthenticated: bool = False) -> list[str]:
    """
    Validates the deployment configuration and installs authentication. Returns notes for
    stderr; raises StartupError instead of starting in an unsafe or unauditable state.
    """
    try:
        active = policy.current()
        log = audit.log_path()
    except policy.PolicyError as e:
        raise StartupError(str(e)) from e
    notes = []
    if log:
        problem = audit.check_writable(log)
        if problem:
            raise StartupError(problem)
        notes.append(f"Audit log: {log}")
    if active.sources:
        notes.append(f"Organization policy: {', '.join(active.sources)}")
    audit.TRANSPORT = f"mcp-{transport}"
    if transport != "http":
        return notes
    metrics_problem = metrics.check_token_config()
    if metrics_problem:
        raise StartupError(metrics_problem)
    if metrics.configured_token():
        notes.append(f"Metrics: GET /metrics (bearer {metrics.ENV_METRICS_TOKEN})")
    try:
        verifier, methods = auth.build_verifier()
    except auth.AuthConfigError as e:
        raise StartupError(str(e)) from e
    if verifier is None:
        if active.require_auth:
            raise StartupError("organization policy requires authentication for the HTTP transport; set "
                               f"{auth.ENV_TOKENS_FILE}, {auth.ENV_SHARED_TOKEN} or the NOVUS_OIDC_* variables.")
        if host not in _LOOPBACK:
            if not allow_unauthenticated:
                raise StartupError(
                    f"refusing to serve {app.WORKSPACE_ROOT} on {host} without authentication: anyone who can reach it "
                    f"could read and modify it. Configure {auth.ENV_TOKENS_FILE}, {auth.ENV_SHARED_TOKEN} or OIDC "
                    "(see docs/enterprise.md), or pass --allow-unauthenticated if a gateway in front authenticates.")
            notes.append(f"WARNING: serving on {host} without authentication (--allow-unauthenticated).")
    else:
        mcp.auth = verifier
        _ACCESS.enabled = True
        notes.append("Authentication: " + "; ".join(methods))
    return notes


def run_server(transport: str = "stdio", host: str = "127.0.0.1", port: int = 8000,
               allow_unauthenticated: bool = False) -> None:
    """Serve the MCP tools over stdio (launched by an MCP client) or HTTP."""
    try:
        notes = prepare_server(transport, host, allow_unauthenticated)
    except StartupError as e:
        print(f"Error: {e}", file=sys.stderr)
        raise SystemExit(2) from None
    for note in notes:
        print(note, file=sys.stderr)
    if transport == "http":
        # The Host/Origin check is what stops a web page in the user's browser from reaching a
        # local server (DNS rebinding). FastMCP leaves it off by default.
        guard = {"host_origin_protection": "auto"} \
            if "host_origin_protection" in inspect.signature(mcp.run_http_async).parameters else {}
        if not guard and not _ACCESS.enabled:
            print("WARNING: this FastMCP version cannot validate Host/Origin headers; a web page open in your "
                  "browser may be able to reach this server. Upgrade fastmcp or use the stdio transport.",
                  file=sys.stderr)
        mcp.run(transport="http", host=host, port=port, show_banner=False, log_level=_LOG_LEVEL, **guard)
    else:
        mcp.run(transport="stdio", show_banner=False, log_level=_LOG_LEVEL)



def main(argv: list[str] | None = None) -> None:
    """Console entry point: `novuspipeline [--workspace DIR] [--transport stdio|http]`."""
    import argparse

    from . import __version__

    parser = argparse.ArgumentParser(prog="novuspipeline", description="NovusPipeline MCP server")
    parser.add_argument("--workspace", help="codebase to modernize (default: NOVUS_WORKSPACE_ROOT or current directory)")
    parser.add_argument("--transport", choices=["stdio", "http"], default="stdio",
                        help="stdio for MCP clients that launch the server (default); http to serve over the network")
    parser.add_argument("--host", default="127.0.0.1", help="http only; the server has no authentication, so keep it local")
    parser.add_argument("--port", type=int, default=8000, help="http only")
    parser.add_argument("--allow-unauthenticated", action="store_true",
                        help="http only: serve a non-loopback address without authentication")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    args = parser.parse_args(argv)

    if args.workspace:
        app.WORKSPACE_ROOT = os.path.abspath(args.workspace)
    if not os.path.isdir(app.WORKSPACE_ROOT):
        parser.error(f"workspace '{app.WORKSPACE_ROOT}' is not a directory")

    run_server(args.transport, args.host, args.port, args.allow_unauthenticated)


if __name__ == "__main__":
    main()
