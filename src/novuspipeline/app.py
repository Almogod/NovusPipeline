import json
import logging
import os
import sys
import time


class _JsonLogFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created)) + f".{int(record.msecs):03d}Z",
                 "level": record.levelname, "logger": record.name, "message": record.getMessage()}
        if record.exc_info:
            entry["exc"] = self.formatException(record.exc_info)
        return json.dumps(entry, ensure_ascii=False)


# All logging goes to stderr BEFORE fastmcp is imported: under stdio, stdout is the JSON-RPC
# channel. NOVUS_LOG_LEVEL (default CRITICAL) and NOVUS_LOG_FORMAT=json for log collectors.
_LOG_LEVEL = os.environ.get("NOVUS_LOG_LEVEL", "CRITICAL").strip().upper() or "CRITICAL"
if _LOG_LEVEL not in logging.getLevelNamesMapping():
    _LOG_LEVEL = "CRITICAL"
logging.basicConfig(level=_LOG_LEVEL, stream=sys.stderr)
for handler in logging.root.handlers[:]:
    logging.root.removeHandler(handler)
stderr_handler = logging.StreamHandler(sys.stderr)
stderr_handler.setLevel(_LOG_LEVEL)
if os.environ.get("NOVUS_LOG_FORMAT", "").strip().lower() == "json":
    stderr_handler.setFormatter(_JsonLogFormatter())
logging.root.addHandler(stderr_handler)
logging.root.setLevel(_LOG_LEVEL)

os.environ["FASTMCP_SHOW_SERVER_BANNER"] = "0"
os.environ["FASTMCP_LOG_LEVEL"] = _LOG_LEVEL

import contextlib
import contextvars
import functools
import inspect
import re
import threading
from typing import Any

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from fastmcp.server.middleware import Middleware
from mcp.types import ToolAnnotations

from . import (
    audit,
    auth,
    metrics,
    policy,
    standards,
)

# ---------------------------------------------------------------------------
# Server Initialization
# ---------------------------------------------------------------------------

mcp = FastMCP("NovusPipeline")

# Tools that modify the workspace (files, git, test runs) are serialized: they run in
# worker threads, and two concurrent pipeline runs must never interleave git operations.
_WORKSPACE_LOCK = threading.RLock()
_TOOL_KINDS: dict[str, dict[str, Any]] = {
    "read": {"read_only_hint": True, "destructive_hint": False, "idempotent_hint": True},
    "write": {"read_only_hint": False, "destructive_hint": False, "idempotent_hint": True},
    "destructive": {"read_only_hint": False, "destructive_hint": True, "idempotent_hint": False},
}


# Tool name -> annotation kind, for authorization and policy checks.
TOOL_KINDS: dict[str, str] = {}
# True while a tool runs: tools calling each other are one audited, policy-checked call.
_IN_TOOL: contextvars.ContextVar[bool] = contextvars.ContextVar("novus_in_tool", default=False)


def _governed(fn, kind: str):
    """
    `fn` with organization policy and auditing applied to the outermost call, whichever
    surface it came from (MCP, terminal command, guided mode). Nested tool calls pass through.
    """
    name = fn.__name__
    signature = inspect.signature(fn)

    @functools.wraps(fn)
    def governed(*args, **kwargs):
        if _IN_TOOL.get():
            return fn(*args, **kwargs)
        try:
            bound = signature.bind_partial(*args, **kwargs).arguments
        except TypeError:
            bound = {"args": list(args), **kwargs}
        active, problem = policy.current_or_none()
        denial = (problem and f"refused: {problem}") or (active.tool_denial(name, kind) if active else None)
        if denial:
            if active is not None:
                audit.record(name, kind, bound, "denied", workspace=WORKSPACE_ROOT, detail=denial)
            metrics.tool_call(name, kind, "denied")
            return f"Error: {denial}"
        token = _IN_TOOL.set(True)
        start = time.perf_counter()
        try:
            result = fn(*args, **kwargs)
        except BaseException as e:
            elapsed = time.perf_counter() - start
            audit.record(name, kind, bound, "error", workspace=WORKSPACE_ROOT, detail=f"{type(e).__name__}: {e}",
                         duration_ms=int(elapsed * 1000))
            metrics.tool_call(name, kind, "error", elapsed)
            raise
        finally:
            _IN_TOOL.reset(token)
        elapsed = time.perf_counter() - start
        outcome = audit.outcome_of(result)
        audit.record(name, kind, bound, outcome, workspace=WORKSPACE_ROOT,
                     result=result if isinstance(result, str) else "", duration_ms=int(elapsed * 1000))
        metrics.tool_call(name, kind, outcome, elapsed)
        return result
    return governed


def _tool(kind: str, timeout: float = 900.0):
    """
    Registers a tool with MCP annotations, a timeout, and thread execution. Results starting
    with "Error" are raised as ToolError so clients see isError=True. The returned function is
    the tool with policy and auditing applied (see `_governed`) and is otherwise the plain
    function, so tools can call each other and tests can call them directly.
    """
    def register(fn):
        TOOL_KINDS[fn.__name__] = kind
        governed = _governed(fn, kind)

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            if kind == "read":
                result = governed(*args, **kwargs)
            else:
                with _WORKSPACE_LOCK:
                    result = governed(*args, **kwargs)
            if isinstance(result, str) and result.startswith("Error"):
                raise ToolError(result)
            return result

        mcp.tool(wrapper, name=fn.__name__, timeout=timeout, run_in_thread=True,
                 annotations=ToolAnnotations(open_world_hint=False, **_TOOL_KINDS[kind]))
        return governed
    return register


class AccessControlMiddleware(Middleware):
    """
    Over authenticated HTTP: hides and refuses tools the caller's role does not cover, and
    tags each call with the caller's identity for the audit log. Tools disabled by
    organization policy are hidden from every caller.
    """

    def __init__(self) -> None:
        self.enabled = False  # set by run_server when a token verifier is configured

    def _caller(self) -> "audit.Caller | None":
        if not self.enabled:
            return None
        from fastmcp.server.dependencies import get_access_token
        token = get_access_token()
        return auth.caller_from_token(token) if token is not None else audit.Caller("anonymous", "none")

    def _visible(self, name: str, caller: "audit.Caller | None") -> bool:
        kind = TOOL_KINDS.get(name)
        if kind is None:
            return True
        active, _ = policy.current_or_none()
        if active is not None and active.tool_denial(name, kind):
            return False
        return caller is None or auth.allows(caller.scopes, kind)

    async def on_list_tools(self, context, call_next):
        tools = await call_next(context)
        caller = self._caller()
        return [t for t in tools if self._visible(t.name, caller)]

    async def on_call_tool(self, context, call_next):
        caller = self._caller()
        name = context.message.name
        kind = TOOL_KINDS.get(name)
        if caller is not None and kind is not None and not auth.allows(caller.scopes, kind):
            needed = auth.REQUIRED_SCOPE[kind]
            message = f"`{caller.principal}` is not permitted to call `{name}` (needs the {needed} scope)."
            with contextlib.suppress(Exception):
                audit.record(name, kind, dict(context.message.arguments or {}), "denied",
                             workspace=WORKSPACE_ROOT, detail=message, caller=caller)
            metrics.tool_call(name, kind, "forbidden")
            raise ToolError(f"Error: {message}")
        reset = audit.CALLER.set(caller) if caller is not None else None
        try:
            return await call_next(context)
        finally:
            if reset is not None:
                audit.CALLER.reset(reset)


_ACCESS = AccessControlMiddleware()
mcp.add_middleware(_ACCESS)


@mcp.custom_route("/healthz", methods=["GET"], include_in_schema=False)
async def _healthz(request):
    """Liveness/readiness for load balancers and orchestrators. Unauthenticated; reveals no paths."""
    from starlette.responses import JSONResponse

    from . import __version__
    active, problem = policy.current_or_none()
    healthy = active is not None and os.path.isdir(WORKSPACE_ROOT)
    body = {"status": "ok" if healthy else "unavailable", "version": __version__,
            "auth": _ACCESS.enabled, "policy": bool(active and active.sources)}
    if problem:
        body["error"] = "invalid organization policy"
    return JSONResponse(body, status_code=200 if healthy else 503)


@mcp.custom_route("/livez", methods=["GET"], include_in_schema=False)
async def _livez(request):
    """Liveness: the process is serving. Use for liveness probes (restarts fix nothing /readyz reports)."""
    from starlette.responses import JSONResponse
    return JSONResponse({"status": "ok"})


def readiness() -> tuple[bool, dict[str, str]]:
    """
    (ready, {check: "ok" | "failed" | "warning"}). Ready means every required check is ok;
    warnings do not block. The result names checks only: no paths, settings or error text.
    """
    from . import ingest_rag
    checks: dict[str, str] = {}
    active, problem = policy.current_or_none()
    checks["policy"] = "ok" if active is not None and not problem else "failed"
    root = WORKSPACE_ROOT
    checks["workspace"] = "ok" if os.path.isdir(root) else "failed"
    # The pipeline commits to branches, so a workspace without git is usable but limited.
    checks["workspace_git"] = "ok" if os.path.exists(os.path.join(root, ".git")) else "warning"
    try:
        log = audit.log_path()
    except policy.PolicyError:
        log, checks["audit_log"] = None, "failed"
    if log:
        checks["audit_log"] = "ok" if audit.check_writable(log) is None else "failed"
    used, token_problem = auth.tokens_file_status()
    if used:
        checks["auth_tokens_file"] = "failed" if token_problem else "ok"
    checks["guideline_store"] = "ok" if ingest_rag.store_usable() else "failed"
    ready = all(v != "failed" for v in checks.values())
    return ready, checks


@mcp.custom_route("/readyz", methods=["GET"], include_in_schema=False)
async def _readyz(request):
    """Readiness for load balancers and orchestrators: 200 when every required check passes, else 503."""
    import anyio
    from starlette.responses import JSONResponse
    ready, checks = await anyio.to_thread.run_sync(readiness)
    return JSONResponse({"status": "ready" if ready else "unavailable", "checks": checks},
                        status_code=200 if ready else 503)


@mcp.custom_route("/metrics", methods=["GET"], include_in_schema=False)
async def _metrics(request):
    """Prometheus metrics; only when NOVUS_METRICS_TOKEN is set, and only with that bearer token."""
    import anyio
    from starlette.responses import PlainTextResponse, Response
    if not metrics.configured_token():
        return Response(status_code=404)
    if not metrics.authorized(request.headers.get("authorization")):
        return Response(status_code=401, headers={"WWW-Authenticate": 'Bearer realm="metrics"'})
    ready, _ = await anyio.to_thread.run_sync(readiness)
    gauges = {"novus_ready": ("1 when /readyz would report ready.", 1.0 if ready else 0.0),
              "novus_auth_enabled": ("1 when the HTTP transport authenticates callers.", 1.0 if _ACCESS.enabled else 0.0)}
    return PlainTextResponse(metrics.render(gauges), media_type=metrics.CONTENT_TYPE)

# The codebase being modernized. Defaults to the server's working directory;
# set NOVUS_WORKSPACE_ROOT to point the server at another project.
WORKSPACE_ROOT = os.path.abspath(os.environ.get("NOVUS_WORKSPACE_ROOT") or os.getcwd())
MAX_READ_FILE_SIZE_BYTES = 5 * 1024 * 1024  # 5 MB safety limit
TEST_TIMEOUT_SECONDS = 600
MAX_TOOL_OUTPUT_CHARS = 20_000

QUERY_EXPANSIONS = {
    "async": ["asyncio", "httpx", "aiofiles", "taskgroup", "cancellederror", "concurrency"],
    "blocking": ["asyncio", "httpx", "time.sleep", "thread", "io"],
    "type": ["type hints", "mypy", "pyright", "pydantic", "strict", "union"],
    "security": ["sanitization", "path traversal", "pydantic", "zod", "injection", "whitelist"],
    "react": ["hooks", "usestate", "useeffect", "tanstack", "zustand", "context"],
    "typescript": ["strict", "tsconfig", "zod", "interface", "type guard"],
    "python2": ["print", "urllib2", "optparse", "subprocess", "future"],
}


def is_path_in_workspace(target_path: str) -> bool:
    """
    True if `target_path` resolves inside the workspace. Symlinks are resolved
    (a link inside the workspace pointing outside is rejected) and comparison is
    case-insensitive where the filesystem is (Windows).
    """
    root = os.path.normcase(os.path.realpath(WORKSPACE_ROOT))
    target = os.path.normcase(os.path.realpath(target_path))
    try:
        return os.path.commonpath([root, target]) == root
    except ValueError:  # different drives on Windows
        return False


def _is_git_metadata(full_path: str) -> bool:
    """
    True for anything under a `.git` directory. Hooks and `config` there are executed by
    git (so writing them is code execution outside the sandbox), and `config` can hold
    credentials, so the file tools neither read nor write them.
    """
    try:
        rel = os.path.relpath(os.path.realpath(full_path), os.path.realpath(WORKSPACE_ROOT))
    except ValueError:  # different drives on Windows
        return False
    return ".git" in os.path.normcase(rel).replace("\\", "/").split("/")


def _resolve_workspace_path(file_path: str) -> str:
    """Absolute path for a workspace-relative or absolute `file_path` (not yet validated)."""
    return os.path.abspath(file_path if os.path.isabs(file_path) else os.path.join(WORKSPACE_ROOT, file_path))


def _truncate(text: str, limit: int = MAX_TOOL_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    return f"[... {len(text) - limit} earlier characters truncated ...]\n" + text[-limit:]


def expand_query(query: str) -> str:
    """Expand natural language queries with domain tech synonyms for higher recall."""
    tokens = set(re.findall(r"[a-z0-9]+", query.lower()))
    expanded = set(tokens)
    for key, synonyms in QUERY_EXPANSIONS.items():
        if key in tokens:
            expanded.update(synonyms)
    return " ".join(expanded)


def _standards() -> "standards.Standards":
    return standards.load(WORKSPACE_ROOT)


def _rel(path: str) -> str:
    full = path if os.path.isabs(path) else os.path.join(WORKSPACE_ROOT, path)
    return os.path.relpath(full, WORKSPACE_ROOT).replace(os.sep, "/")


def _format_standard(rule: dict, score: float | None = None) -> str:
    relevance = f" (relevance: {round(score, 3)})" if score is not None else ""
    enforce = "blocks commits" if rule["enforce"] == "block" else "warning"
    return (f"### [standard: {rule['pack']}] `{rule['id']}` {rule['title']}{relevance}\n"
            f"_Severity {rule['severity']}, {enforce}; from `{rule['file']}`._\n\n{rule['guideline']}")


def _read_source(path: str) -> tuple[str, str]:
    """(text with "\\n" newlines, the file's newline style), so rewrites keep CRLF files CRLF."""
    with open(path, encoding="utf-8", errors="replace", newline="") as f:
        raw = f.read()
    return raw.replace("\r\n", "\n"), ("\r\n" if "\r\n" in raw else "\n")


def _write_source(path: str, text: str, newline: str) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(text.replace("\r\n", "\n").replace("\n", newline))


def _ruff_settings() -> tuple[list[str], list[str]]:
    active = _standards()
    return active.ruff_select, active.ruff_ignore
