"""MCP tools and helpers: validating and running test commands in the sandbox."""

import os
import re
import shlex
import shutil
import sys

from .. import app, metrics, sandbox
from ..app import _tool, _truncate

ALLOWED_TEST_COMMANDS = (
    "pytest [args]",
    "python -m pytest|unittest [args]",
    "python --version",
    "node --test [args]",
    "npm test [args]  /  npm run test[:name] [args]",
    "npx jest|vitest|mocha [args]",
    "cargo test | go test | mvn test | gradle test | ./gradlew test  [args]",
)
_SHELL_CHAINING = (";", "&&", "||", "`", "$(")
# Windows runs .cmd/.bat files through cmd.exe, which interprets these even
# though we never pass shell=True.
_BATCH_METACHARACTERS = set("&|<>^%!\"")
# The command runs in a copy of the project, so every path in it must be relative to the
# project. An absolute path would point back at the real files (or anywhere else on disk):
# `pytest --basetemp=<dir>` empties that directory, `--junitxml=<file>` overwrites a file.
_ABSOLUTE_PATH = re.compile(r"""(?:^|[=:,;\s"'@])(?:[\\/]|~|[A-Za-z]:[\\/])""")
_PARENT_PATH = re.compile(r"""(?:^|[\\/=:,;\s"'@])\.\.(?:[\\/]|$)""")
# Options that make a test runner start a program or evaluate code named on the command line.
_PROGRAM_OPTIONS = {
    "go": ("-exec", "-toolexec"),
    "cargo": ("--config",),
    "npm": ("--script-shell",),
    "node": ("-e", "--eval", "-p", "--print", "-i", "--interactive"),
}


def _validate_test_command(args: list[str]) -> str | None:
    """Error message if `args` is not an allowed test-runner invocation, else None."""
    for arg in args:
        if _ABSOLUTE_PATH.search(arg) or _PARENT_PATH.search(arg):
            return (f"Error: '{arg}' is not allowed in a test command: tests run in a copy of the project, so "
                    "paths must be relative to the project root (no absolute paths, `~` or `..`).")
    exe = os.path.basename(args[0]).lower()
    for suffix in (".exe", ".cmd", ".bat"):
        exe = exe[:-len(suffix)] if exe.endswith(suffix) else exe
    rest = args[1:]
    # `python -c ...` / `node -e ...` would turn the "test runner" into arbitrary code execution.
    if exe in ("python", "python3", "py"):
        ok = (len(rest) >= 2 and rest[0] == "-m" and rest[1] in ("pytest", "unittest")) or rest in (["--version"], ["-V"])
    elif exe == "pytest":
        ok = True
    elif exe == "node":
        ok = bool(rest) and rest[0] == "--test"
    elif exe == "npm":
        ok = bool(rest) and (rest[0] in ("test", "t") or
                             (len(rest) >= 2 and rest[0] == "run" and re.fullmatch(r"test(:[\w.-]+)?", rest[1]) is not None))
    elif exe == "npx":
        ok = bool(rest) and rest[0] in ("jest", "vitest", "mocha")
    elif exe in ("cargo", "go"):
        ok = bool(rest) and rest[0] == "test"
    elif exe in ("mvn", "gradle", "gradlew"):
        ok = "test" in rest and not any(a.startswith("exec") for a in rest)
    else:
        ok = False
    if not ok:
        return f"Error: '{' '.join(args)}' is not an allowed test command. Allowed: {'; '.join(ALLOWED_TEST_COMMANDS)}."
    for arg in rest:
        option = arg.split("=", 1)[0].lstrip("-")
        if arg.startswith("-") and any(option == blocked.lstrip("-") for blocked in _PROGRAM_OPTIONS.get(exe, ())):
            return f"Error: option '{arg.split('=', 1)[0]}' is not allowed in a test command (it runs another program or code)."
    if exe == "mvn" and any(":" in a for a in rest if not a.startswith("-")):
        return "Error: only Maven lifecycle phases are allowed in a test command, not plugin goals (`plugin:goal`)."
    return None


def _python_interpreter() -> str:
    """NOVUS_PYTHON, else the workspace's own virtualenv, else this server's interpreter."""
    if os.environ.get("NOVUS_PYTHON"):
        return os.environ["NOVUS_PYTHON"]
    for venv in (".venv", "venv"):
        for rel in (("Scripts", "python.exe"), ("bin", "python")):
            candidate = os.path.join(app.WORKSPACE_ROOT, venv, *rel)
            if os.path.isfile(candidate):
                return candidate
    return sys.executable


def _record_sandbox_run(res: sandbox.SandboxResult) -> None:
    if res.timed_out:
        outcome = "timeout"
    elif res.exit_code is None:
        outcome = "refused" if res.output.startswith("Error") else "error"
    else:
        outcome = "passed" if res.exit_code == 0 else "failed"
    metrics.sandbox_run(outcome, res.seconds if res.seconds else None)


def _execute_test_command(command: str, workspace: str | None = None,
                          disposable: bool = False) -> tuple[int | None, str]:
    """
    Runs an allowed test command in the sandbox (see sandbox.py) against `workspace`
    (default: the workspace root, copied first; pass disposable=True for a checkout that
    may be used directly, such as the pipeline's git worktree). Returns (exit code, or
    None if it could not run, and the output text including the isolation summary).
    """
    workspace = workspace or app.WORKSPACE_ROOT
    command = command.strip()
    if not command:
        return None, "Error: Empty command specified."
    for token in _SHELL_CHAINING:
        if token in command:
            return None, f"Error: Command contains dangerous shell chaining character '{token}'."
    try:
        args = shlex.split(command, posix=sys.platform != "win32")
    except ValueError as e:
        return None, f"Error: Could not parse command '{command}': {e}"
    if sys.platform == "win32":
        args = [a[1:-1] if len(a) >= 2 and a[0] == a[-1] and a[0] in "\"'" else a for a in args]

    error = _validate_test_command(args)
    if error:
        return None, error

    if os.path.basename(args[0]).lower().split(".")[0] in ("python", "python3", "py"):
        args[0] = _python_interpreter()
    else:
        resolved = shutil.which(args[0], path=os.pathsep.join([app.WORKSPACE_ROOT, os.environ.get("PATH", "")]))
        if resolved is None:
            return None, f"Error: '{args[0]}' was not found on PATH."
        if resolved.lower().endswith((".cmd", ".bat")) and any(set(a) & _BATCH_METACHARACTERS for a in args[1:]):
            return None, "Error: Arguments to a .cmd/.bat runner may not contain shell metacharacters (& | < > ^ % ! \")."
        args[0] = resolved

    try:
        res = sandbox.run(args, workspace, app.TEST_TIMEOUT_SECONDS, copy=not disposable)
        _record_sandbox_run(res)
    except OSError as e:
        return None, f"Error executing test command '{command}': {e}"
    if res.exit_code is None and not res.timed_out and res.output.startswith("Error"):
        return None, res.output  # refused before running (e.g. a sandbox the policy requires is unavailable)
    isolation = "Sandbox: " + "; ".join(res.isolation)
    if res.timed_out:
        return None, (f"Error: Command '{command}' timed out after {app.TEST_TIMEOUT_SECONDS} seconds "
                      f"(process tree killed).\n{isolation}\n{_truncate(res.output)}")
    output = ["=== OUTPUT ===", res.output] if res.output else []
    output += [isolation, f"\nExit Code: {res.exit_code}"]
    return res.exit_code, _truncate("\n".join(output))


@_tool("write")
def run_local_tests(command: str) -> str:
    """
    Runs a test-suite command in a sandbox and returns its console output and exit code.
    The sandbox runs against a temporary copy of the project (your files cannot be
    modified) with a scrubbed environment (no tokens or keys; home/temp redirected) and
    memory/process limits; the whole process tree is killed on timeout. The output states
    which protections were active. Only test-runner invocations are allowed (e.g.
    `python -m pytest`, `python -m unittest discover`, `npm test`, `cargo test`); `python`
    resolves to the workspace virtualenv when one exists.
    """
    return _execute_test_command(command)[1]
