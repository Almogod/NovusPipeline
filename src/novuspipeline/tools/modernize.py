"""MCP tools: applying modernizations and the test-gated autonomous pipeline."""

import contextlib
import os
import re
import shlex
import shutil
import subprocess
import sys

from .. import app, codebase_context, history_learner, local_llm, policy, sandbox
from ..app import (
    _is_git_metadata,
    _read_source,
    _rel,
    _resolve_workspace_path,
    _standards,
    _tool,
    _truncate,
    _write_source,
    is_path_in_workspace,
)
from ..modernizer import CodeModernizer, LegacySmellDetector
from . import testing
from .analysis import _broken_api, _codebase_context, analyze_legacy_codebase
from .git_pr import _write_pr_draft
from .rag import query_rag_guidelines
from .testing import _python_interpreter


def _modernized_source(path: str, original: str, modernized_code: str = ""
                       ) -> tuple[str | None, list[str], str | None]:
    """(new code, change notes, error) for a file's content; nothing is written."""
    if modernized_code.strip():
        return modernized_code, ["Applied LLM / user-supplied modernized code."], None
    if path.endswith(".py"):
        new, notes = CodeModernizer.modernize_python(original)
        # Pure renames the team made consistently in its own history; still test-gated by the caller.
        new, learned_notes = history_learner.get_learner(app.WORKSPACE_ROOT).apply_fixes(new)
        # The organization's standards last, so their fixes win.
        new, standard_notes = _standards().apply_fixes(new, _rel(path))
        return new, notes + learned_notes + standard_notes, None
    if path.lower().endswith(_SCRIPT_EXTENSIONS):
        new, notes = CodeModernizer.modernize_typescript(original, path)
        return new, notes, None
    return None, [], "Error: Automated modernization rules not implemented for this file extension"


@_tool("destructive")
def apply_code_modernization(file_path: str, modernized_code: str = "") -> str:
    """
    Phase 3 Tool: Applies modernization changes to a file safely. Creates a backup snapshot (.bak)
    before writing edits. If modernized_code is omitted, auto-applies rule-based refactorings.

    Args:
        file_path:        Target file path within workspace.
        modernized_code:  Optional custom refactored code string. If empty, uses automated rules.
    """
    try:
        full_path = _resolve_workspace_path(file_path)

        if not is_path_in_workspace(full_path):
            return f"Error: Path '{file_path}' is outside authorized project workspace."
        if _is_git_metadata(full_path):
            return f"Error: '{file_path}' is git metadata, which this server does not read or modify."

        if not os.path.isfile(full_path):
            return f"Error: File '{file_path}' does not exist."

        original_code, newline = _read_source(full_path)

        new_code, applied_changes, error = _modernized_source(full_path, original_code, modernized_code)
        if error or new_code is None:
            return f"{error} ('{file_path}')"

        notes = "\n".join(f"  - {c}" for c in applied_changes)
        if new_code == original_code:
            return f"No applicable automated transformations for '{file_path}'; file left unchanged.\n{notes}"

        warning = ""
        if full_path.endswith(".py"):
            ctx, _ = _codebase_context(file_path)
            broken = _broken_api(new_code, ctx["api_surface"]) if ctx else []
            if broken:
                warning = (f"\n⚠️ WARNING: other modules import {', '.join(f'`{n}`' for n in broken)} from this "
                           f"file, which the new code no longer defines.")

        shutil.copyfile(full_path, full_path + ".bak")
        _write_source(full_path, new_code, newline)

        return (
            f"Successfully updated '{file_path}'.\n"
            f"Backup created at '{file_path}.bak'.\n"
            f"Applied Transformations:\n{notes}{warning}"
        )
    except Exception as e:
        return f"Error applying modernization to '{file_path}': {e!s}"


_PYTEST_AVAILABLE: dict = {}
_SCRIPT_EXTENSIONS = (".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs")


def _has_pytest(python: str) -> bool:
    """
    Whether `python` can run pytest, found without running anything from the workspace:
    this happens outside the sandbox, where `import pytest` in the project directory would
    execute a `pytest.py` planted there, and a virtualenv inside the workspace is itself
    project content.
    """
    import glob
    import importlib.util
    import tempfile

    if os.path.normcase(os.path.abspath(python)) == os.path.normcase(os.path.abspath(sys.executable)):
        return importlib.util.find_spec("pytest") is not None
    if is_path_in_workspace(python):
        venv = os.path.dirname(os.path.dirname(os.path.abspath(python)))
        site_dirs = [os.path.join(venv, "Lib", "site-packages"), *glob.glob(os.path.join(venv, "lib", "python*", "site-packages"))]
        return any(os.path.isdir(os.path.join(d, "pytest")) or os.path.isfile(os.path.join(d, "pytest.py"))
                   for d in site_dirs)
    try:  # NOVUS_PYTHON: an interpreter the user configured; isolated mode, neutral directory
        return subprocess.run(
            [python, "-I", "-c", "import importlib.util, sys; sys.exit(importlib.util.find_spec('pytest') is None)"],
            cwd=tempfile.gettempdir(), stdin=subprocess.DEVNULL, capture_output=True, timeout=60).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _default_test_command(ctx: dict | None, file_path: str = "") -> str:
    """
    Tests that import the file (from the import graph) if any, else the whole suite. For a
    JavaScript/TypeScript file: `npm test` if the project defines it, else "" (the Python
    suite says nothing about a script change, so there is no default to fall back on).
    """
    if file_path.lower().endswith(_SCRIPT_EXTENSIONS):
        import json
        try:
            with open(os.path.join(app.WORKSPACE_ROOT, "package.json"), encoding="utf-8") as f:
                scripts = json.load(f).get("scripts") or {}
        except (OSError, ValueError, AttributeError):
            scripts = {}
        return "npm test" if isinstance(scripts, dict) and scripts.get("test") else ""
    python = _python_interpreter()
    if python not in _PYTEST_AVAILABLE:
        _PYTEST_AVAILABLE[python] = _has_pytest(python)
    tests = (ctx or {}).get("related_tests", [])
    if _PYTEST_AVAILABLE[python]:
        return "python -m pytest -q " + " ".join(shlex.quote(t) for t in tests) if tests else "python -m pytest -q"
    if tests:
        return "python -m unittest " + " ".join(t[:-3].replace("/", ".") for t in tests)
    return "python -m unittest discover"


def _test_count(output: str) -> int | None:
    """
    How many tests a runner executed, from its output: a number (0 means none ran) or None when
    the runner's output is not recognized (unknown is treated as "ran", never as "none").
    """
    m = re.search(r"^Ran (\d+) tests? in", output, re.M)  # unittest
    if m:
        return int(m.group(1))
    if re.search(r"no tests ran|collected 0 items|no tests collected|no tests found|running 0 tests|"
                 r"\[no test files\]|^Tests:\s+0 total|# tests 0\b", output, re.I | re.M):
        return 0
    counts = re.findall(r"\b(\d+) (?:passed|failed|errors?)\b", output)  # pytest summary line
    if counts:
        return sum(int(c) for c in counts)
    m = re.search(r"^Tests:\s+.*?(\d+) total", output, re.M)  # jest / vitest
    if m:
        return int(m.group(1))
    m = re.search(r"# tests (\d+)", output)  # node --test
    if m:
        return int(m.group(1))
    m = re.search(r"test result: \w+\. (\d+) passed", output)  # cargo
    return int(m.group(1)) if m else None


_IMPORT_SMOKE = (
    "import importlib.util, sys\n"
    "spec = importlib.util.spec_from_file_location('novus_import_smoke', sys.argv[1])\n"
    "module = importlib.util.module_from_spec(spec)\n"
    "spec.loader.exec_module(module)\n"
)


def _floor_check(wt: str, rel: str, wt_file: str, original: str, new_code: str, newline: str) -> tuple[bool, str]:
    """
    The minimum verification when a project has no tests: the modernized Python file must compile
    and import in the sandbox. A failing import only counts against the change if the original
    file imports fine (a module that needs a missing dependency or a live service fails either
    way, which says nothing about this change). Returns (passed, one-line summary + details).
    """
    if not rel.endswith(".py"):
        return False, "the syntax/import floor only covers Python files"
    python = _python_interpreter()

    def run(args: list[str]) -> tuple[bool, str]:
        try:
            res = sandbox.run(args, wt, app.TEST_TIMEOUT_SECONDS, copy=False)
        except OSError as e:
            return False, str(e)
        return res.exit_code == 0 and not res.timed_out, "timed out" if res.timed_out else _truncate(res.output, 1500)

    ok, out = run([python, "-m", "py_compile", rel])
    if not ok:
        return False, f"compile check failed:\n{out}"
    ok, out = run([python, "-c", _IMPORT_SMOKE, rel])
    if ok:
        return True, "compiles and imports cleanly"
    _write_source(wt_file, original, newline)  # does the original import?
    try:
        original_ok, _ = run([python, "-c", _IMPORT_SMOKE, rel])
    finally:
        _write_source(wt_file, new_code, newline)
    if original_ok:
        return False, f"import check failed after the change (it imported before):\n{out}"
    return True, "compiles; import check inconclusive (the original file fails to import too, e.g. missing dependency)"


@_tool("write", timeout=3600)
def run_autonomous_modernization_pipeline(
    file_path: str,
    test_command: str = "",
    branch_name: str = "auto-modernization-branch",
    use_llm: bool = False,
    allow_untested: bool = False,
) -> str:
    """
    Codebase-aware, sandboxed modernization of one file. Everything happens in a disposable
    git worktree, so your working copy and current branch are never modified; the only
    lasting effect of a successful run is a commit on `branch_name`.
      1. Audits the file (your standards + rules + Ruff + GNN) and loads its codebase context.
      2. Rewrites it (rule engine, learned and standard fixes, or a validated LLM proposal
         with `use_llm`, which is given your standards and may not add violations).
      3. Rejects the change if it removes symbols other modules import, or if the file
         still violates a standard with `enforce = "block"`.
      4. Runs verification tests in the sandbox: `test_command`, or by default the tests
         that import this file (falling back to the whole suite).
      5. Exit code 0 AND at least one test executed -> commits only this file on `branch_name`
         (created at HEAD, or extended if it exists) and drafts a PR with blast radius and
         follow-up files. A run where zero tests executed is NOT verification: nothing is
         committed unless `allow_untested=true`, and then only if the file also compiles and
         imports in the sandbox. The result starts with a `Verification:` line that says which.

    Args:
        file_path:    Target legacy file to modernize (must have no uncommitted changes).
        test_command: Optional test command; empty selects related tests automatically.
        branch_name:  Branch that receives the commit (default 'auto-modernization-branch').
        use_llm:      Try the local LLM first; its proposal is used only if it passes
                      validation (parses, no new smells, imported symbols kept). Tests gate both.
        allow_untested: Commit even when the project has no tests (zero tests executed), after the
                      syntax/import floor check passes. Off by default: review the diff yourself.
    """
    import tempfile

    import git

    active = policy.current()
    if allow_untested and not active.allow_untested:
        return "Error: organization policy does not allow committing untested files (`allow_untested`)."
    if use_llm and not active.allow_llm:
        return "Error: organization policy does not allow LLM proposals (`use_llm`)."
    full_path = _resolve_workspace_path(file_path)
    if not is_path_in_workspace(full_path):
        return f"Error: Path '{file_path}' is outside authorized project workspace."
    if _is_git_metadata(full_path):
        return f"Error: '{file_path}' is git metadata, which this server does not read or modify."
    try:
        repo = git.Repo(app.WORKSPACE_ROOT)
    except (git.InvalidGitRepositoryError, git.NoSuchPathError):
        return "Error: the pipeline needs a git repository (it commits the result on a branch)."
    try:
        repo.git.check_ref_format("--branch", branch_name)
    except git.GitCommandError:
        return f"Error: '{branch_name}' is not a valid git branch name."
    denied = active.branch_denial(branch_name)
    if denied:
        return f"Error: '{branch_name}': {denied}"
    if not repo.head.is_detached and repo.active_branch.name == branch_name:
        return f"Error: '{branch_name}' is your checked-out branch; choose a separate branch for the pipeline."
    rel = os.path.relpath(full_path, repo.working_tree_dir).replace(os.sep, "/")
    if repo.git.status("--porcelain", "--", rel).strip():
        return (f"Error: '{file_path}' has uncommitted changes. Commit or stash them first: the pipeline works "
                "from committed code in a separate worktree so it never touches your working copy.")

    ctx, _ = _codebase_context(file_path)
    audit_res = analyze_legacy_codebase(file_path)
    start_point = branch_name if branch_name in [b.name for b in repo.branches] else "HEAD"
    wt_root = tempfile.mkdtemp(prefix="novus-worktree-")
    sandbox.allow_sandbox_writes(wt_root)  # before the checkout exists, so every file in it inherits the label
    wt = os.path.join(wt_root, "wt")
    try:
        repo.git.worktree("add", "--detach", wt, start_point)
        wt_file = os.path.join(wt, rel)
        if not os.path.isfile(wt_file):
            return f"Error: '{rel}' does not exist at {start_point}."
        original, newline = _read_source(wt_file)

        engine_note = "Engine: rule-based modernizer."
        llm_code = ""
        if use_llm and rel.endswith(".py"):
            smells = sorted({x["smell_id"] for x in LegacySmellDetector.scan_code(original, rel)})
            org_standards = _standards()
            rag = "\n\n".join(filter(None, [
                org_standards.prompt_block(org_standards.scan(original, rel)),
                query_rag_guidelines(" ".join(LegacySmellDetector._BY_ID[s]["rag_query"] for s in smells[:3])
                                     or "modernize legacy python", n_results=2)]))
            p = local_llm.propose_modernization(original, rag,
                                                codebase_context.format_file_context(ctx) if ctx else "",
                                                required_names=ctx["api_surface"] if ctx else [],
                                                standards_scan=lambda c: org_standards.scan(c, rel))
            if p["engine"] != "rule-based" and p["validation"]["valid"] and p["code"] and p["code"] != original:
                llm_code, std_notes = org_standards.apply_fixes(p["code"], rel)
                engine_note = (f"Engine: `{p['engine']}` (validated; resolved "
                               f"{', '.join(p['validation']['resolved']) or 'no rule-engine smells'}).")
            else:
                reason = p["error"] or "; ".join(p["validation"]["issues"]) or "no change proposed"
                engine_note = f"Engine: rule-based modernizer (LLM proposal not used: {reason})."

        new_code, notes, error = _modernized_source(rel, original, llm_code)
        if error or new_code is None:
            return f"Pipeline Aborted during modernization phase:\n{error} ('{file_path}')"
        if llm_code:
            notes += std_notes
        changes = "\n".join(f"  - {c}" for c in notes)
        blocking = _standards().blocking(new_code, rel)
        if blocking:
            listed = "\n".join(f"  - L{f['line_number']} `{f['smell_id']}` {f['name']}: "
                               f"{f['line_content']}" for f in blocking[:20])
            return (f"❌ Pipeline stopped: after modernization `{file_path}` still violates blocking standards, so "
                    f"nothing was committed. These need a manual change (or `use_llm=true`):\n{listed}\n\n"
                    f"Automated changes that were prepared:\n{changes or '  - none'}")
        if new_code == original:
            return f"Pipeline finished: nothing to modernize automatically in '{file_path}'.\n{changes}"
        broken = _broken_api(new_code, ctx["api_surface"]) if ctx and rel.endswith(".py") else []
        if broken:
            return (f"❌ Pipeline stopped: the modernized file would no longer provide "
                    f"{', '.join(f'`{n}`' for n in broken)}, which other modules import. Nothing was changed.")
        command = test_command.strip() or _default_test_command(ctx, rel)
        if not command:
            return (f"❌ Pipeline stopped: no tests to verify `{file_path}` with. The project's `package.json` has no "
                    "`test` script; pass `test_command` (for example `npx jest`). Nothing was changed.")
        _write_source(wt_file, new_code, newline)

        sandbox.link_dependency_dirs(app.WORKSPACE_ROOT, wt)
        exit_code, test_res = testing._execute_test_command(command, workspace=wt, disposable=True)
        if exit_code != 0:
            reason = "could not be run" if exit_code is None else f"failed (exit code {exit_code})"
            return (f"❌ Autonomous Modernization Pipeline: verification `{command}` {reason}. "
                    f"The change was discarded; your working copy was never modified.\n\nTest Output:\n{test_res}")

        count = _test_count(test_res)
        if count == 0:  # exit 0 with nothing executed proves nothing
            floor_ok, floor_note = _floor_check(wt, rel, wt_file, original, new_code, newline)
            floor = f"syntax/import floor: {'passed' if floor_ok else 'FAILED'}: {floor_note}"
            if not allow_untested or not floor_ok:
                why = ("The change was not committed because the floor check failed."
                       if allow_untested else
                       "Nothing was committed. Add tests (a pipeline run is only as trustworthy as the tests behind it), "
                       "or re-run with `allow_untested=true` to commit after the floor check and review the diff yourself.")
                return (f"❌ Verification: NONE. `{command}` executed 0 tests, so a passing exit code means nothing "
                        f"for `{file_path}`.\n{floor}\n{why}\n\nTest Output:\n{test_res}")
            verification = (f"⚠️ Verification: NONE (0 tests executed; `allow_untested=true`). Only the {floor}. "
                            "Review the diff before merging.")
        elif count is None:
            verification = f"Verification: `{command}` exited 0 (test count not reported by this runner)."
        else:
            verification = f"Verification: ✅ {count} test(s) executed and passed (`{command}`)."

        wt_repo = git.Repo(wt)
        wt_repo.git.add("--", rel)
        wt_repo.git.commit("-m", f"refactor: autonomous modernization of {os.path.basename(rel)}", "--", rel)
        sha = wt_repo.head.commit.hexsha
        wt_repo.git.branch("-f", branch_name, sha)

        impact = codebase_context.format_file_context(ctx) if ctx else "_Codebase context unavailable._"
        follow_ups = (ctx or {}).get("same_smell_elsewhere", [])
        pr_path = _write_pr_draft(
            branch_name, f"Autonomous Modernization: {os.path.basename(rel)}",
            f"### Modernization Audit\n{audit_res}\n\n### Applied Changes\n{engine_note}\n{changes}\n\n"
            f"### Test Verification\n{verification}\n\n### Impact\n{impact}")
        follow_up_md = ("\n\n5. Follow-up candidates (same smells elsewhere):\n"
                        + "\n".join(f"   - `{p}`" for p in follow_ups[:10])) if follow_ups else ""
        return (
            f"🎉 Autonomous Modernization Pipeline Completed Successfully!\n{verification}\n\n"
            f"1. Audit Findings & RAG Match:\n{audit_res[:300]}...\n\n"
            f"2. Transformations Applied ({engine_note}):\n{changes}\n\n"
            f"3. Verification (`{command}`):\n{test_res}\n\n"
            f"4. Git: committed `{sha[:8]}` on `{branch_name}` (from {start_point}) in an isolated worktree; "
            f"your working copy and current branch are unchanged. Draft PR: '{pr_path}'.{follow_up_md}"
        )
    except Exception as e:
        return f"Error executing autonomous modernization pipeline for '{file_path}': {type(e).__name__}: {e}"
    finally:
        sandbox.unlink_dependency_dirs(wt)  # before removal: never delete through the node_modules link
        with contextlib.suppress(git.GitCommandError):
            repo.git.worktree("remove", "--force", wt)
        shutil.rmtree(wt_root, ignore_errors=True)
        with contextlib.suppress(git.GitCommandError):
            repo.git.worktree("prune")
