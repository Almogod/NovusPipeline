"""MCP tools: modernization reports."""

import os

from .. import app
from ..app import _tool
from ..reporter import ModernizationReporter
from . import testing
from .analysis import _codebase_context, analyze_legacy_codebase
from .git_pr import _pr_metadata_path
from .modernize import _default_test_command, _test_count

# ---------------------------------------------------------------------------
# Phase 4: Git PR & Modernization Reporting Tools
# ---------------------------------------------------------------------------

@_tool("write", timeout=1800)
def format_modernization_report(
    file_path: str,
    branch_name: str = "auto-modernization-branch",
    test_command: str = ""
) -> str:
    """
    Phase 4 Tool: Compiles audit findings, codebase impact, test logs, and Git PR
    metadata into a Markdown report saved under 'reports/'.

    Args:
        file_path:    Target modernized source file path.
        branch_name:  Git branch associated with this migration.
        test_command: Test command to verify the build; empty selects the tests that import the file.
    """
    try:
        audit_res = analyze_legacy_codebase(file_path)
        ctx, _reason = _codebase_context(file_path)
        command = test_command.strip() or _default_test_command(ctx, file_path)
        exit_code, test_res = testing._execute_test_command(command)
        count = _test_count(test_res)
        if exit_code != 0:
            verification = f"Verification: FAILED (`{command}` exit code {exit_code})"
        elif count == 0:
            verification = f"Verification: NONE (`{command}` executed 0 tests)"
        elif count is None:
            verification = f"Verification: `{command}` exited 0 (test count not reported)"
        else:
            verification = f"Verification: {count} test(s) executed and passed (`{command}`)"
        mod_details = (f"Rule-engine / LLM modernization of `{file_path}`. "
                       f"Verification `{command}` exit code: {exit_code}.")

        report_md = ModernizationReporter.generate_report(
            verification=verification,
            file_path=file_path,
            audit_summary=audit_res,
            modernization_details=mod_details,
            test_output=test_res,
            branch_name=branch_name,
            pr_draft_file=os.path.basename(_pr_metadata_path(branch_name)),
        )

        saved_file = ModernizationReporter.save_report_artifact(app.WORKSPACE_ROOT, branch_name, report_md)

        return (
            f"Successfully generated and saved Modernization Report artifact.\n"
            f"Report Path: `{saved_file}`\n\n"
            f"Report Summary Preview:\n{report_md[:400]}..."
        )
    except Exception as e:
        return f"Error formatting modernization report for '{file_path}': {e!s}"
