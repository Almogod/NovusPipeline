"""MCP tools: committing migrations to branches and drafting pull requests."""

import os
import re
import shlex

from .. import app, codebase_context, policy
from ..app import _resolve_workspace_path, _tool, is_path_in_workspace
from ..reporter import ModernizationReporter


def _pr_metadata_path(branch_name: str) -> str:
    # Inside the tool-owned index dir (never staged), so runs leave no stray files in the project.
    # Branch names may contain "/" (feature/x); keep the draft file a flat name.
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", branch_name)
    return os.path.join(app.WORKSPACE_ROOT, codebase_context.INDEX_DIRNAME, "prs", f"{safe}.md")


@_tool("destructive")
def create_git_migration_pr(branch_name: str, commit_message: str, pr_title: str, pr_description: str,
                            files: list[str] | None = None) -> str:
    """
    Creates/checks out `branch_name`, stages changes, commits, and writes draft PR metadata.

    Args:
        branch_name:    Branch to create or check out (validated with `git check-ref-format`).
        commit_message: Commit message.
        pr_title:       Draft PR title.
        pr_description: Draft PR body (Markdown).
        files:          Workspace paths to stage. If omitted, all changes are staged except
                        `.bak` modernization snapshots.
    """
    try:
        import git
        repo = git.Repo(app.WORKSPACE_ROOT)

        try:
            repo.git.check_ref_format("--branch", branch_name)
        except git.GitCommandError:
            return f"Error: '{branch_name}' is not a valid git branch name."
        denied = policy.current().branch_denial(branch_name)
        if denied:
            return f"Error: '{branch_name}': {denied}"

        to_stage: list[str] = []
        for path in files or []:
            full = _resolve_workspace_path(path)
            if not is_path_in_workspace(full):
                return f"Error: Path '{path}' is outside authorized project workspace."
            to_stage.append(os.path.relpath(full, repo.working_tree_dir))

        current_branch = repo.active_branch.name if not repo.head.is_detached else repo.head.commit.hexsha[:8]

        if branch_name not in [b.name for b in repo.branches]:
            repo.create_head(branch_name).checkout()
            status_msg = f"Created and checked out new branch '{branch_name}' (from '{current_branch}')."
        else:
            repo.branches[branch_name].checkout()
            status_msg = f"Checked out existing branch '{branch_name}'."

        if to_stage:
            repo.git.add("--", *to_stage)
        else:
            # Never commit this tool's own artifacts into the user's project.
            repo.git.add("-A", "--", ".", ":(exclude)*.bak", ":(exclude).novus_pr_*.md",
                         f":(exclude){codebase_context.INDEX_DIRNAME}")

        staged = repo.git.diff("--cached", "--name-only", "--", *to_stage) if to_stage \
            else repo.git.diff("--cached", "--name-only")
        if staged.strip():
            # Commit through the git CLI so the repository's hooks and signing config apply.
            # With explicit files, `-- <paths>` keeps any unrelated pre-staged changes out of the commit.
            repo.git.commit("-m", commit_message, *(["--", *to_stage] if to_stage else []))
            commit_info = f"Committed staged changes: {repo.head.commit.hexsha[:8]}"
        else:
            commit_info = "No staged changes to commit."

        pr_file_path = _write_pr_draft(branch_name, pr_title, pr_description)
        return f"{status_msg}\n{commit_info}\nDraft PR metadata written to '{pr_file_path}'."
    except Exception as e:
        return f"Error performing Git modernization operations: {e!s}"


def _write_pr_draft(branch_name: str, pr_title: str, pr_description: str) -> str:
    path = _pr_metadata_path(branch_name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"# Draft PR: {pr_title}\n\n## Target Branch\n`{branch_name}`\n\n## Description\n{pr_description}\n\n"
                "---\n*Generated automatically by NovusPipeline Git Modernization Tool*\n")
    return path


@_tool("destructive")
def finalize_git_migration_pr(
    branch_name: str = "auto-modernization-branch",
    base_branch: str = "main",
    pr_title: str = "Refactor: Enterprise Codebase Modernization",
    pr_description: str = "Automated modernization pipeline run complete."
) -> str:
    """
    Phase 4 Tool: Finalizes Git PR metadata, verifies staged repository state,
    creates draft PR markdown files, and formats full Pull Request workflow instructions.

    Args:
        branch_name:    Target feature/migration branch name.
        base_branch:    Target base branch to merge into (default 'main').
        pr_title:       Custom PR title.
        pr_description: Custom PR summary description.
    """
    try:
        git_res = create_git_migration_pr(
            branch_name=branch_name,
            commit_message=f"refactor: finalize enterprise modernization on {branch_name}",
            pr_title=pr_title,
            pr_description=pr_description
        )
        if git_res.startswith("Error"):
            return git_res

        pr_file_path = _pr_metadata_path(branch_name)
        report_file = ModernizationReporter.report_path(app.WORKSPACE_ROOT, branch_name)

        return (
            f"## 🏁 NovusPipeline Git PR Finalization\n\n"
            f"{git_res}\n\n"
            f"### PR Artifact Checklist\n"
            f"- **Base Branch**: `{base_branch}`\n"
            f"- **Target Branch**: `{branch_name}`\n"
            f"- **PR Summary Metadata**: `{pr_file_path}`\n"
            f"- **Full Modernization Report**: `{report_file}`\n\n"
            f"### GitHub / GitLab Command\n"
            f"```shell\n"
            f"git push origin {shlex.quote(branch_name)}\n"
            f"gh pr create --title {shlex.quote(pr_title)} --body-file {shlex.quote(pr_file_path)} "
            f"--base {shlex.quote(base_branch)}\n"
            f"```"
        )
    except Exception as e:
        return f"Error finalizing Git migration PR for branch '{branch_name}': {e!s}"
