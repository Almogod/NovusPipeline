"""MCP tools: reading workspace files."""

import os

from ..app import MAX_READ_FILE_SIZE_BYTES, _is_git_metadata, _resolve_workspace_path, _tool, is_path_in_workspace

# ---------------------------------------------------------------------------
# Core Tools (Phase 1 & Phase 2+)
# ---------------------------------------------------------------------------

@_tool("read")
def read_legacy_file(file_path: str) -> str:
    """
    Accepts a file path string; returns raw legacy code string.
    Enforces security path traversal protection and max file size limits.
    """
    try:
        full_path = _resolve_workspace_path(file_path)

        if not is_path_in_workspace(full_path):
            return f"Error: Path '{file_path}' is outside authorized project workspace."
        if _is_git_metadata(full_path):
            return f"Error: '{file_path}' is git metadata, which this server does not read or modify."

        if not os.path.isfile(full_path):
            return f"Error: File '{file_path}' does not exist."

        file_size = os.path.getsize(full_path)
        if file_size > MAX_READ_FILE_SIZE_BYTES:
            return (
                f"Error: File '{file_path}' is {file_size / (1024*1024):.2f}MB, "
                f"exceeding maximum allowed size limit of {MAX_READ_FILE_SIZE_BYTES / (1024*1024):.0f}MB."
            )

        with open(full_path, encoding="utf-8", errors="replace") as f:
            content = f.read()
        return content
    except Exception as e:
        return f"Error reading file '{file_path}': {e!s}"
