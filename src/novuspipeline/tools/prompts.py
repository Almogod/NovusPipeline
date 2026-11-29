"""MCP prompts."""



from ..app import mcp


@mcp.prompt()
def modernization_workflow(file_path: str = "") -> str:
    """Step-by-step, codebase-aware modernization workflow for an agent using these tools."""
    target = f"`{file_path}`" if file_path else "the highest-risk file"
    return (
        f"Modernize {target} in this codebase safely:\n"
        "0. Call `list_modernization_standards`. If the user has industry or organization standards that "
        "are not there yet, add them first with `add_modernization_rule` (or `install_standard_pack`), so "
        "every later step holds the code to them.\n"
        "1. If no file is given, call `get_codebase_overview` and pick the top hotspot that is not a test.\n"
        "2. Call `get_file_context` to see its dependents, the public API they use (must not change), "
        "related tests, and which functions hold the smells.\n"
        "3. Call `analyze_legacy_codebase` for the findings (standards, rules, Ruff, learned) and guidelines.\n"
        "4. Optionally call `generate_llm_modernization_proposal`; only proposals marked "
        "'Passes validation' are safe to apply.\n"
        "5. Call `run_autonomous_modernization_pipeline` (set `use_llm` to try the LLM first). It runs the "
        "related tests, rolls back on failure, API breakage or remaining blocking-standard violations, and "
        "commits only that file.\n"
        "6. Review the follow-up candidates it lists and repeat for them; use `find_similar_code` to find "
        "other copies of the same pattern."
    )
