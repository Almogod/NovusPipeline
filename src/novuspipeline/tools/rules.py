"""MCP tools: modernization standards (rule packs) and rules learned from git history."""

import os

from .. import app, codebase_context, history_learner, standards
from ..app import _format_standard, _standards, _tool

# ---------------------------------------------------------------------------
# Modernization standards (rule packs)
# ---------------------------------------------------------------------------

@_tool("read")
def list_modernization_standards() -> str:
    """
    Lists the modernization standards that apply to this workspace: rule packs from your user
    data directory (personal) and from `.novus/standards/` (project, shared by the team), every
    rule with its detection, automatic fix and enforcement, problems in pack files, and the
    built-in example packs you can install with `install_standard_pack`.
    """
    try:
        active = _standards()
        lines = [f"## Modernization Standards: {len(active.rules)} rule(s) from {len(active.packs)} pack(s)\n"]
        for pack in active.packs:
            lines.append(f"- **{pack['name']}** ({pack['scope']}, `{pack['path']}`): {pack['rules']} rule(s)"
                         + (f" - {pack['description']}" if pack["description"] else ""))
        if active.rules:
            lines.append("\n### Rules")
        for r in sorted(active.rules, key=lambda r: (codebase_context.SEVERITY_ORDER[r["severity"]], r["id"])):
            detect = "; ".join(filter(None, [
                f"calls {', '.join(r['calls'])}" + (f" without `{r['require_keyword']}=`" if r["require_keyword"] else "")
                if r["calls"] else "",
                f"imports {', '.join(r['imports'])}" if r["imports"] else "",
                f"pattern `{r['pattern']}`" if r["pattern"] else ""]))
            fix = ("replace call with `" + r["replace_call"] + "`" if r["replace_call"] else
                   "replace import with `" + r["replace_import"] + "`" if r["replace_import"] else
                   "add `" + r["add_keyword"] + "`" if r["add_keyword"] else
                   "regex replacement" if r["replacement"] else "none (manual or LLM)")
            scope = (f"; only {', '.join(r['paths'])}" if r["paths"] else "") + \
                (f"; except {', '.join(r['exclude'])}" if r["exclude"] else "")
            lines.append(f"- [{r['severity']}] `{r['id']}` {r['title']} ({r['enforce']}, pack {r['pack']}): "
                         f"detects {detect}; auto-fix: {fix}{scope}")
        if active.ruff_select or active.ruff_ignore:
            lines.append(f"\n**Ruff tuning**: select {active.ruff_select or '-'}, ignore {active.ruff_ignore or '-'}")
        if active.errors:
            lines.append("\n### ⚠️ Problems (these rules are not active)")
            lines += [f"- {e}" for e in active.errors]
        installed = {p["name"] for p in active.packs}
        available = [n for n in standards.builtin_packs() if n not in installed]
        if available:
            lines.append(f"\n**Built-in example packs** (install with `install_standard_pack`): "
                         f"{', '.join(f'`{n}`' for n in available)}")
        if not active.rules:
            lines.append("\nNo standards yet: add rules with `add_modernization_rule`, write a pack in "
                         "`.novus/standards/*.toml`, or install a built-in pack.")
        return "\n".join(lines)
    except Exception as e:
        return f"Error listing modernization standards: {type(e).__name__}: {e}"


@_tool("write")
def add_modernization_rule(
    rule_id: str,
    title: str,
    guideline: str,
    severity: str = "MEDIUM",
    calls: list[str] | None = None,
    imports: list[str] | None = None,
    pattern: str = "",
    require_keyword: str = "",
    replace_call: str = "",
    replace_import: str = "",
    add_keyword: str = "",
    replacement: str = "",
    paths: list[str] | None = None,
    exclude: list[str] | None = None,
    enforce: str = "warn",
    category: str = "python",
    scope: str = "project",
) -> str:
    """
    Adds (or replaces) a modernization rule, so audits, the LLM and the pipeline hold code to
    your industry's or organization's standard. Stored in `.novus/standards/custom.toml`
    (scope 'project', shared via git) or in your user data directory (scope 'user', applies to
    all your projects). Takes effect immediately.

    Detection needs at least one of `calls`, `imports`, `pattern`. Examples:
      - every HTTP call has a timeout: calls=["requests.get", "requests.post"],
        require_keyword="timeout", add_keyword="timeout=30"
      - no pickle in the payments service: imports=["pickle"], paths=["src/payments/**"],
        enforce="block"
      - internal API migration: calls=["legacy_db.query"], replace_call="db.query"

    Args:
        rule_id:         Unique id, e.g. 'ACME-001' (letters, digits, '-', '_', '.').
        title:           One-line name of the standard.
        guideline:       Markdown explaining the standard and the preferred alternative; shown in
                         audits, returned by query_rag_guidelines, and given to the LLM.
        severity:        CRITICAL, HIGH, MEDIUM or LOW.
        calls:           Dotted call targets as imported, e.g. ["yaml.load"]; aliases are resolved.
        imports:         Modules that must not be imported (submodules included).
        pattern:         Regex matched per line, with strings and comments blanked out.
        require_keyword: With `calls`: only flag calls missing this keyword argument.
        replace_call:    Auto-fix: new dotted call target (an import is added if needed).
        replace_import:  Auto-fix: module that replaces the banned import.
        add_keyword:     Auto-fix for `require_keyword`, e.g. "timeout=30".
        replacement:     Auto-fix: regex replacement for `pattern` (lines with strings/comments are skipped).
        paths:           Only apply to files matching these globs (e.g. ["src/payments/**"]).
        exclude:         Skip files matching these globs (e.g. ["tests/**"]).
        enforce:         'warn' (report; LLM proposals may not add violations) or 'block' (the
                         pipeline will not commit a file that still violates the rule).
        category:        Guideline category for query_rag_guidelines filters (default 'python';
                         'typescript'/'javascript' makes `pattern` rules apply to TS/JS files).
        scope:           'project' (default) or 'user'.
    """
    try:
        if scope not in ("project", "user"):
            return "Error: scope must be 'project' or 'user'."
        raw = {"id": rule_id, "title": title, "guideline": guideline, "severity": severity, "calls": calls or [],
               "imports": imports or [], "pattern": pattern, "require_keyword": require_keyword,
               "replace_call": replace_call, "replace_import": replace_import, "add_keyword": add_keyword,
               "replacement": replacement, "paths": paths or [], "exclude": exclude or [], "enforce": enforce,
               "category": category}
        path, problems = standards.upsert_rule(app.WORKSPACE_ROOT, raw, scope)
        if problems:
            return "Error: rule not saved: " + "; ".join(problems)
        try:
            index = codebase_context.get_index(app.WORKSPACE_ROOT, refresh=False)
            index.refresh()  # the standards signature changed: findings are recomputed
            hits = sum(1 for rec in index.files.values()
                       if any(f["smell_id"] == rule_id.strip() for f in rec["rule_findings"]))
            usage = f"\nCurrently violated in {hits} indexed file(s)."
        except Exception:
            usage = ""
        saved = f"Saved rule `{rule_id.strip()}` to `{path}` ({scope} standards).{usage}"
        loaded = _standards().get(rule_id.strip())
        if loaded is None:  # e.g. a rule pack the organization policy requires defines the same id
            return saved + "\n\nNote: the rule is saved but not active; another active rule pack defines this id."
        return saved + "\n\n" + _format_standard(loaded)
    except Exception as e:
        return f"Error adding modernization rule: {type(e).__name__}: {e}"


@_tool("destructive")
def remove_modernization_rule(rule_id: str, scope: str = "project") -> str:
    """
    Removes a rule added with `add_modernization_rule` (from the scope's `custom.toml`). Rules
    in other pack files are edited in those files.

    Args:
        rule_id: Id of the rule to remove.
        scope:   'project' (default) or 'user'.
    """
    try:
        if scope not in ("project", "user"):
            return "Error: scope must be 'project' or 'user'."
        ok, detail = standards.remove_rule(app.WORKSPACE_ROOT, rule_id.strip(), scope)
        return f"Removed rule `{rule_id}` from `{detail}`." if ok else f"Error: {detail}"
    except Exception as e:
        return f"Error removing modernization rule: {type(e).__name__}: {e}"


@_tool("write")
def install_standard_pack(name: str, scope: str = "project") -> str:
    """
    Installs a built-in example rule pack (see `list_modernization_standards`) by copying it to
    `.novus/standards/<name>.toml` (or the user standards directory), where it can be edited.

    Args:
        name:  Built-in pack name, e.g. 'secure-defaults' or 'python-312-ready'.
        scope: 'project' (default) or 'user'.
    """
    try:
        if scope not in ("project", "user"):
            return "Error: scope must be 'project' or 'user'."
        target, error = standards.install_pack(app.WORKSPACE_ROOT, name.strip(), scope)
        if error or target is None:
            return f"Error: {error}"
        active = _standards()
        count = sum(1 for r in active.rules if os.path.abspath(r["file"]) == os.path.abspath(target))
        return f"Installed `{name}` ({count} rules) at `{target}`. Edit that file to adapt it to your standards."
    except Exception as e:
        return f"Error installing standard pack: {type(e).__name__}: {e}"


@_tool("write", timeout=3600)
def learn_from_history(max_commits: int = 2000, min_support: int = history_learner.DEFAULT_MIN_SUPPORT) -> str:
    """
    Mines this repository's git history for smells the team has already been fixing:
    calls and imports that were repeatedly replaced the same way across separate commits
    (e.g. `self.assertEquals` -> `self.assertEqual` in 7 commits). Each learned rule comes
    with its evidence (support, consistency, example commits). Remaining uses then show up
    in audits, file context and the overview; pure renames with near-unanimous history are
    applied by the modernization pipeline, which still runs the tests in the sandbox.
    Mining is incremental and also runs in the background after each index refresh; call
    this to mine now. Only writes `.novus_index/learned.json`.

    Args:
        max_commits: Maximum number of not-yet-mined commits to analyze (newest first).
        min_support: Minimum number of distinct commits that must show a replacement (at least 2).
    """
    try:
        learner = history_learner.get_learner(app.WORKSPACE_ROOT)
        stats = learner.refresh(max_new_commits=max(1, min(max_commits, 20000)))
        if stats.get("error"):
            return f"Error: cannot learn from history: {stats['error']}"
        rules = learner.rules(min_support=max(2, min_support))
        lines = [f"## Learned From History: {stats['total_commits']} commit(s) mined "
                 f"({stats['mined']} new, {stats['seconds']}s), {len(rules)} rule(s)\n"]
        if not rules:
            lines.append("No replacement was made consistently in enough separate commits yet.")
        for rule in rules[:50]:
            fix = "auto-fixable (pure rename)" if learner.auto_fixable(rule) else "suggestion only"
            lines.append(f"- `{rule['id']}` [{rule['kind']}] `{rule['old']}` -> `{rule['new']}`: "
                         f"{rule['support']} commits, consistency {rule['consistency']:.0%}, {fix}")
            for e in rule["examples"][:2]:
                lines.append(f"  - {e['commit'][:7]} \"{e['message']}\" (`{e['file']}`, {e['qualname']})")
        return "\n".join(lines)
    except Exception as e:
        return f"Error learning from history: {type(e).__name__}: {e}"
