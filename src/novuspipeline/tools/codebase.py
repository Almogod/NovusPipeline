"""MCP tools: the codebase index, overview, file context and similar-code search."""

from collections import Counter

from .. import app, codebase_context, history_learner, ruff_backend
from ..app import _resolve_workspace_path, _tool, is_path_in_workspace
from .analysis import _codebase_context

# ---------------------------------------------------------------------------
# Phase 6: Codebase Context (GNN + import graph)
# ---------------------------------------------------------------------------

@_tool("write")
def index_codebase(force_rebuild: bool = False) -> str:
    """
    Builds or incrementally refreshes the codebase context index: every Python file's
    import graph, rule-engine findings, and per-function GNN smell predictions and
    structural embeddings. Other tools refresh it automatically; call this to force a
    full rebuild (e.g. after retraining the GNN) or to see indexing stats.

    Args:
        force_rebuild: Re-analyze every file instead of only new/changed ones.
    """
    try:
        index = codebase_context.get_index(app.WORKSPACE_ROOT, refresh=False)
        stats = index.refresh(force=force_rebuild)
        gnn = "enabled" if stats["gnn"] else f"unavailable ({index.gnn_error})"
        return (
            f"## Codebase Index for `{app.WORKSPACE_ROOT}`\n\n"
            f"- **Python files**: {stats['files']} ({stats['reanalyzed']} re-analyzed, {stats['removed']} removed)\n"
            f"- **Functions indexed**: {stats['functions']}\n"
            f"- **GNN signals**: {gnn}\n"
            f"- **Time**: {stats['seconds']}s\n"
            f"- **Stored at**: `{index.index_path}`"
        )
    except Exception as e:
        return f"Error indexing codebase: {type(e).__name__}: {e}"


@_tool("read")
def get_codebase_overview(top_n: int = 10) -> str:
    """
    Codebase-wide modernization overview: files ranked by risk (built-in rules + Ruff + GNN +
    codebase-level smells, severity-weighted) with their blast radius, codebase-level smells
    (import cycles, dead code, duplicated logic, untested hotspots, god modules, deprecated
    APIs, unresolvable dynamic imports), the most depended-on modules, and the smell
    distribution. Use it to decide what to modernize first.

    Args:
        top_n: Number of hotspot files / hub modules to list (default 10, max 50).
    """
    try:
        top_n = max(1, min(top_n, 50))
        index = codebase_context.get_index(app.WORKSPACE_ROOT)
        files = index.files
        if not files:
            return f"No Python files found under `{app.WORKSPACE_ROOT}`."

        lines = [f"## Codebase Overview: {len(files)} Python files, "
                 f"{sum(len(r['functions']) for r in files.values())} functions\n"]
        if index.gnn_error:
            lines.append(f"_GNN signals unavailable: {index.gnn_error}_")
        ruff_ok, ruff_note = ruff_backend.available()
        if not ruff_ok:
            lines.append(f"_Ruff findings unavailable: {ruff_note}_")

        lines.append("\n### 🔥 Modernization Hotspots (risk = severity-weighted smells; [source] of each signal)")
        for h in index.hotspots(top_n):
            lines.append(f"- `{h['path']}` risk **{h['risk']:.1f}**, imported by {h['dependents']} module(s)"
                         f"{' (test)' if h['is_test'] else ''}: {codebase_context.summarize_smells(h['smells'])}")

        context = index.context_smells()
        by_kind: dict = {}
        for rel, smells in context.items():
            for s in smells:
                by_kind.setdefault(s["smell_id"], []).append((rel, s))
        if by_kind:
            lines.append("\n### 🏗️ Codebase-Level Smells (need the whole codebase to see)")
            for smell_id in codebase_context.CONTEXT_SMELLS:
                items = by_kind.get(smell_id, [])
                if not items:
                    continue
                name, severity = codebase_context.CONTEXT_SMELLS[smell_id]
                lines.append(f"- [{severity}] `{smell_id}` {name}: {len(items)} occurrence(s)")
                for rel, s in items[:3]:
                    lines.append(f"  - `{rel}`{' L' + str(s['line']) if s.get('line') else ''}: {s['detail']}")

        learned = index.learned_smells()
        rules = history_learner.get_learner(app.WORKSPACE_ROOT).rules()
        if rules:
            lines.append("\n### 🎓 Learned From This Repository's History (replacements the team made repeatedly)")
            for rule in rules[:top_n]:
                affected = [rel for rel, smells in learned.items() if any(s["smell_id"] == rule["id"] for s in smells)]
                fix = "auto-fixable" if history_learner.HistoryLearner.auto_fixable(rule) else "suggestion"
                lines.append(f"- `{rule['id']}` `{rule['old']}` -> `{rule['new']}`: {rule['support']} commits, "
                             f"consistency {rule['consistency']:.0%}, {fix}; still used in {len(affected)} file(s)"
                             + (f", e.g. `{affected[0]}`" if affected else ""))

        fan_in: Counter[str] = Counter()
        for rel in files:
            fan_in.update(index.dependencies(rel).keys())
        lines.append("\n### 🕸️ Most Depended-On Modules (changes here have the widest blast radius)")
        for rel, count in fan_in.most_common(top_n):
            lines.append(f"- `{rel}`: imported by {count} module(s)")

        distribution: Counter[str] = Counter()
        names: dict[str, str] = {}
        for rec in files.values():
            distribution.update({f["smell_id"] for f in rec["rule_findings"]})
            names.update({f["smell_id"]: f.get("name", "") for f in rec["rule_findings"]})
        if distribution:
            lines.append("\n### 📊 Files Affected per Finding (built-in rules + Ruff)")
            for smell_id, count in distribution.most_common(top_n * 2):
                lines.append(f"- `{smell_id}` {names[smell_id]}: {count} file(s)")

        broken = [rel for rel, rec in files.items() if rec["parse_error"]]
        if broken:
            lines.append(f"\n### ⚠️ Not valid Python 3 ({len(broken)} file(s), rule engine only)")
            lines.extend(f"- `{rel}`" for rel in broken[:top_n])
        return "\n".join(lines)
    except Exception as e:
        return f"Error building codebase overview: {type(e).__name__}: {e}"


@_tool("read")
def get_file_context(file_path: str) -> str:
    """
    Everything the codebase knows about one Python file: which modules import it and which of
    its symbols they use (keep those stable), related tests, its own dependencies, which
    functions hold smells (GNN per-function + rule engine), and other files with the same smells.

    Args:
        file_path: Workspace-relative or absolute path of a Python file.
    """
    full = _resolve_workspace_path(file_path)
    if not is_path_in_workspace(full):
        return f"Error: Path '{file_path}' is outside authorized project workspace."
    ctx, reason = _codebase_context(file_path)
    if ctx is None:
        return f"Error: No codebase context for '{file_path}': {reason}."
    return codebase_context.format_file_context(ctx, limit=25)


@_tool("read")
def find_similar_code(file_path: str, function_name: str = "", n_results: int = 5) -> str:
    """
    Finds structurally similar code elsewhere in the codebase using GNN graph embeddings:
    functions similar to `function_name` in `file_path` (use `Class.method` for methods), or
    files similar to the whole file if no function is given. Useful to locate other copies of
    a legacy pattern after fixing one, or duplicated logic to consolidate.

    Args:
        file_path:     Workspace-relative or absolute path of a Python file.
        function_name: Optional function/method qualname within the file.
        n_results:     Number of matches (default 5, max 25).
    """
    try:
        full = _resolve_workspace_path(file_path)
        if not is_path_in_workspace(full):
            return f"Error: Path '{file_path}' is outside authorized project workspace."
        index = codebase_context.get_index(app.WORKSPACE_ROOT)
        rel = index.normalize(full)
        if rel is None:
            return f"Error: '{file_path}' is not an indexed Python file."
        if index.gnn_error:
            return f"Error: structural similarity needs the GNN: {index.gnn_error}"
        if function_name and not any(f["qualname"] == function_name for f in index.files[rel]["functions"]):
            available = ", ".join(f["qualname"] for f in index.files[rel]["functions"][:30])
            return f"Error: no function `{function_name}` in `{rel}`. Available: {available}"

        matches = index.similar(rel, function_name, max(1, min(n_results, 25)))
        target = f"`{rel}::{function_name}`" if function_name else f"`{rel}`"
        if not matches:
            return f"No structurally comparable code found for {target}."
        lines = [f"## Code structurally similar to {target}",
                 "_Cosine similarity of mean-centered GNN embeddings; ~1.0 = near-duplicate structure._\n"]
        for m in matches:
            where = f"`{m['path']}::{m['qualname']}` (L{m['lineno']})" if function_name else f"`{m['path']}`"
            shared = f" — shares smells: {', '.join(m['shared_smells'])}" if m.get("shared_smells") else ""
            lines.append(f"- {where}: **{m['similarity']:.3f}**{shared}")
        return "\n".join(lines)
    except Exception as e:
        return f"Error finding similar code: {type(e).__name__}: {e}"
