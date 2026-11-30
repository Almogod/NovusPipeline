"""MCP tools: analysis and local LLM proposals (nothing is written)."""

import os

from .. import app, codebase_context, gnn_model, history_learner, local_llm, policy, python_compat, ruff_backend
from ..app import _rel, _resolve_workspace_path, _ruff_settings, _standards, _tool
from ..modernizer import LegacySmellDetector, missing_names
from .files import read_legacy_file
from .rag import query_rag_guidelines

# ---------------------------------------------------------------------------
# Phase 3 & Local LLM Integration Tools
# ---------------------------------------------------------------------------

@_tool("read", timeout=900)
def get_local_llm_status(probe: bool = False) -> str:
    """
    Status of the fine-tuned local LLM (LoRA adapter on unsloth/Qwen3.5-2B), served by a
    separate worker process. With `probe`, starts the worker and loads the model (can take a
    minute) to report the real device, load time and VRAM use.

    Args:
        probe: Load the model now instead of only reporting configuration.
    """
    try:
        info = local_llm.get_model_info(probe=probe)
        if info["adapter_path"] and not info["adapter_found"]:
            status_str = f"Adapter not found at NOVUS_LLM_PATH ({info['adapter_path']})"
        elif info.get("load_error"):
            status_str = f"Load failed: {info['load_error']}"
        elif probe:
            status_str = "Loaded and ready"
        elif info["worker_python"] is None:
            status_str = ('No LLM runtime (pip install "novuspipeline[llm]" or set NOVUS_LLM_PYTHON); '
                          "rule-based fallback in use")
        else:
            status_str = "Configured (loads on first use; call with probe=true to verify)"
        adapter = (f"`{info['adapter_path']}`" + (f" (LoRA r={info.get('lora_rank')}, alpha={info.get('lora_alpha')})"
                                                  if info.get("lora_rank") else "")
                   if info["adapter_path"] else "none (base model only)")
        lines = [
            "## Integrated Local LLM Status\n",
            f"- **Model**: `{info['model_name']}`",
            f"- **Base Model**: `{info['base_model']}`",
            f"- **Adapter**: {adapter}",
            f"- **Worker Interpreter**: `{info['worker_python']}` (log: `{info['worker_log']}`)",
            f"- **Status**: {status_str}",
        ]
        worker = info.get("worker") or {}
        if worker.get("loaded"):
            lines.append(f"- **Runtime**: `{worker.get('model_class')}` on {worker.get('device')} "
                         f"({worker.get('gpu', 'CPU')}), loaded in {worker.get('load_seconds')}s, "
                         f"{worker.get('vram_allocated_gb', 0)} GB VRAM")
        return "\n".join(lines)
    except Exception as e:
        return f"Error getting local LLM status: {e!s}"


def _codebase_context(file_path: str) -> tuple[dict | None, str]:
    """(file context from the codebase index, or None with a reason). Never raises."""
    try:
        index = codebase_context.get_index(app.WORKSPACE_ROOT)
        rel = index.normalize(_resolve_workspace_path(file_path))
        if rel is None:
            return None, "not an indexed Python file in this workspace"
        return index.file_context(rel), ""
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"


def _broken_api(new_code: str, api_surface: list[str]) -> list[str]:
    """Symbols other modules import from this file that `new_code` no longer provides."""
    return missing_names(new_code, api_surface)


@_tool("read", timeout=1800)
def generate_llm_modernization_proposal(file_path: str, rag_query: str = "") -> str:
    """
    Generates a modernized code proposal for a legacy file using the integrated fine-tuned
    Unsloth Qwen 3.5 2B local model, conditioned on retrieved RAG guidelines and on codebase
    context (which symbols other modules depend on, where the smells are, related tests).

    Args:
        file_path: Relative or absolute path to legacy source file.
        rag_query: Optional search query to customize RAG guideline retrieval.
    """
    if not policy.current().allow_llm:
        return "Error: organization policy does not allow LLM proposals."
    try:
        code = read_legacy_file(file_path)
        if code.startswith("Error:"):
            return code

        smells = sorted({f["smell_id"] for f in LegacySmellDetector.scan_code(code, file_path)})
        search_term = rag_query.strip() or " ".join(
            [LegacySmellDetector._BY_ID[s]["rag_query"] for s in smells[:3]] or
            [f"Modernize legacy code {os.path.basename(file_path)}"])
        active, rel = _standards(), _rel(file_path)
        std_findings = active.scan(code, rel)
        rag_guidelines = "\n\n".join(filter(None, [active.prompt_block(std_findings),
                                                    query_rag_guidelines(search_term, n_results=2)]))

        ctx, _ = _codebase_context(file_path)
        context_md = codebase_context.format_file_context(ctx) if ctx else ""
        p = local_llm.propose_modernization(code, rag_guidelines, context_md,
                                            required_names=ctx["api_surface"] if ctx else [],
                                            standards_scan=lambda c: active.scan(c, rel))
        v = p["validation"]
        verdict = ("✅ Passes validation (parses, no new smells or standard violations, imported symbols kept)"
                   if v["valid"]
                   else "❌ Rejected: " + "; ".join(v["issues"]))
        details = [f"- **Engine**: `{p['engine']}`" + (f" (fallback reason: {p['error']})" if p["error"] else ""),
                   f"- **Validation**: {verdict}",
                   f"- **Smells resolved**: {', '.join(v.get('resolved', [])) or 'none'}"]
        details += [f"- ⚠️ {w}" for w in v.get("warnings", [])]
        if p["stats"]:
            s = p["stats"]
            details.append(f"- **Generation**: {s.get('new_tokens')} tokens in {s.get('seconds')}s "
                           f"({s.get('tokens_per_second')} tok/s)")

        return (
            f"## LLM Modernization Proposal for `{file_path}`\n"
            f"**Model**: `{local_llm.model_name()}`\n\n"
            f"### Retrieved Guidelines\n{rag_guidelines}\n\n"
            + (f"{context_md}\n\n" if context_md else "")
            + "### Proposal\n" + "\n".join(details) + "\n\n"
            + f"```python\n{p['code'] or ''}```\n\n"
            + (f"### Model Notes\n{p['raw']}" if p["engine"] == "rule-based" else "")
        )
    except Exception as e:
        return f"Error generating LLM modernization proposal for '{file_path}': {e!s}"


@_tool("read")
def analyze_legacy_codebase(file_path: str) -> str:
    """
    Audits a file for legacy code smells, cross-references RAG guidelines, cross-checks
    with the structural GNN, and adds codebase context (who depends on this file, which of
    its symbols they use, related tests, which functions hold the smells, and where else
    in the codebase the same smells occur).

    Args:
        file_path: Target relative or absolute file path to analyze.
    """
    try:
        code = read_legacy_file(file_path)
        if code.startswith("Error:"):
            return code

        findings = LegacySmellDetector.scan_code(code, file_path)
        ruff_findings = ruff_backend.scan_code(code, file_path, *_ruff_settings())
        learned = history_learner.get_learner(app.WORKSPACE_ROOT).scan(code, file_path) if file_path.endswith(".py") else []
        active = _standards()
        standard_findings = active.scan(code, _rel(file_path))
        compat = python_compat.scan(code, file_path)
        report = [f"## Modernization Audit Report for `{file_path}`\n"]

        if findings or ruff_findings or learned or standard_findings or compat:
            guideline_cache: dict = {}

            def guideline(f: dict) -> str:
                key = (f["rag_query"], f["category"])
                if key not in guideline_cache:
                    guideline_cache[key] = query_rag_guidelines(f["rag_query"], category=f["category"], n_results=1)
                return guideline_cache[key]

            by_smell: dict = {}
            by_severity = lambda f: codebase_context.SEVERITY_ORDER[f["severity"]]  # noqa: E731
            for f in sorted(standard_findings, key=by_severity) + sorted(compat, key=by_severity) + findings \
                    + sorted(ruff_findings, key=by_severity) + learned:
                by_smell.setdefault(f["smell_id"], []).append(f)
            safe = sum(1 for f in ruff_findings + learned + standard_findings + compat if f["fix"] == "safe")
            total = len(findings) + len(ruff_findings) + len(learned) + len(standard_findings) + len(compat)
            blocking = sum(1 for f in standard_findings if f["enforce"] == "block")
            report.append(f"Found **{total}** finding(s) of **{len(by_smell)}** kind(s) "
                          f"({len(standard_findings)} from your modernization standards"
                          + (f", {blocking} of them blocking" if blocking else "") + ", "
                          f"{len(compat)} standard-library APIs removed or deprecated in newer Pythons, "
                          f"{len(findings)} built-in legacy rules, {len(ruff_findings)} Ruff, "
                          f"{len(learned)} learned from this repository's history"
                          + (f"; {safe} with a safe auto-fix" if safe else "") + "):\n")
            for smell_id, items in by_smell.items():
                first = items[0]
                fix = {"safe": " — safe auto-fix available", "unsafe": " — fix available, needs review"}.get(
                    first.get("fix") or "", "")
                report.append(f"### [{first['severity']}] `{smell_id}`: {first['name']} ({len(items)}x){fix}")
                shown = items[:10]
                report.append("```code\n" + "\n".join(f"L{f['line_number']}: {f['line_content']}" for f in shown)
                              + ("\n..." if len(items) > len(shown) else "") + "\n```")
                if first.get("url"):
                    report.append(f"Rule docs: {first['url']}")
                if first.get("source") == "standard":  # the organization's own rule is the guideline
                    enforce = ("**blocking**: the pipeline will not commit this file while it remains"
                               if first["enforce"] == "block" else "warning")
                    report.append(f"**Standard** `{first['pack']}` ({enforce}):\n{first['guideline']}\n\n---\n")
                    continue
                if first.get("source") == "compat":  # the Python release notes are the guideline
                    report.append(f"**Python upgrade**: {first['guideline']}\n\n---\n")
                    continue
                if first.get("source") == "learned":  # the team's own commits are the guideline
                    report.append(f"**Evidence from history**: {first['evidence']}\n\n---\n")
                    continue
                report.append(f"**Recommended Guideline**:\n{guideline(first)}\n\n---\n")
        else:
            report.append("✅ No legacy code smells detected by your standards, the built-in rules or Ruff.\n")

        if file_path.endswith(".py"):
            # The GNN is advisory: any failure here must not lose the rule-based audit above.
            try:
                probs = gnn_model.predict_smells(code)
                thresholds = gnn_model.get_thresholds()
                rule_based_ids = {f["smell_id"] for f in findings}
                report.append("### 🧠 Structural GNN Cross-Check")
                report.append(
                    "Graph Neural Network prediction from the AST graph (node types, fields and "
                    "identifiers; strings and comments are not seen), for comparison against the "
                    "rule-based findings above:\n"
                )
                for smell_id, prob in probs.items():
                    predicted = prob > thresholds[smell_id]
                    flag = "⚠️ Likely Present" if predicted else "OK"
                    agreement = "agrees" if predicted == (smell_id in rule_based_ids) else "DISAGREES"
                    report.append(
                        f"- `{smell_id}`: {prob:.3f} (threshold {thresholds[smell_id]:.2f}; "
                        f"{flag}, rule-engine {agreement})"
                    )
            except Exception as e:
                report.append(f"### 🧠 Structural GNN Cross-Check\nUnavailable: {type(e).__name__}: {e}")

            ctx, reason = _codebase_context(file_path)
            report.append("\n" + (codebase_context.format_file_context(ctx) if ctx
                                  else f"### 🧭 Codebase Context\nUnavailable: {reason}"))

        return "\n".join(report)
    except Exception as e:
        return f"Error analyzing legacy codebase for '{file_path}': {e!s}"
