"""MCP tools: the structural GNN."""



from .. import gnn_model
from ..app import _tool
from .files import read_legacy_file

# ---------------------------------------------------------------------------
# Phase 5: GNN Structural Code-Smell Classifier
# ---------------------------------------------------------------------------

@_tool("read")
def get_gnn_model_status() -> str:
    """
    Phase 5 Tool: Returns status/metadata for the trained Graph Neural Network
    structural code-smell classifier (trained via `train_gnn.py`).
    """
    try:
        status = gnn_model.get_gnn_status()
        meta = status.get("metadata", {})
        lines = [
            "## GNN Structural Smell Classifier Status\n",
            f"- **Checkpoint Path**: `{status['checkpoint_path']}`",
            f"- **Checkpoint Trained**: {status['checkpoint_exists']}",
            f"- **Checkpoint SHA-256**: `{status.get('checkpoint_sha256') or 'n/a'}`",
            f"- **Model Card**: `{status.get('model_card') or 'none'}` (training data, metrics, limitations)",
            f"- **Torch Available**: {status['torch_available']}",
            f"- **Supported Labels**: {', '.join(status['labels'])}",
        ]
        if status.get("torch_error"):
            lines.append(f"- **Torch Error**: {status['torch_error']}")
        if status.get("load_error"):
            lines.append(f"- **Load Error**: {status['load_error']}")
        if meta:
            test = meta.get("test", {})
            thresholds = meta.get("thresholds", {})
            lines.append(f"- **Trained At**: {meta.get('trained_at', 'unknown')} (seed {meta.get('seed', 'n/a')})")
            lines.append(f"- **Architecture**: `{meta.get('config', {})}`")
            lines.append(f"- **Held-out Test Macro-F1**: {test.get('macro_f1', 'n/a')} "
                         f"(exact match {test.get('exact_match', 'n/a')})")
            for label, f1 in test.get("per_label_f1", {}).items():
                lines.append(f"  - `{label}`: F1 {f1}, threshold {thresholds.get(label, 0.5)}")
            real = meta.get("test_real", {})
            if real:
                unmeasured = [label for label, n in real.get("support", {}).items() if not n]
                lines.append(f"- **Real-code Test Macro-F1** (held-out stdlib files): {real.get('macro_f1', 'n/a')}"
                             + (f"; no real-code examples of {', '.join(f'`{u}`' for u in unmeasured)}, so their "
                                "real-world accuracy is unmeasured" if unmeasured else ""))
        return "\n".join(lines)
    except Exception as e:
        return f"Error getting GNN model status: {e!s}"


@_tool("read")
def analyze_code_structure_gnn(file_path: str) -> str:
    """
    Phase 5 Tool: Runs the trained Graph Neural Network over a Python file's AST
    graph to predict structural code smells, independent of the regex/text-based
    detector in `analyze_legacy_codebase`. Python files only (requires a
    syntactically valid AST).

    Args:
        file_path: Target relative or absolute Python file path to analyze.
    """
    try:
        if not file_path.endswith(".py"):
            return f"Error: GNN structural analysis currently only supports Python ('.py') files, got '{file_path}'."

        code = read_legacy_file(file_path)
        if code.startswith("Error:"):
            return code

        probs = gnn_model.predict_smells(code)
        thresholds = gnn_model.get_thresholds()

        lines = [f"## GNN Structural Analysis for `{file_path}`\n"]
        for smell_id, prob in sorted(probs.items(), key=lambda kv: kv[1], reverse=True):
            flag = "⚠️ Likely Present" if prob > thresholds[smell_id] else "OK"
            lines.append(f"- `{smell_id}`: **{prob:.3f}** (threshold {thresholds[smell_id]:.2f}; {flag})")
        lines.append(
            "\n_Predicted from the AST graph (node types, fields and identifiers; strings and comments "
            "are not seen). File-level only, no line localization. Treat as a complementary signal to "
            "`analyze_legacy_codebase`, not a replacement._"
        )
        return "\n".join(lines)
    except SyntaxError as e:
        return f"Error: '{file_path}' is not valid Python 3 syntax, cannot build AST graph: {e!s}"
    except ValueError as e:
        return f"Error: '{file_path}' cannot be analyzed by the GNN: {e!s}"
    except RuntimeError as e:
        return f"Error: GNN model unavailable: {e!s}"
    except Exception as e:
        return f"Error running GNN structural analysis on '{file_path}': {e!s}"
