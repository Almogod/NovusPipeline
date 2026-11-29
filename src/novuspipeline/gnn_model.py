"""
gnn_model.py — NovusPipeline Phase 5: GNN Structural Code-Smell Classifier

A graph neural network over the AST graphs from `code_graph.py` that predicts,
per Python file, which smells from `modernizer.LegacySmellDetector` are
present. Node inputs are learned embeddings of (AST type, parent field,
identifier bucket) plus scalar position features; graph readout is max +
attention pooling, so one smelly node is not averaged away in a large file.

The pooled graph vector (`encode_graph`) is the intended "structure" input
for a future graph+transformer hybrid encoder.

The architecture is described by `GNNConfig`, which is saved into the
checkpoint metadata, so a checkpoint always reloads with the architecture it
was trained with.
"""

import json
import os
import time
from dataclasses import asdict, dataclass
from typing import Any

from .code_graph import (
    FIELD_NAMES,
    NODE_TYPES,
    NUM_SCALAR_FEATURES,
    NUM_TOKEN_BUCKETS,
    build_graph_from_code,
)

# PY-SMELL-001 (Python 2 `print x`) is excluded: it is invalid Python 3, so it
# can never appear in an ast.parse()-able graph.
SMELL_LABELS: list[str] = [
    "PY-SMELL-002",  # Obsolete urllib/urllib2 import
    "PY-SMELL-003",  # Bare except clause
    "PY-SMELL-004",  # Deprecated os.popen
    "PY-SMELL-005",  # Unsafe pickle serialization
    "PY-SMELL-006",  # Missing type hints
]


@dataclass
class GNNConfig:
    # Defaults = winner of the multi-seed sweep (selected on validation real code only).
    conv: str = "sage"            # "gcn" | "sage" | "sage_max" | "gin"
    num_layers: int = 4
    hidden_dim: int = 128
    type_embed_dim: int = 32
    field_embed_dim: int = 16
    token_embed_dim: int = 32
    dropout: float = 0.1
    use_tokens: bool = True       # ablation switch: False reproduces the type-only model


# The trained checkpoint ships inside the package; NOVUS_GNN_DIR points at a retrained one.
_MODEL_DIR = os.environ.get("NOVUS_GNN_DIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
CHECKPOINT_PATH = os.path.join(_MODEL_DIR, "smell_gnn.pt")
METADATA_PATH = os.path.join(_MODEL_DIR, "metadata.json")

_MODEL = None
_MODEL_MTIME: float | None = None
_LOAD_ERROR: str | None = None


def _require_torch():
    try:
        import torch
        import torch_geometric  # noqa: F401
        return torch
    except ImportError as e:
        raise RuntimeError(
            'GNN features need the optional extra: pip install "novuspipeline[gnn]" '
            f"(torch + torch_geometric). Import error: {e}"
        ) from e


def build_model(config: GNNConfig | None = None):
    """Constructs a fresh, untrained SmellGNN for `config`."""
    return _build_model(config or GNNConfig())


def _build_model(config: GNNConfig):
    torch = _require_torch()
    import torch.nn as nn
    import torch.nn.functional as F
    from torch_geometric.nn import GCNConv, GINConv, SAGEConv, global_max_pool
    from torch_geometric.nn.aggr import AttentionalAggregation

    def make_conv(in_dim: int, out_dim: int):
        if config.conv == "gcn":
            return GCNConv(in_dim, out_dim)
        if config.conv == "sage":
            return SAGEConv(in_dim, out_dim)
        if config.conv == "sage_max":
            # Max aggregation: one distinctive child (e.g. a `returns` annotation)
            # is not diluted by a function's many body statements.
            return SAGEConv(in_dim, out_dim, aggr="max")
        if config.conv == "gin":
            return GINConv(nn.Sequential(nn.Linear(in_dim, out_dim), nn.ReLU(), nn.Linear(out_dim, out_dim)))
        raise ValueError(f"Unknown conv type '{config.conv}'.")

    class SmellGNN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = config
            self.type_embedding = nn.Embedding(len(NODE_TYPES), config.type_embed_dim)
            self.field_embedding = nn.Embedding(len(FIELD_NAMES), config.field_embed_dim)
            in_dim = config.type_embed_dim + config.field_embed_dim + NUM_SCALAR_FEATURES
            if config.use_tokens:
                self.token_embedding = nn.Embedding(NUM_TOKEN_BUCKETS, config.token_embed_dim, padding_idx=0)
                in_dim += config.token_embed_dim

            self.convs = nn.ModuleList(
                [make_conv(in_dim if i == 0 else config.hidden_dim, config.hidden_dim)
                 for i in range(config.num_layers)]
            )
            self.dropout = nn.Dropout(config.dropout)
            self.attention_pool = AttentionalAggregation(gate_nn=nn.Linear(config.hidden_dim, 1))
            self.classifier = nn.Sequential(
                nn.Linear(config.hidden_dim * 2, config.hidden_dim),
                nn.ReLU(),
                nn.Dropout(config.dropout),
                nn.Linear(config.hidden_dim, len(SMELL_LABELS)),
            )

        def encode(self, data, batch):
            parts = [
                self.type_embedding(data.node_type_ids),
                self.field_embedding(data.node_field_ids),
                data.node_features,
            ]
            if config.use_tokens:
                parts.append(self.token_embedding(data.node_token_ids))
            x = torch.cat(parts, dim=-1)
            for i, conv in enumerate(self.convs):
                h = F.relu(conv(x, data.edge_index))
                x = self.dropout(h) + (x if i > 0 else 0)
            return torch.cat([global_max_pool(x, batch), self.attention_pool(x, batch)], dim=-1)

        def forward(self, data, batch):
            return self.classifier(self.encode(data, batch))  # logits [num_graphs, num_labels]

    return SmellGNN()


def graph_dict_to_pyg_data(graph: dict[str, Any], y: list[float] | None = None):
    """Converts the plain-dict graph from code_graph.py into a PyG Data object."""
    torch = _require_torch()
    from torch_geometric.data import Data

    data = Data(
        node_type_ids=torch.tensor(graph["node_type_ids"], dtype=torch.long),
        node_field_ids=torch.tensor(graph["node_field_ids"], dtype=torch.long),
        node_token_ids=torch.tensor(graph["node_token_ids"], dtype=torch.long),
        node_features=torch.tensor(graph["node_features"], dtype=torch.float),
        edge_index=torch.tensor(graph["edge_index"], dtype=torch.long).t().contiguous(),
        num_nodes=graph["num_nodes"],
    )
    if y is not None:
        data.y = torch.tensor([y], dtype=torch.float)
    return data


def _read_metadata() -> dict[str, Any]:
    if not os.path.exists(METADATA_PATH):
        return {}
    try:
        with open(METADATA_PATH, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def get_thresholds() -> dict[str, float]:
    """Per-label decision thresholds calibrated on the validation split at training time."""
    saved = _read_metadata().get("thresholds") or {}
    return {label: float(saved.get(label, 0.5)) for label in SMELL_LABELS}


MODEL_CARD_PATH = os.path.join(_MODEL_DIR, "MODEL_CARD.md")
_SHA_CACHE: dict[str, tuple[float, str]] = {}


def checkpoint_sha256() -> str | None:
    """SHA-256 of the checkpoint (member 0), cached until the file changes: identifies the model."""
    try:
        mtime = os.path.getmtime(CHECKPOINT_PATH)
    except OSError:
        return None
    cached = _SHA_CACHE.get(CHECKPOINT_PATH)
    if cached and cached[0] == mtime:
        return cached[1]
    import hashlib
    with open(CHECKPOINT_PATH, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    _SHA_CACHE[CHECKPOINT_PATH] = (mtime, digest)
    return digest


def get_gnn_status() -> dict[str, Any]:
    """Returns checkpoint/metadata status without requiring torch to be importable."""
    try:
        _require_torch()
        torch_available, torch_error = True, None
    except RuntimeError as e:
        torch_available, torch_error = False, str(e)

    return {
        "checkpoint_path": CHECKPOINT_PATH,
        "checkpoint_exists": os.path.exists(CHECKPOINT_PATH),
        "checkpoint_sha256": checkpoint_sha256(),
        "model_card": MODEL_CARD_PATH if os.path.exists(MODEL_CARD_PATH) else None,
        "labels": SMELL_LABELS,
        "metadata": _read_metadata(),
        "torch_available": torch_available,
        "torch_error": torch_error,
        "load_error": _LOAD_ERROR,
    }


def _member_paths() -> list[str]:
    members = _read_metadata().get("members") or [os.path.basename(CHECKPOINT_PATH)]
    return [os.path.join(_MODEL_DIR, m) for m in members]


def _load_model():
    """List of ensemble members (a single-model checkpoint is a 1-member ensemble), or None."""
    global _MODEL, _MODEL_MTIME, _LOAD_ERROR

    if not os.path.exists(CHECKPOINT_PATH):
        _MODEL = None
        _LOAD_ERROR = f"No trained checkpoint at '{CHECKPOINT_PATH}'. Run `train_gnn.py` first."
        return None

    # Reload if train_gnn.py replaced the checkpoint while the server was running.
    mtime = os.path.getmtime(CHECKPOINT_PATH)
    if _MODEL is not None and mtime == _MODEL_MTIME:
        return _MODEL

    try:
        torch = _require_torch()
        config = GNNConfig(**_read_metadata().get("config", {}))
        members = []
        for path in _member_paths():
            model = build_model(config)
            # weights_only: a checkpoint is tensors, never pickled code (the default before torch 2.6
            # would execute a pickle from a NOVUS_GNN_DIR someone else filled).
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            model.eval()
            members.append(model)
        _MODEL, _MODEL_MTIME, _LOAD_ERROR = members, mtime, None
        return members
    except Exception as e:
        _MODEL = None
        _LOAD_ERROR = f"Failed to load GNN checkpoint: {e}"
        return None


def _probs_and_embedding(members, data, batch):
    """Ensemble-mean probabilities; embedding from member 0 (members' latent spaces differ)."""
    torch = _require_torch()
    embedding = members[0].encode(data, batch)
    probs = torch.stack([torch.sigmoid(m.classifier(embedding if i == 0 else m.encode(data, batch)))
                         for i, m in enumerate(members)]).mean(dim=0)
    return probs, embedding


def _run(code: str, encode_only: bool):
    members = _load_model()
    if members is None:
        raise RuntimeError(_LOAD_ERROR or "GNN model unavailable.")
    torch = _require_torch()
    data = graph_dict_to_pyg_data(build_graph_from_code(code))
    batch = torch.zeros(data.num_nodes, dtype=torch.long)
    with torch.no_grad():
        if encode_only:
            return members[0].encode(data, batch)
        return _probs_and_embedding(members, data, batch)[0]


def predict_smells(code: str) -> dict[str, float]:
    """
    Returns {smell_id: probability}. Compare against `get_thresholds()`, not 0.5.

    Raises RuntimeError if torch/the checkpoint are unavailable, SyntaxError for
    invalid Python 3, ValueError for pathologically nested or oversized source.
    """
    probs = _run(code, encode_only=False).squeeze(0).tolist()
    return dict(zip(SMELL_LABELS, probs))


def encode_graph(code: str) -> list[float]:
    """Pooled graph embedding (2 * hidden_dim floats), for downstream fusion models."""
    return _run(code, encode_only=True).squeeze(0).tolist()


def analyze_many(codes: list[str], batch_size: int = 64) -> list[dict[str, Any] | None]:
    """
    Batched smell probabilities + graph embeddings, one forward pass per batch.
    Returns, per input, {"probs": {smell_id: p}, "embedding": [...]}, or None if
    that input could not be turned into a graph (syntax error, too large, ...).
    Raises RuntimeError if the model itself is unavailable.
    """
    members = _load_model()
    if members is None:
        raise RuntimeError(_LOAD_ERROR or "GNN model unavailable.")
    torch = _require_torch()
    from torch_geometric.data import Batch

    graphs: list[Any] = []
    for code in codes:
        try:
            graphs.append(graph_dict_to_pyg_data(build_graph_from_code(code)))
        except (SyntaxError, ValueError):
            graphs.append(None)

    results: list[dict[str, Any] | None] = [None] * len(codes)
    valid = [i for i, g in enumerate(graphs) if g is not None]
    with torch.no_grad():
        for start in range(0, len(valid), batch_size):
            idx = valid[start:start + batch_size]
            batch = Batch.from_data_list([graphs[i] for i in idx])
            probs, embeddings = _probs_and_embedding(members, batch, batch.batch)
            for row, i in enumerate(idx):
                results[i] = {
                    "probs": dict(zip(SMELL_LABELS, probs[row].tolist())),
                    "embedding": embeddings[row].tolist(),
                }
    return results


def save_checkpoint(models, config: GNNConfig, thresholds: dict[str, float], metrics: dict[str, Any]) -> None:
    """Saves one model or an ensemble (list). Member 0 is always `smell_gnn.pt`."""
    torch = _require_torch()
    models = models if isinstance(models, list) else [models]
    os.makedirs(_MODEL_DIR, exist_ok=True)
    names = [os.path.basename(CHECKPOINT_PATH)] + [f"smell_gnn_{i}.pt" for i in range(1, len(models))]
    # Write extra members and metadata before member 0: its mtime is what triggers
    # running servers to reload, so everything it refers to must already exist.
    for name, model in list(zip(names, models))[1:]:
        torch.save({k: v.cpu() for k, v in model.state_dict().items()}, os.path.join(_MODEL_DIR, name))
    metadata = {
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "labels": SMELL_LABELS,
        "config": asdict(config),
        "thresholds": thresholds,
        "members": names,
        **metrics,
    }
    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    torch.save({k: v.cpu() for k, v in models[0].state_dict().items()}, CHECKPOINT_PATH)
    for stale in os.listdir(_MODEL_DIR):
        if stale.startswith("smell_gnn_") and stale.endswith(".pt") and stale not in names:
            os.remove(os.path.join(_MODEL_DIR, stale))
