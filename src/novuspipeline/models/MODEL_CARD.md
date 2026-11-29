# Model card: SmellGNN (structural code-smell classifier)

The graph neural network bundled with NovusPipeline as `models/smell_gnn.pt`. It is the
optional `[gnn]` part of the analysis; everything it does, the rule engine also does.

## Identity

| | |
|---|---|
| Checkpoint | `smell_gnn.pt`, SHA-256 `a46f060885bd6e9c0f70513b29e4429fc3adf19442cea5676e49d4a2c1fb542a` |
| Trained | 2026-10-09 17:48:05 UTC, seed 42, one model (no ensemble), 28 epochs, learning rate 0.001 |
| Metadata | `models/metadata.json`: configuration, thresholds, every metric below |
| Architecture | GraphSAGE, 4 layers, hidden size 128, dropout 0.1, 288,694 parameters (`gnn_model.py`) |
| Input | the syntax tree of one Python 3 file or function as a graph (`code_graph.py`): node type, parent field, a hashed identifier bucket (4,096 buckets; variable, attribute and imported module names only: no function, class or parameter names, strings or comments) and four position scalars per node; at most 150,000 nodes |
| Output | a probability for each of five labels, and a pooled graph embedding |
| Labels | `PY-SMELL-002` urllib2 / Python 2 urllib API, `PY-SMELL-003` bare `except:`, `PY-SMELL-004` `os.popen`, `PY-SMELL-005` pickle deserialization, `PY-SMELL-006` missing type hints |
| Thresholds | 0.5 for every label (calibrated on the validation split) |
| Format | a PyTorch state dict, loaded with `weights_only=True`: loading it executes no code |
| Licence | MIT, with the package |

`get_gnn_model_status` reports the SHA-256 of the checkpoint actually loaded, so findings can be
traced to the model that produced them.

## Intended use

Inside NovusPipeline only, alongside the rule engine:

- a second opinion on the five labels (findings marked `gnn` or `rules+gnn`);
- function-level flags in large files;
- ranking files by risk (`get_codebase_overview`), where a GNN-only finding adds to the score;
- structural similarity search (`find_similar_code`), from the embeddings.

It never changes code and never decides what is committed. Rewrites come from the rule engine,
Ruff, the team's standards or the optional LLM, and every commit is gated by the project's tests.
A wrong prediction can reorder a worklist or add or miss a finding; it cannot change behavior.

Out of scope: security scanning, bug finding in general, any language other than Python 3,
anything beyond the five labels, and any decision made without the rule engine and the tests.

## Training data

The model is **distilled from the rule engine** (`modernizer.LegacySmellDetector`): every
training example is labelled by the rules, and the model learns to reproduce those labels
from structure. No human labels are involved.

| Source | Use | Licence |
|---|---|---|
| Synthetic files from templates (`train_gnn.py`): smelly code, hard negatives that look the same but use a different API, clean code, typed and untyped variants, methods as well as functions | 2,000 samples, all splits | generated |
| The training interpreter's standard library | 2,000 real chunks; files assigned to train/validation/test by name hash | Python Software Foundation License |
| Third-party packages installed in the training environment | 25 chunks per package; whole packages assigned to one split (70/15/15 by name hash), so test packages are never seen in training | the packages' own licences (see below) |

Split sizes: train 7,838; validation 1,423 (1,123 of them real code); test 676; real-code test
376; external packages 885. Only training data is augmented.

**Provenance gap for this checkpoint:** the list of third-party packages, their versions and
licences, and the exact interpreter and library versions were not recorded when it was trained.
`train_gnn.py` now records them (`provenance` in `metadata.json`) for every new checkpoint, and
this card must be updated from that record.

The model sees code only as syntax-tree structure plus hashed identifiers, and outputs labels and
an embedding, not text: it cannot reproduce code it was trained on. Source code can contain names
and e-mail addresses in comments and strings; comments are not part of the graph, and string
contents are not hashed into identifiers.

## Evaluation

All numbers measure **agreement with the rule engine** on unseen data, not whether a smell is
really present: the model inherits the rules' blind spots and cannot do better than them.

| Split | Samples | Macro-F1 | Exact match |
|---|---|---|---|
| Validation | 1,423 | 0.9999 | 0.9993 |
| Validation, real code | 1,123 | 0.9997 | 0.9991 |
| Test (synthetic + stdlib) | 676 | 0.999 | 0.9985 |
| Test, real code (stdlib) | 376 | 0.99 | 0.9973 |
| External packages (never trained on) | 885 | 1.0 | 0.9989 |

How much real code each label was measured on (validation / test / external positives):

| Label | Real-code positives | Real-code F1 | What it means |
|---|---|---|---|
| `PY-SMELL-002` urllib2 | 0 / 0 / 0 | not measurable | **unmeasured on real code**: modern code does not use urllib2; only synthetic results exist |
| `PY-SMELL-003` bare except | 16 / 12 / 8 | 1.0 / 0.96 / 1.0 | measured; false-positive rate 0.27% on the real-code test |
| `PY-SMELL-004` os.popen | 0 / 1 / 0 | 1.0 (one example) | effectively unmeasured |
| `PY-SMELL-005` pickle | 1 / 1 / 0 | 1.0 (two examples) | effectively unmeasured; false-positive rate 0.11% on external packages |
| `PY-SMELL-006` missing hints | 657 / 357 / 365 | 0.999–1.0 | measured, and dominates the real-code data |

Stress tests (`python -m novuspipeline.eval_gnn`), the deterministic ones enforced in CI by
`eval_gnn --gate` against `models/quality_gate.json`:

| Suite | Result |
|---|---|
| In-distribution (fresh seeded corpus) | macro-F1 1.0 |
| Contrast pairs (a smell vs a lookalike that is clean) | 1.0 for every label |
| Invariance to meaning-preserving rewrites | renamed parameters 0.995, reordered definitions 0.9975, added docstrings 1.0 |
| One smell hidden in files of up to 250 clean functions | probability 1.0 at every size |

## Limitations

- Agreement with rules, not ground truth (see above). Where the rules are wrong, so is the model.
- Three of the five labels have almost no real-code evidence; treat GNN-only findings for them as
  hints until a retrained checkpoint measures them.
- Python 3 only; files that do not parse are not analysed (Python 2 `print x` is therefore not a label).
- The real-code data is the standard library and common packages; generated, minified or
  obfuscated code, and very large files (over 150,000 nodes), are outside what was tested.
- Thresholds are uniform (0.5); there is no per-codebase calibration.

## Maintenance

Retrain with `python -m novuspipeline.train_gnn`, which writes the checkpoint, `metadata.json` and
its provenance. Then run `python -m novuspipeline.eval_gnn`, update this card (identity,
provenance, every table) and `models/quality_gate.json`, and never lower a quality minimum to make a
change pass. `tests/test_model_card.py` fails when the checkpoint changes and this card does not.
