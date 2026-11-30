# AI in NovusPipeline: what it uses, what it sees, and how to control it

NovusPipeline works without any machine-learning model. Two components are optional: a small
graph neural network (bundled) and a local LLM (off unless installed and asked for). Neither
can commit anything by itself: every change is verified by the project's tests in a sandbox and
lands on a separate branch for review.

## The components

| Component | What it is | Sees | Leaves the machine |
|---|---|---|---|
| Rule engine, Ruff, rule packs | Deterministic code, no model | Your files | Nothing |
| Guideline store (RAG) | TF-IDF vectors in a local SQLite file, no model | Guideline text | Nothing |
| History learner | Statistics over your git history (which calls the team replaced), no model | Your commits | Nothing |
| **SmellGNN** (`[gnn]` extra) | A 289k-parameter graph neural network, bundled, MIT; see its [model card](https://github.com/Almogod/NovusPipeline/blob/main/src/novuspipeline/models/MODEL_CARD.md) | The syntax-tree structure of your files | Nothing |
| **Local LLM** (`[llm]` extra) | A language model run on your machine, downloaded from Hugging Face | See below | Only the model download (see below) |

## The local LLM

### When it runs

Only when you ask for it: `use_llm=true` on `run_autonomous_modernization_pipeline`, the
`generate_llm_modernization_proposal` tool, or `novuspipeline fix --llm`. The organization policy
can switch it off for everyone (`allow_llm = false`). Without the `[llm]` extra (or
`NOVUS_LLM_PYTHON`) nothing is loaded and the rule-based modernizer is used.

### What it is sent

Everything in the prompt comes from your machine and goes to a worker process on your machine,
over a pipe. Nothing is sent to an API. The prompt (`local_llm.generate_modernization_messages`)
contains:

1. A fixed system prompt: "You are NovusPipeline, an autonomous code modernization AI. Refactor
   the legacy code to comply with the guidelines (modern libraries, explicit type hints, no bare
   except, secure APIs) while strictly preserving its behavior. …"
2. Guidelines: matching entries from the guideline store and your organization's rule packs.
3. Codebase context: which modules import the file, the names they use from it, and where the
   findings are.
4. The full source of the one file being modernized.

Prompts and model output are not logged: the worker log records loading and errors only, and
the audit log stores long arguments as a SHA-256 hash and length.

### Network traffic

The worker downloads the model from Hugging Face on first use, then reads it from the local cache
(`HF_HOME`). Hugging Face sees the model name and library versions, never your code. Telemetry is
disabled (`HF_HUB_DISABLE_TELEMETRY=1`). With `NOVUS_LLM_OFFLINE=1`, or the policy's
`llm_offline = true`, it never connects: copy the model into the cache beforehand.

### What its output can do

The file's own content is untrusted (it can contain text written to steer the model), and so is
the model's reply. A proposal is used only if it passes every gate:

- it parses, and introduces no rule-engine smells, no high-severity Ruff findings and no
  violations of your rule packs;
- it keeps every name other modules import, and adds no unexpected top-level definitions;
- your tests pass on it, run in the sandbox against a disposable worktree;
- it is committed only to a separate branch: your working copy and checked-out branch are never
  touched, and the change reaches `main` only through your review.

The model's code is never executed except by your tests inside the sandbox.

### Models and licences

| | Default | Licence |
|---|---|---|
| Base model | `unsloth/Qwen3.5-2B`, a re-upload of `Qwen/Qwen3.5-2B` (Qwen Team) | Apache-2.0, per the upstream `LICENSE`; check the exact repository and revision you approve |
| Training data of the base model | Chosen and documented by its authors, not by this project; see its model card on Hugging Face | |
| Adapter (optional, `NOVUS_LLM_PATH`) | None ships; a LoRA adapter you train or obtain | yours to decide |
| Libraries | `transformers`, `peft`, `accelerate`, `safetensors` | Apache-2.0 |
| | `torch` | BSD-3-Clause |

Models are loaded without `trust_remote_code`: no Python code that comes with a model runs.
Models that need custom code are therefore not supported.

### Using another model

| Variable | Effect |
|---|---|
| `NOVUS_LLM_BASE_MODEL` | Hugging Face model id (default `unsloth/Qwen3.5-2B`); any causal language model `transformers` can load with `AutoModelForCausalLM` and that has a chat template |
| `NOVUS_LLM_REVISION` | Exact revision (commit hash) to download, so the weights cannot change upstream; recommended in production |
| `NOVUS_LLM_PATH` | A LoRA adapter directory (its `adapter_config.json` names the base model) |
| `NOVUS_LLM_ADAPTER` | `0` loads the base model only, ignoring the adapter |
| `NOVUS_LLM_MERGE` | `0` keeps the adapter unmerged (needed to compare with and without it) |
| `NOVUS_LLM_PYTHON` | Interpreter for the worker, e.g. a separate GPU environment |
| `NOVUS_LLM_OFFLINE` | `1`: never download, use the local cache only |

Before adopting a model, compare it with the current one on the same cases:
`python -m novuspipeline.eval_llm` (parses, passes the gate, resolves smells, keeps the API, and
keeps behavior on probe calls, run in an isolated subprocess). `get_local_llm_status` shows the
model, revision and adapter actually loaded.

### Organization controls

In the policy file (see [enterprise.md](enterprise.md), "Organization policy"):

```toml
allow_llm   = true
llm_offline = true                                    # never download; use the cache
llm_models  = ["unsloth/Qwen3.5-2B@<commit hash>"]    # the only models that may load
```

`llm_models` lists the base models the LLM may load: `name` allows any revision,
`name@revision` only that one, and `[]` allows none. When several policy files set it, only
models every one of them allows are permitted. It is checked before the worker starts and again
by the worker on the model it actually loads; a refused model falls back to the rule-based
modernizer and says why.
