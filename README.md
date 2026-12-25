# flair-export

A lightweight, **zero-dependency** metrics exporter for [Flair](https://github.com/flair-org/flair) training scripts.

`flair-export` lets any ML training script stage its final or best evaluation metrics into `.flair/metrics.json` with a single line of code—so the next `flair commit` automatically records them alongside your model weights, without installing `flair-cli`, scraping console logs, or manually typing `flair metrics set`.

- **Zero third-party runtime dependencies** — pure Python standard library (`requires-python >= 3.9`).
- **Framework-agnostic** — unwraps 0-D scalars from **PyTorch**, **TensorFlow/Keras**, **TFLite**, **ONNX/NumPy**, **scikit-learn**, and **JAX** via duck-typing (`.item()` / `.numpy()`).
- **Replace by default** — every export represents the latest run so stale metrics cannot leak across uncommitted experiments (`--merge` / `merge=True` to opt in).
- **Ultra-lightweight boundary** — strictly writes `.flair/metrics.json` (or an explicit `--out` file). It never touches `.local_commits/`, model weights, `HEAD`, authentication, signing, or push.

---

## Table of Contents

- [Installation](#installation)
- [Quick Start](#quick-start)
- [End-to-End Flair Workflow](#end-to-end-flair-workflow)
- [Python API Reference](#python-api-reference)
- [CLI Reference](#cli-reference)
- [Supported Flair Formats & Compatibility Matrix](#supported-flair-formats--compatibility-matrix)
- [Framework Integration Guides](#framework-integration-guides)
  - [PyTorch (`.pt`, `.pth`)](#pytorch-pt-pth)
  - [TensorFlow / Keras (`.keras`, `.h5`, `.pb`)](#tensorflow--keras-keras-h5-pb)
  - [TensorFlow Lite (`.tflite`)](#tensorflow-lite-tflite)
  - [ONNX / ONNX Runtime (`.onnx`)](#onnx--onnx-runtime-onnx)
  - [NumPy (`.npz`)](#numpy-npz)
  - [scikit-learn / Joblib / Pickle (`.pkl`, `.joblib`)](#scikit-learn--joblib--pickle-pkl-joblib)
  - [Federated Learning & `num_examples` (Flower / `flair merge`)](#federated-learning--num_examples-flower--flair-merge)
  - [JAX, PyTorch Lightning, Hugging Face & Other Python Stacks](#jax-pytorch-lightning-hugging-face--other-python-stacks)
  - [Shell / Non-Python Pipelines](#shell--non-python-pipelines)
  - [Remote GPU / Offline Training Box](#remote-gpu--offline-training-box)
- [Behavior Semantics](#behavior-semantics)
- [Metrics Schema & Validation Rules](#metrics-schema--validation-rules)
- [`flair-export` vs. `flair metrics`](#flair-export-vs-flair-metrics)
- [Troubleshooting](#troubleshooting)
- [Development & Testing](#development--testing)

---

## Installation

Install in any training environment (does **not** require `flair-cli`):

```bash
pip install flair-export
```

For local development from source:

```bash
pip install -e .
```

**Requirements:** Python `>= 3.9`. Zero third-party packages.

---

## Quick Start

### Python one-liner (recommended)

```python
from flair_export import export_metrics

export_metrics(accuracy=val_acc, val_loss=val_loss, epoch=best_epoch)
```

Or pass a dictionary (keyword arguments override dictionary keys if both are provided):

```python
export_metrics({"accuracy": val_acc, "val_loss": val_loss, "epoch": best_epoch, "num_examples": len(train_ds)})
```

### CLI one-liner

If your script or pipeline already produces a JSON file (default: `./metrics.json`):

```bash
flair-export
```

---

## End-to-End Flair Workflow

`flair-export` only stages **Staged Metrics** into `.flair/metrics.json`. The **4-Step Commit Lifecycle** stays completely in `flair-cli`:

```bash
# 1. Train as usual (your script calls export_metrics(...) at the end and saves model.pt)
python train.py

# 2. Standard Flair 4-step commit lifecycle
flair add model.pt
flair params create --classes cat,dog   # extracts parameters from the model
flair commit -m "Epoch 20 best checkpoint"   # embeds .flair/metrics.json and clears it
flair push
```

After `flair commit` finishes, Flair automatically copies `.flair/metrics.json` into the commit metadata and deletes `.flair/metrics.json` so the next commit starts clean.

---

## Python API Reference

```python
from flair_export import export_metrics, FlairRepoNotFoundError

export_metrics(
    metrics=None,
    *,
    repo_dir=None,
    out=None,
    merge=False,
    strict=False,
    **kwargs,
) -> Path | None
```

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `metrics` | `Mapping[str, Any] \| None` | `None` | Dictionary of metric names to scalar values. |
| `repo_dir` | `str \| Path \| None` | `None` | Explicit Flair repository root containing `.flair/`. Disables upward directory walking. |
| `out` | `str \| Path \| None` | `None` | Write validated metrics directly to this JSON path (bypasses `.flair/` lookup and creates parent directories if needed). |
| `merge` | `bool` | `False` | `False` replaces existing metrics (default). `True` merges into existing metrics and fails if the existing file is malformed JSON. |
| `strict` | `bool` | `False` | `False` emits a `RuntimeWarning` and returns `None` when `.flair/` is missing. `True` raises `FlairRepoNotFoundError`. |
| `**kwargs` | `Any` | — | Additional metric key-value pairs (override matching keys from `metrics`). |

**Returns:** `pathlib.Path` pointing to the written JSON file, or `None` if skipped because no `.flair/` directory was found and `strict=False`.

**Raises:**
- `ValueError` — invalid metric keys/values, `NaN`/`Inf`, nested dicts/lists, Keras `History` object, empty metrics payload, or malformed existing JSON when `merge=True`. (Always raised regardless of `strict`.)
- `FlairRepoNotFoundError` (subclass of `FileNotFoundError`) — no `.flair/` directory found when `strict=True` and `out=None`.

---

## CLI Reference

The CLI is intentionally minimal and accepts **no manual metric flags** (no `--accuracy`, `--val-loss`, `--metric`, etc.). Use `flair metrics set` in `flair-cli` for manual entry.

```bash
# Default: reads ./metrics.json and replaces .flair/metrics.json
flair-export

# Read a specific JSON file
flair-export path/to/results.json

# Read JSON from stdin
cat results.json | flair-export -

# Opt in to merging with existing staged metrics
flair-export --merge
flair-export extra_metrics.json --merge

# Target a specific Flair repository root
flair-export results.json --repo-dir /path/to/my-flair-repo

# Write to an explicit file instead of .flair/metrics.json (e.g. remote GPU box)
flair-export results.json --out exported_metrics.json

# Fail non-zero if no .flair/ directory is found
flair-export --strict
```

| Argument / Flag | Default | Description |
| --- | --- | --- |
| `file` | `./metrics.json` | Input JSON file path, or `-` to read from `stdin`. |
| `--merge` | `False` | Merge into existing staged metrics instead of replacing them (fails on malformed existing JSON). |
| `--repo-dir PATH` | auto walk-up | Explicit Flair repository root containing `.flair/`. |
| `--out PATH` | `.flair/metrics.json` | Write validated JSON to an explicit file path (no `.flair/` required). |
| `--strict` | `False` | Exit `1` if no `.flair/` directory is found (otherwise warns to `stderr` and exits `0`). |
| `--version` | — | Print `flair-export` version and exit. |

**Exit codes:**
- `0` — metrics exported (or skipped with a warning to `stderr` when `.flair/` is missing and `--strict` is not set).
- `1` — missing input file, malformed JSON, validation failure, malformed existing JSON under `--merge`, or missing `.flair/` under `--strict`.
- `2` — invalid/unrecognized CLI flag (including manual flags like `--accuracy`).

---

## Supported Flair Formats & Compatibility Matrix

Based on Flair's `flair_cli/cli/params.py` and `flair_cli/core/config.py`, here is how every Flair-supported format works with `flair-export`:

| Framework / Platform | Flair Extensions | Flair Role | How `flair-export` Unwraps Values |
| --- | --- | --- | --- |
| **PyTorch** | `.pt`, `.pth` | Parameter extraction & base model | 0-D `torch.Tensor` via `.item()` |
| **TensorFlow / Keras** | `.h5`, `.keras`, `.pb` (SavedModel) | Parameter extraction & base model | 0-D `tf.Tensor` via `.numpy().item()` (pass explicit dict/kwargs, not `History`) |
| **TensorFlow Lite** | `.tflite` | Base model / edge graph | Python or NumPy scalars via `.item()` |
| **ONNX / ONNX Runtime** | `.onnx` | Parameter extraction & base model | NumPy scalars / 0-D arrays via `.item()` |
| **NumPy** | `.npz` | Internal / generic parameter container | `np.float32`, `np.int64`, `np.bool_`, 0-D `np.ndarray` via `.item()` |
| **scikit-learn / Joblib / Pickle** | `.pkl`, `.joblib` | Base model container | Python or NumPy scalars via `.item()` |
| **JAX / Flax & others** | export to `.onnx` / `.npz` | Interop via ONNX or NumPy | 0-D `jax.Array` / NumPy scalars via `.item()` |
| **Non-Python / Shell** | any Flair-compatible model | Any workflow | JSON file or `stdin` via `flair-export` CLI |

`flair-export` never imports `torch`, `tensorflow`, `onnx`, `numpy`, or `jax`; it duck-types `.item()` and `.numpy()` directly.

---

## Framework Integration Guides

### PyTorch (`.pt`, `.pth`)

`export_metrics()` unwraps 0-D `torch.Tensor` scalars (CPU or GPU, even with `requires_grad=True`) via `.item()`.

```python
import torch
from flair_export import export_metrics

# ... training loop saving the best checkpoint to model.pt ...
torch.save(best_state_dict, "model.pt")

# Final evaluation (val_acc and val_loss can be Python floats OR 0-D torch.Tensors)
model.eval()
with torch.no_grad():
    val_loss = torch.tensor(0.0)
    correct = torch.tensor(0)
    total = 0
    for x, y in val_loader:
        logits = model(x)
        val_loss += criterion(logits, y) * x.size(0)
        correct += (logits.argmax(dim=1) == y).sum()
        total += x.size(0)

export_metrics(
    {
        "epoch": best_epoch,
        "train_loss": train_loss,          # 0-D tensor or float
        "val_loss": val_loss / total,      # 0-D tensor automatically unwrapped
        "accuracy": correct.float() / total,
        "learning_rate": optimizer.param_groups[0]["lr"],
        "num_examples": len(train_loader.dataset),
    }
)
```

---

### TensorFlow / Keras (`.keras`, `.h5`, `.pb`)

0-D `tf.Tensor` (`EagerTensor`) exposes `.numpy()` rather than `.item()`, which `flair-export` unwraps automatically.

> **Important:** Do **not** pass a raw Keras `History` object (`history = model.fit(...)`) to `export_metrics()`. With `EarlyStopping(restore_best_weights=True)`, the last entry (`[-1]`) in `history.history` may not match the weights you saved. Always export the explicit metrics from your saved/evaluated model.

```python
import tensorflow as tf
from flair_export import export_metrics

early_stop = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True,
)
history = model.fit(train_ds, validation_data=val_ds, epochs=20, callbacks=[early_stop])

# Save in any Flair-supported TensorFlow format
model.save("model.keras")        # or "model.h5" / SavedModel directory with saved_model.pb

# Evaluate the restored/saved model directly (returns floats or 0-D tf.Tensors)
results = model.evaluate(val_ds, return_dict=True)
best_epoch = int(tf.argmin(history.history["val_loss"]).numpy()) + 1

export_metrics(
    {
        "epoch": best_epoch,
        "val_loss": results["loss"],
        "accuracy": results["accuracy"],
        "learning_rate": tf.constant(model.optimizer.learning_rate),  # 0-D tf.Tensor unwrapped
        "num_examples": int(tf.data.experimental.cardinality(train_ds).numpy()),
    }
)
```

If you are using a custom `tf.GradientTape` loop, you can pass 0-D `tf.Tensor` objects from `metric.result()` directly:

```python
export_metrics(
    epoch=epoch,
    train_loss=train_loss_metric.result(),
    val_loss=val_loss_metric.result(),
    accuracy=val_acc_metric.result(),
)
```

---

### TensorFlow Lite (`.tflite`)

Evaluate the converted `.tflite` model with `tf.lite.Interpreter` (or `ai_edge_litert`) and export the resulting Python/NumPy metrics:

```python
import numpy as np
import tensorflow as tf
from flair_export import export_metrics

interpreter = tf.lite.Interpreter(model_path="model.tflite")
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

correct = 0
for x, y in zip(x_val, y_val):
    interpreter.set_tensor(input_details[0]["index"], x[None].astype(np.float32))
    interpreter.invoke()
    pred = interpreter.get_tensor(output_details[0]["index"]).argmax()
    correct += int(pred == y)

acc = np.float32(correct / len(y_val))  # NumPy scalar unwrapped automatically
export_metrics(accuracy=acc, num_examples=len(y_val), notes="tflite int8 eval")
```

---

### ONNX / ONNX Runtime (`.onnx`)

```python
import numpy as np
import onnxruntime as ort
from flair_export import export_metrics

session = ort.InferenceSession("model.onnx")
input_name = session.get_inputs()[0].name

logits = session.run(None, {input_name: x_val.astype(np.float32)})[0]
preds = np.argmax(logits, axis=1)
accuracy = np.mean(preds == y_val)  # np.float64 unwrapped automatically

export_metrics(
    {
        "accuracy": accuracy,
        "num_examples": len(y_val),
        "notes": "onnxruntime validation",
    }
)
```

---

### NumPy (`.npz`)

```python
import numpy as np
from flair_export import export_metrics

# Save parameter dictionary to .npz
np.savez("params.npz", **weights)

export_metrics(
    epoch=np.int64(15),
    train_loss=np.float32(0.18),
    val_loss=np.float32(0.24),
    accuracy=np.array(0.923),   # 0-D ndarray unwrapped via .item()
)
```

---

### scikit-learn / Joblib / Pickle (`.pkl`, `.joblib`)

```python
import joblib
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from flair_export import export_metrics

clf.fit(X_train, y_train)
joblib.dump(clf, "model.joblib")

y_pred = clf.predict(X_val)
export_metrics(
    {
        "accuracy": accuracy_score(y_val, y_pred),
        "precision": precision_score(y_val, y_pred, average="weighted"),
        "recall": recall_score(y_val, y_pred, average="weighted"),
        "f1": f1_score(y_val, y_pred, average="weighted"),
        "num_examples": len(X_train),
    }
)
```

*(For binary/multiclass ROC-AUC or other metrics, pass custom flat scalar keys such as `"auc": roc_auc_score(...)` directly.)*

---

### Federated Learning & `num_examples` (Flower / `flair merge`)

Flair's `flair merge` reads `num_examples` (or `samples`) from each commit's `metrics` object when weighting Flower `FedAvg` aggregation. Exporting `num_examples` ensures accurate weighted averaging across contributors:

```python
from flair_export import export_metrics

# After local client training in a Flower / federated round
export_metrics(
    {
        "epoch": local_epochs,
        "val_loss": local_val_loss,
        "accuracy": local_accuracy,
        "num_examples": len(train_dataset),  # validated as positive int for flair merge
    }
)
```

---

### JAX, PyTorch Lightning, Hugging Face & Other Python Stacks

**JAX / Flax** (0-D `jax.Array` exposes `.item()`):

```python
from flair_export import export_metrics

export_metrics(epoch=step, train_loss=loss, val_loss=eval_loss, accuracy=eval_acc)
```

**PyTorch Lightning**:

```python
from flair_export import export_metrics

trainer.fit(model, datamodule=dm)
metrics = trainer.callback_metrics
export_metrics(
    epoch=trainer.current_epoch,
    train_loss=metrics.get("train_loss"),   # None values are safely skipped
    val_loss=metrics.get("val_loss"),
    accuracy=metrics.get("val_acc"),
)
```

**Hugging Face `Trainer`**:

```python
from flair_export import export_metrics

eval_result = trainer.evaluate()
export_metrics(
    epoch=int(round(eval_result["epoch"])) if "epoch" in eval_result else None,
    val_loss=eval_result.get("eval_loss"),
    accuracy=eval_result.get("eval_accuracy"),
    f1=eval_result.get("eval_f1"),
)
```

---

### Shell / Non-Python Pipelines

Any tool that writes JSON can feed `flair-export`:

```bash
# Default input path: ./metrics.json
./run_training.sh
flair-export

# Explicit file path
flair-export build/eval_metrics.json

# Stream directly from stdin
python evaluate.py --json | flair-export -
```

---

### Remote GPU / Offline Training Box

When your training machine does not have a `.flair/` repository:

1. **On the GPU machine**, write validated metrics to an explicit file with `out=` (or `--out`):

   ```python
   from flair_export import export_metrics

   export_metrics(
       {"accuracy": val_acc, "val_loss": val_loss, "epoch": best_epoch},
       out="exported_metrics.json",
   )
   ```

   *(If you omit `out=` on a machine without `.flair/`, `export_metrics()` warns and returns `None` instead of crashing your training run—unless `strict=True` is set.)*

2. **Copy `exported_metrics.json` and your saved model** back to your initialized Flair repository.

3. **Stage the metrics** and commit:

   ```bash
   flair-export exported_metrics.json
   flair add model.pt
   flair params create --classes cat,dog
   flair commit -m "GPU run #42"
   flair push
   ```

---

## Behavior Semantics

### Replace by default (why?)

Imagine you train **Model A** and export `accuracy`, `precision`, `recall`, and `auc`. Before committing, you retrain **Model B** and only export `accuracy` and `precision`.

- With **replace by default** (`merge=False`), Model B's `.flair/metrics.json` contains **only** `accuracy`, `precision`, and `updatedAt`—never stale `recall` or `auc` from Model A.
- When you intentionally stage metrics from two separate scripts (e.g., training metrics first, then a separate evaluation script adding `auc` and `notes`), opt in to merging with `merge=True` or `--merge`:

```python
# Step 1: training script replaces staged metrics
export_metrics(epoch=20, train_loss=0.19, num_examples=50000)

# Step 2: evaluation script merges additional metrics
export_metrics(accuracy=0.942, auc=0.981, notes="test split eval", merge=True)
```

```bash
flair-export train_metrics.json
flair-export eval_metrics.json --merge
```

### Additional guarantees

- **Atomic writes**: Writes to a temp file in the target directory, calls `flush()` + `os.fsync()`, and swaps into place with `os.replace()`. A crash mid-write cannot corrupt `.flair/metrics.json`.
- **UTC timestamp**: Always sets `"updatedAt"` to an ISO-8601 UTC string ending in `Z` (e.g., `"2026-12-25T10:30:00Z"`). Any incoming `updatedAt` key is replaced with the current timestamp.
- **Malformed existing JSON**:
  - In **replace** mode (`merge=False`): cleanly overwrites the corrupt file.
  - In **merge** mode (`merge=True`): raises `ValueError` / exits `1` rather than silently discarding existing data.
- **Workspace discovery**: Walks upward from `cwd` (like Git locates `.git`) to find `.flair/`, so running `python scripts/train.py` from a subdirectory inside your repo works automatically. It skips the global user config directory (`~/.flair`) so running outside a Flair repo never pollutes your global Flair config. Pass `repo_dir=` / `--repo-dir` to target a specific directory (no walk-up).
- **Missing `.flair/` safety**: When neither `.flair/` nor `out=` is present, warns non-fatally and returns `None` (CLI exits `0`) so long training runs do not fail at the last line. Pass `strict=True` / `--strict` to fail loudly in CI pipelines. No fallback file is ever created automatically.

---

## Metrics Schema & Validation Rules

All metric keys are preserved **verbatim**—`flair-export` never renames or aliases keys (e.g., `validation_loss` stays `validation_loss`, not `val_loss`). Prefer the canonical snake_case keys recognized across Flair:

| Key | Validation Rule | Notes |
| --- | --- | --- |
| `epoch` | Non-negative `int` (not `bool`) | Canonical key from `flair metrics set` |
| `accuracy` | Finite `int` or `float` (not `bool`) | Allows both `0.945` and `94.5` |
| `val_loss` | Finite `int` or `float` (not `bool`) | Negative losses (e.g., NLL/ELBO) allowed |
| `train_loss` | Finite `int` or `float` (not `bool`) | Negative losses allowed |
| `precision` | Finite `int` or `float` (not `bool`) | Canonical key from `flair metrics set` |
| `recall` | Finite `int` or `float` (not `bool`) | Canonical key from `flair metrics set` |
| `f1` | Finite `int` or `float` (not `bool`) | Canonical key from `flair metrics set` |
| `learning_rate` | Finite `int` or `float >= 0` (not `bool`) | Canonical key from `flair metrics set` |
| `num_examples` | Positive `int` (not `bool`) | Used by `flair merge` for FedAvg weighting |
| `samples` | Positive `int` (not `bool`) | Alternate count key checked by `flair merge` |
| `notes` | `str` | Optional human-readable note |
| `updatedAt` | Auto-managed UTC ISO-8601 `...Z` | Always written by `flair-export` |
| *any custom key* | Non-empty `str` key; flat `int`, finite `float`, `str`, or `bool` | e.g., `auc`, `perplexity`, `map50`, `converged` |

**Skipped / rejected inputs:**
- Keys with value `None` are **skipped** (convenient for optional metrics).
- `NaN`, `+Inf`, `-Inf`, nested `dict`/`list`/`tuple`/`set`, `bytes`, `complex`, blank keys, empty payloads (after skipping `None` / `updatedAt`), and wrong canonical types raise `ValueError` (CLI exits `1`).
- Raw Keras `History` objects raise `ValueError` with guidance to pass explicit final/best metrics.

---

## `flair-export` vs. `flair metrics`

| Tool | Best For | Dependencies | Default Mode | Malformed Existing JSON |
| --- | --- | --- | --- | --- |
| `flair-export` | Automated export from training scripts or JSON files | None (stdlib only, Python `>=3.9`) | **Replace** (`--merge` to merge) | Fails on `--merge`; overwrites on replace |
| `flair metrics set` | Manual CLI entry of individual metrics | Full `flair-cli` (Python `>=3.11`) | Merge | Warns and resets |
| `flair metrics import` | Importing the latest MLflow run from `mlruns/` | Full `flair-cli` (Python `>=3.11`) | Merge | Warns and resets |

---

## Troubleshooting

- **`Warning: No .flair directory found... Skipping metric export.`**: Your working directory is not inside an initialized Flair repo. Either run inside a repo initialized with `flair init`, pass `repo_dir=` / `--repo-dir`, or pass `out=` / `--out` to save metrics for later import.
- **`Error: Metrics file not found: metrics.json`**: Bare `flair-export` looks for `./metrics.json`. Pass the actual file path (`flair-export path/to/file.json`), pipe via stdin (`flair-export -`), or call `export_metrics(...)` directly from Python.
- **`ValueError: Expected metrics to be a mapping (dict), got History...`**: Extract explicit best/final scalar values from `model.evaluate(..., return_dict=True)` or your tracked best epoch instead of passing the Keras `History` object.
- **`ValueError: Cannot merge into malformed metrics file...`**: Existing `.flair/metrics.json` is corrupt. Run without `--merge` (replace mode) or run `flair metrics reset` first.
- **`ValueError: Metric '...' must be a finite number`**: Check for `NaN`/`Inf` loss values or passing a string like `"0.94"` instead of a numeric `0.94`.

---

## Development & Testing

```bash
pip install -e .
pytest -v
```
