# flair-export

Lightweight, zero-dependency metrics exporter for Flair training scripts.

`flair-export` validates final or best evaluation metrics and writes them atomically to `.flair/metrics.json` so the next `flair commit` picks them up automatically — without installing `flair-cli` or manually re-entering values with `flair metrics set`.

- **Zero third-party dependencies** (Python `>=3.9`, standard library only)
- **Framework-agnostic**: unwraps 0-D scalars from **PyTorch**, **TensorFlow**, **ONNX/NumPy**, and **JAX** via duck-typing (`.item()` and `.numpy()`)
- **Replace by default**: prevents stale metrics from leaking across uncommitted runs (`merge=True` / `--merge` to opt in)
- **Local-first boundary**: never touches `.local_commits/`, model weights, auth, signing, or push

## Install

```bash
pip install flair-export
```

For local development:

```bash
pip install -e .
```

## Python One-Liner (Recommended)

```python
from flair_export import export_metrics

# Dict or keyword arguments — works with Python, NumPy, PyTorch, TensorFlow, and JAX scalars
export_metrics({"accuracy": acc, "val_loss": val_loss, "epoch": epoch, "num_examples": len(train_ds)})

# Or keyword arguments directly
export_metrics(accuracy=acc, val_loss=val_loss, epoch=epoch)

# Explicitly merge into existing staged metrics instead of replacing
export_metrics(notes="best checkpoint", merge=True)
```

For TensorFlow/Keras, pass the explicit final or best metrics you saved rather than a raw `History` object (so `restore_best_weights=True` cannot be misreported):

```python
export_metrics(accuracy=val_acc, val_loss=val_loss, epoch=best_epoch)
```

## CLI Usage

The CLI is intentionally minimal and accepts no manual metric flags (use `flair metrics set` in `flair-cli` for manual entry):

```bash
# Default: reads ./metrics.json and replaces .flair/metrics.json
flair-export

# Read a specific file or stdin
flair-export path/to/results.json
cat results.json | flair-export -

# Opt in to merging with existing staged metrics
flair-export --merge

# Remote GPU box (no .flair/ present): write to an explicit file
flair-export results.json --out exported_metrics.json

# Fail loudly if no .flair/ directory is found
flair-export --strict
```

### Flags

| Flag | Description |
| --- | --- |
| `file` | Input JSON file path or `-` for stdin (default: `./metrics.json`) |
| `--merge` | Merge into existing staged metrics instead of replacing them (fails on malformed existing JSON) |
| `--repo-dir PATH` | Explicit Flair repository root containing `.flair/` |
| `--out PATH` | Write validated metrics to an explicit file instead of `.flair/metrics.json` |
| `--strict` | Fail if no `.flair/` directory is found (otherwise warns and exits `0`) |

## Behavior & Validation

- **Replace by default**: overwrites `.flair/metrics.json` so every export represents the latest run; `--merge` / `merge=True` preserves existing keys and rejects malformed existing JSON.
- **Atomic writes & timestamp**: writes via a temp file + `os.replace` and sets UTC ISO-8601 `updatedAt` (`...Z`).
- **Workspace discovery**: walks upward from `cwd` to locate `.flair/`, unless `repo_dir` or `out` is provided.
- **Missing `.flair/`**: emits a non-fatal warning and returns `None` / exits `0` unless `strict=True` / `--strict` is set.
- **Verbatim keys & canonical validation**: keys are never aliased or renamed.
  - `epoch`: non-negative `int` (not `bool`)
  - `num_examples`, `samples`: positive `int` (not `bool`, used by `flair merge` FedAvg weighting)
  - `learning_rate`: finite number `>= 0` (not `bool`)
  - `accuracy`, `precision`, `recall`, `f1`, `val_loss`, `train_loss`: finite number (not `bool`; negative losses and percentage-scale accuracy are allowed)
  - `notes`: `str`
  - Custom keys: flat JSON scalars (`int`, finite `float`, `str`, `bool`). `None` values are skipped; `NaN`, `Inf`, and nested dicts/lists raise `ValueError`.
