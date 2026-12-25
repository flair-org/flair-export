"""Core validation, workspace discovery, and atomic staging for flair-export."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any
import warnings

METRICS_FILENAME = "metrics.json"
FLAIR_DIRNAME = ".flair"
UPDATED_AT_KEY = "updatedAt"

_NON_NEGATIVE_INT_KEYS = frozenset({"epoch"})
_POSITIVE_INT_KEYS = frozenset({"num_examples", "samples"})
_NON_NEGATIVE_FLOAT_KEYS = frozenset({"learning_rate"})
_FINITE_NUMBER_KEYS = frozenset(
    {"accuracy", "precision", "recall", "f1", "val_loss", "train_loss"}
)
_STRING_KEYS = frozenset({"notes"})


class FlairRepoNotFoundError(FileNotFoundError):
    """Raised when no .flair directory can be found in strict mode."""


def _utc_timestamp() -> str:
    return (
        datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def _unwrap_scalar(value: Any) -> Any:
    """Unwrap 0-D tensor/array scalars across PyTorch, TensorFlow, NumPy, and JAX.

    Uses pure duck-typing so flair-export requires zero third-party dependencies.
    """
    if value is None or isinstance(value, (bool, int, float, str)):
        return value

    # PyTorch 0-D Tensor, NumPy scalar / 0-D ndarray, JAX scalar Array
    item_fn = getattr(value, "item", None)
    if callable(item_fn):
        try:
            return item_fn()
        except Exception as exc:
            raise ValueError(f"Could not extract scalar value via .item(): {exc}") from exc

    # TensorFlow 0-D EagerTensor (exposes .numpy() rather than .item())
    numpy_fn = getattr(value, "numpy", None)
    if callable(numpy_fn):
        try:
            np_val = numpy_fn()
        except Exception as exc:
            raise ValueError(f"Could not extract scalar value via .numpy(): {exc}") from exc
        np_item_fn = getattr(np_val, "item", None)
        if callable(np_item_fn):
            try:
                return np_item_fn()
            except Exception as exc:
                raise ValueError(
                    f"Could not extract scalar value via .numpy().item(): {exc}"
                ) from exc
        return np_val

    return value


def _is_finite_number(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    if isinstance(value, float):
        return math.isfinite(value)
    return False


def _validate_metric_value(key: str, raw_value: Any) -> Any:
    """Validate and normalize a single metric value; raise ValueError if invalid."""
    value = _unwrap_scalar(raw_value)

    if value is None:
        return None

    if key in _NON_NEGATIVE_INT_KEYS:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"Metric '{key}' must be a non-negative integer, got {value!r}.")
        return value

    if key in _POSITIVE_INT_KEYS:
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"Metric '{key}' must be a positive integer, got {value!r}.")
        return value

    if key in _NON_NEGATIVE_FLOAT_KEYS:
        if not _is_finite_number(value) or value < 0:
            raise ValueError(
                f"Metric '{key}' must be a finite non-negative number, got {value!r}."
            )
        return value

    if key in _FINITE_NUMBER_KEYS:
        if not _is_finite_number(value):
            raise ValueError(f"Metric '{key}' must be a finite number, got {value!r}.")
        return value

    if key in _STRING_KEYS:
        if not isinstance(value, str):
            raise ValueError(f"Metric '{key}' must be a string, got {value!r}.")
        return value

    # Custom keys: allow flat JSON scalars only (bool, int, finite float, str).
    if isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Metric '{key}' must be finite, got {value!r}.")
        return value

    raise ValueError(
        f"Metric '{key}' must be a flat JSON scalar (int, float, str, bool), "
        f"got {type(value).__name__}: {value!r}."
    )


def validate_metrics(metrics: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a mapping of metrics and return a clean, JSON-safe dict."""
    if not isinstance(metrics, Mapping):
        hint = ""
        if hasattr(metrics, "history") and isinstance(getattr(metrics, "history"), Mapping):
            hint = (
                " Pass a dict of explicit final or best metrics rather than a "
                "Keras History object."
            )
        raise ValueError(
            f"Expected metrics to be a mapping (dict), got {type(metrics).__name__}.{hint}"
        )

    cleaned: dict[str, Any] = {}
    for key, raw_value in metrics.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"Metric keys must be non-empty strings, got {key!r}.")
        if key == UPDATED_AT_KEY:
            continue
        value = _validate_metric_value(key, raw_value)
        if value is not None:
            cleaned[key] = value

    if not cleaned:
        raise ValueError("No metrics provided to export.")

    return cleaned


def _is_flair_repo_dir(candidate: Path) -> bool:
    """Return True if ``candidate`` is a Flair repository ``.flair`` directory.

    Skips the global user config directory (``~/.flair``) and any unreadable
    parent directories, as well as global-config-only directories containing
    ``config.yaml`` without repository metadata (``repo.json`` or ``HEAD``).
    """
    try:
        if not candidate.is_dir():
            return False
    except OSError:
        return False

    try:
        home_flair = (Path.home() / FLAIR_DIRNAME).resolve()
        if candidate.resolve() == home_flair:
            return False
    except (OSError, RuntimeError):
        pass

    try:
        has_repo_marker = (candidate / "repo.json").is_file() or (candidate / "HEAD").is_file()
        has_global_config = (candidate / "config.yaml").is_file()
        if has_global_config and not has_repo_marker:
            return False
    except OSError:
        return False

    return True


def find_flair_dir(repo_dir: str | Path | None = None) -> Path | None:
    """Locate the .flair directory.

    If ``repo_dir`` is provided, checks ``<repo_dir>/.flair`` directly.
    Otherwise walks upward from the current working directory while skipping
    the global user config directory (``~/.flair``).
    """
    if repo_dir is not None:
        candidate = Path(repo_dir).expanduser().resolve() / FLAIR_DIRNAME
        return candidate if _is_flair_repo_dir(candidate) else None

    current = Path.cwd().resolve()
    for directory in (current, *current.parents):
        candidate = directory / FLAIR_DIRNAME
        if _is_flair_repo_dir(candidate):
            return candidate
    return None


def _read_existing_metrics_strict(target: Path) -> dict[str, Any]:
    try:
        raw = target.read_text(encoding="utf-8")
        data = json.loads(raw)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"Cannot merge into malformed metrics file '{target}': {exc}"
        ) from exc

    if not isinstance(data, dict):
        raise ValueError(
            f"Cannot merge into malformed metrics file '{target}': "
            f"expected a JSON object, got {type(data).__name__}."
        )
    return data


def _write_json_atomic(target: Path, payload: dict[str, Any]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=".metrics.",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp_path = Path(tmp.name)
            json.dump(payload, tmp, indent=2, allow_nan=False)
            tmp.write("\n")
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise


def export_metrics(
    metrics: Mapping[str, Any] | None = None,
    *,
    repo_dir: str | Path | None = None,
    out: str | Path | None = None,
    merge: bool = False,
    strict: bool = False,
    **kwargs: Any,
) -> Path | None:
    """Validate and stage training metrics into ``.flair/metrics.json``.

    Args:
        metrics: Optional mapping of metric names to scalar values.
        repo_dir: Explicit Flair repository root containing ``.flair/``.
        out: Optional explicit output JSON path (bypasses ``.flair/`` lookup).
        merge: If ``False`` (default), replace existing metrics. If ``True``,
            preserve existing keys and fail if existing JSON is malformed.
        strict: If ``True``, raise ``FlairRepoNotFoundError`` when ``.flair/``
            is missing instead of warning and returning ``None``.
        **kwargs: Additional or overriding metric key-value pairs.

    Returns:
        The written ``Path``, or ``None`` if skipped because no ``.flair/``
        directory was found in non-strict mode.
    """
    if metrics is not None and not isinstance(metrics, Mapping):
        # Delegate to validate_metrics so the error message (incl. History hint) stays consistent.
        validate_metrics(metrics)

    combined: dict[str, Any] = {}
    if metrics is not None:
        combined.update(metrics)
    combined.update(kwargs)

    validated = validate_metrics(combined)

    if out is not None:
        target = Path(out).expanduser()
    else:
        flair_dir = find_flair_dir(repo_dir=repo_dir)
        if flair_dir is None:
            location = (
                f"under '{Path(repo_dir).expanduser().resolve()}'"
                if repo_dir is not None
                else f"at or above '{Path.cwd().resolve()}'"
            )
            msg = (
                f"No .flair directory found {location}. "
                "Skipping metric export. Run 'flair init' or pass out= to write a file."
            )
            if strict:
                raise FlairRepoNotFoundError(msg)
            warnings.warn(msg, RuntimeWarning, stacklevel=2)
            return None
        target = flair_dir / METRICS_FILENAME

    if merge and target.exists():
        payload = _read_existing_metrics_strict(target)
        payload.update(validated)
    else:
        payload = dict(validated)

    payload[UPDATED_AT_KEY] = _utc_timestamp()
    _write_json_atomic(target, payload)
    return target
