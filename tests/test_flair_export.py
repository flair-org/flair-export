"""Tests for flair-export core API and ultra-lightweight CLI."""

from __future__ import annotations

import io
import json
import math
from pathlib import Path
import pytest

from flair_export import FlairRepoNotFoundError, __version__, export_metrics
from flair_export.cli import main as cli_main


# ---------------------------------------------------------------------------
# Helpers simulating framework scalars without importing ML libraries
# ---------------------------------------------------------------------------


class _FakeTorchScalar:
    def __init__(self, value):
        self._value = value

    def item(self):
        return self._value


class _FakeNumpyScalar:
    def __init__(self, value):
        self._value = value

    def item(self):
        return self._value


class _FakeTensorFlowScalar:
    """Simulates a 0-D tf.Tensor, which exposes .numpy() rather than .item()."""

    def __init__(self, value):
        self._value = value

    def numpy(self):
        return _FakeNumpyScalar(self._value)


class _FakeKerasHistory:
    def __init__(self, history):
        self.history = history


def _make_repo(tmp_path: Path) -> Path:
    (tmp_path / ".flair").mkdir(parents=True, exist_ok=True)
    return tmp_path


# ---------------------------------------------------------------------------
# Replace vs. merge semantics
# ---------------------------------------------------------------------------


def test_replace_is_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    repo = _make_repo(tmp_path)
    monkeypatch.chdir(repo)

    p1 = export_metrics({"accuracy": 0.80, "precision": 0.78, "recall": 0.75, "auc": 0.81})
    assert p1 == repo / ".flair" / "metrics.json"
    first = json.loads(p1.read_text(encoding="utf-8"))
    assert first["accuracy"] == 0.80
    assert first["auc"] == 0.81
    assert first["updatedAt"].endswith("Z")

    # Model B only reports accuracy and precision -> old recall and auc must NOT remain.
    p2 = export_metrics({"accuracy": 0.92, "precision": 0.91})
    assert p2 == repo / ".flair" / "metrics.json"
    second = json.loads(p2.read_text(encoding="utf-8"))
    assert second["accuracy"] == 0.92
    assert second["precision"] == 0.91
    assert "recall" not in second
    assert "auc" not in second
    assert second["updatedAt"].endswith("Z")


def test_explicit_merge_preserves_existing_keys(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    repo = _make_repo(tmp_path)
    monkeypatch.chdir(repo)

    export_metrics(accuracy=0.80, auc=0.81)
    export_metrics(accuracy=0.92, notes="tuned", merge=True)

    data = json.loads((repo / ".flair" / "metrics.json").read_text(encoding="utf-8"))
    assert data["accuracy"] == 0.92
    assert data["auc"] == 0.81
    assert data["notes"] == "tuned"
    assert data["updatedAt"].endswith("Z")


def test_merge_rejects_malformed_existing_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    repo = _make_repo(tmp_path)
    monkeypatch.chdir(repo)
    metrics_file = repo / ".flair" / "metrics.json"
    metrics_file.write_text("{not valid json", encoding="utf-8")

    with pytest.raises(ValueError, match="malformed metrics file"):
        export_metrics(accuracy=0.9, merge=True)


def test_merge_rejects_non_object_existing_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    repo = _make_repo(tmp_path)
    monkeypatch.chdir(repo)
    metrics_file = repo / ".flair" / "metrics.json"
    metrics_file.write_text("[1, 2, 3]", encoding="utf-8")

    with pytest.raises(ValueError, match="expected a JSON object"):
        export_metrics(accuracy=0.9, merge=True)


def test_replace_overwrites_malformed_existing_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    repo = _make_repo(tmp_path)
    monkeypatch.chdir(repo)
    metrics_file = repo / ".flair" / "metrics.json"
    metrics_file.write_text("{corrupt", encoding="utf-8")

    export_metrics(accuracy=0.95)
    data = json.loads(metrics_file.read_text(encoding="utf-8"))
    assert data["accuracy"] == 0.95


# ---------------------------------------------------------------------------
# Workspace discovery, missing .flair/, and --out
# ---------------------------------------------------------------------------


def test_walks_upward_from_subdirectory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    repo = _make_repo(tmp_path)
    subdir = repo / "scripts" / "training"
    subdir.mkdir(parents=True)
    monkeypatch.chdir(subdir)

    target = export_metrics(accuracy=0.91)
    assert target == repo / ".flair" / "metrics.json"
    assert target.exists()


def test_explicit_repo_dir_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    repo = _make_repo(tmp_path / "my_repo")
    other = tmp_path / "elsewhere"
    other.mkdir()
    monkeypatch.chdir(other)

    target = export_metrics({"accuracy": 0.88}, repo_dir=repo)
    assert target == repo / ".flair" / "metrics.json"


def test_missing_repo_warns_non_fatally_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.chdir(tmp_path)

    with pytest.warns(RuntimeWarning, match="No .flair directory found"):
        result = export_metrics(accuracy=0.9)

    assert result is None
    assert not (tmp_path / "metrics.json").exists()


def test_skips_global_home_flair_config_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    fake_home = tmp_path / "home"
    (fake_home / ".flair").mkdir(parents=True)
    (fake_home / ".flair" / "config.yaml").write_text("api_base_url: http://localhost\n", encoding="utf-8")
    project = fake_home / "projects" / "exp1"
    project.mkdir(parents=True)

    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))
    monkeypatch.chdir(project)

    with pytest.warns(RuntimeWarning, match="No .flair directory found"):
        result = export_metrics(accuracy=0.9)

    assert result is None
    assert not (fake_home / ".flair" / "metrics.json").exists()


def test_missing_repo_raises_in_strict_mode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)

    with pytest.raises(FlairRepoNotFoundError, match="No .flair directory found"):
        export_metrics(accuracy=0.9, strict=True)


def test_explicit_out_writes_without_flair_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    out_file = tmp_path / "nested" / "out_metrics.json"

    result = export_metrics({"accuracy": 0.93, "epoch": 5}, out=out_file)
    assert result == out_file
    data = json.loads(out_file.read_text(encoding="utf-8"))
    assert data["accuracy"] == 0.93
    assert data["epoch"] == 5
    assert data["updatedAt"].endswith("Z")


# ---------------------------------------------------------------------------
# Framework scalar duck-typing & validation rules
# ---------------------------------------------------------------------------


def test_unwraps_pytorch_tensorflow_and_numpy_scalars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    repo = _make_repo(tmp_path)
    monkeypatch.chdir(repo)

    export_metrics(
        {
            "accuracy": _FakeTorchScalar(0.945),
            "val_loss": _FakeTensorFlowScalar(0.152),
            "train_loss": _FakeNumpyScalar(-0.42),  # negative loss allowed
            "epoch": _FakeNumpyScalar(10),
            "num_examples": _FakeTorchScalar(1024),
        }
    )

    data = json.loads((repo / ".flair" / "metrics.json").read_text(encoding="utf-8"))
    assert data["accuracy"] == 0.945
    assert data["val_loss"] == 0.152
    assert data["train_loss"] == -0.42
    assert data["epoch"] == 10
    assert data["num_examples"] == 1024


def test_allows_percentage_accuracy_and_custom_scalars_and_skips_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    repo = _make_repo(tmp_path)
    monkeypatch.chdir(repo)

    export_metrics(
        {
            "accuracy": 94.5,
            "validation_loss": 0.31,  # preserved verbatim (no silent aliasing)
            "perplexity": 12.4,
            "converged": True,
            "tag": "exp-a",
            "ignored": None,
            "updatedAt": "1999-01-01T00:00:00Z",  # overwritten with current UTC
        },
        accuracy=95.0,  # kwargs override dict
    )

    data = json.loads((repo / ".flair" / "metrics.json").read_text(encoding="utf-8"))
    assert data["accuracy"] == 95.0
    assert data["validation_loss"] == 0.31
    assert "val_loss" not in data
    assert data["perplexity"] == 12.4
    assert data["converged"] is True
    assert data["tag"] == "exp-a"
    assert "ignored" not in data
    assert data["updatedAt"] != "1999-01-01T00:00:00Z"


def test_rejects_keras_history_with_helpful_message(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    repo = _make_repo(tmp_path)
    monkeypatch.chdir(repo)
    history = _FakeKerasHistory({"loss": [0.9, 0.3], "accuracy": [0.5, 0.9]})

    with pytest.raises(ValueError, match="Keras History"):
        export_metrics(history)


@pytest.mark.parametrize(
    "bad_metrics,match",
    [
        ({}, "No metrics provided"),
        ({"only_none": None}, "No metrics provided"),
        ({"updatedAt": "2026-01-01T00:00:00Z"}, "No metrics provided"),
        ({"epoch": -1}, "non-negative integer"),
        ({"epoch": 1.5}, "non-negative integer"),
        ({"epoch": True}, "non-negative integer"),
        ({"num_examples": 0}, "positive integer"),
        ({"samples": -5}, "positive integer"),
        ({"samples": True}, "positive integer"),
        ({"learning_rate": -0.001}, "non-negative number"),
        ({"learning_rate": True}, "non-negative number"),
        ({"accuracy": math.nan}, "finite number"),
        ({"val_loss": math.inf}, "finite number"),
        ({"accuracy": "0.9"}, "finite number"),
        ({"accuracy": True}, "finite number"),
        ({"notes": 123}, "string"),
        ({"custom_nan": math.nan}, "finite"),
        ({"nested": {"a": 1}}, "flat JSON scalar"),
        ({"arr": [1, 2, 3]}, "flat JSON scalar"),
        ({"   ": 1.0}, "non-empty strings"),
    ],
)
def test_validation_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_metrics: dict, match: str
):
    repo = _make_repo(tmp_path)
    monkeypatch.chdir(repo)

    with pytest.raises(ValueError, match=match):
        export_metrics(bad_metrics)


def test_atomic_write_leaves_no_temp_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    repo = _make_repo(tmp_path)
    monkeypatch.chdir(repo)

    export_metrics(accuracy=0.9)
    entries = sorted(p.name for p in (repo / ".flair").iterdir())
    assert entries == ["metrics.json"]


# ---------------------------------------------------------------------------
# Ultra-lightweight CLI tests
# ---------------------------------------------------------------------------


def test_cli_defaults_to_metrics_json_and_replaces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    repo = _make_repo(tmp_path)
    monkeypatch.chdir(repo)

    (repo / "metrics.json").write_text(
        json.dumps({"accuracy": 0.85, "auc": 0.88}), encoding="utf-8"
    )
    assert cli_main([]) == 0
    out = capsys.readouterr().out
    assert "exported to" in out

    # Replace on second bare invocation
    (repo / "metrics.json").write_text(json.dumps({"accuracy": 0.93}), encoding="utf-8")
    assert cli_main([]) == 0
    data = json.loads((repo / ".flair" / "metrics.json").read_text(encoding="utf-8"))
    assert data["accuracy"] == 0.93
    assert "auc" not in data


def test_cli_merge_flag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    repo = _make_repo(tmp_path)
    monkeypatch.chdir(repo)

    (repo / "metrics.json").write_text(
        json.dumps({"accuracy": 0.85, "auc": 0.88}), encoding="utf-8"
    )
    assert cli_main([]) == 0

    (repo / "metrics.json").write_text(json.dumps({"accuracy": 0.93}), encoding="utf-8")
    assert cli_main(["--merge"]) == 0

    data = json.loads((repo / ".flair" / "metrics.json").read_text(encoding="utf-8"))
    assert data["accuracy"] == 0.93
    assert data["auc"] == 0.88


def test_cli_reads_stdin_and_explicit_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    repo = _make_repo(tmp_path)
    monkeypatch.chdir(repo)

    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps({"f1": 0.91})))
    assert cli_main(["-"]) == 0
    assert json.loads((repo / ".flair" / "metrics.json").read_text(encoding="utf-8"))["f1"] == 0.91

    custom = tmp_path / "eval.json"
    custom.write_text(json.dumps({"precision": 0.97}), encoding="utf-8")
    assert cli_main([str(custom)]) == 0
    data = json.loads((repo / ".flair" / "metrics.json").read_text(encoding="utf-8"))
    assert data["precision"] == 0.97
    assert "f1" not in data


def test_cli_has_no_manual_metric_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    repo = _make_repo(tmp_path)
    monkeypatch.chdir(repo)

    with pytest.raises(SystemExit) as exc:
        cli_main(["--accuracy", "0.95"])
    assert exc.value.code == 2


def test_cli_missing_repo_warn_vs_strict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "metrics.json").write_text(json.dumps({"accuracy": 0.9}), encoding="utf-8")

    assert cli_main([]) == 0
    err = capsys.readouterr().err
    assert "Warning:" in err

    assert cli_main(["--strict"]) == 1
    err = capsys.readouterr().err
    assert "Error:" in err


def test_cli_missing_input_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    repo = _make_repo(tmp_path)
    monkeypatch.chdir(repo)

    assert cli_main([]) == 1
    assert "Metrics file not found" in capsys.readouterr().err


def test_version_exposed():
    assert isinstance(__version__, str) and __version__
