"""Lightweight CLI entrypoint for flair-export (no manual metric flags)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence
import warnings

from . import __version__
from .core import FlairRepoNotFoundError, export_metrics

DEFAULT_INPUT_FILE = "metrics.json"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="flair-export",
        description=(
            "Export a metrics JSON file (default: ./metrics.json) into "
            ".flair/metrics.json. Replaces existing staged metrics by default."
        ),
    )
    parser.add_argument(
        "file",
        nargs="?",
        default=DEFAULT_INPUT_FILE,
        help="Path to metrics JSON file, or '-' to read from stdin (default: ./metrics.json).",
    )
    parser.add_argument(
        "--merge",
        action="store_true",
        help="Merge with existing staged metrics instead of replacing them.",
    )
    parser.add_argument(
        "--repo-dir",
        default=None,
        help="Path to the Flair repository root containing .flair/.",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Write validated metrics to an explicit JSON file instead of .flair/metrics.json.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero if no .flair/ directory is found.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    return parser


def _load_input_json(source: str) -> dict:
    if source == "-":
        raw = sys.stdin.read()
        label = "<stdin>"
    else:
        path = Path(source)
        if not path.is_file():
            raise FileNotFoundError(f"Metrics file not found: {path}")
        raw = path.read_text(encoding="utf-8")
        label = str(path)

    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {label}: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError(
            f"Expected a JSON object in {label}, got {type(data).__name__}."
        )
    return data


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        data = _load_input_json(args.file)
    except (FileNotFoundError, OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)
            target = export_metrics(
                data,
                repo_dir=args.repo_dir,
                out=args.out,
                merge=args.merge,
                strict=args.strict,
            )
    except (FlairRepoNotFoundError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    for warning in caught:
        print(f"Warning: {warning.message}", file=sys.stderr)

    if target is None:
        return 0

    mode = "merged into" if args.merge else "exported to"
    print(f"Metrics {mode} {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
