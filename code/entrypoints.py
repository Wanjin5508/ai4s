"""Official submission entrypoint helpers.

The compressed submission is the code/ directory itself.  The runner should
place official files under code/data and receives the final CSV in code/output.
For local compatibility, this module can also fall back to ../data.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import sys
from typing import Any

import pandas as pd
import yaml


CODE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = "data"
FALLBACK_DATA_ROOT = "../data"
DEFAULT_OUTPUT_ROOT = "output"
POINTS_PER_DAY = 96
TRAIN_FEATURE_FILE = "train/mengxi_boundary_anon_filtered.csv"


def _parse_args(description: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--config",
        default="configs/config.yaml",
        help="Base YAML config path, relative to code/ by default.",
    )
    parser.add_argument(
        "--data-root",
        default=None,
        help="Competition data root. Defaults to data/, with ../data fallback.",
    )
    parser.add_argument(
        "--output-root",
        default=DEFAULT_OUTPUT_ROOT,
        help="Final output directory. Defaults to output/.",
    )
    parser.add_argument(
        "--skip-final-copy",
        action="store_true",
        help="Keep results only in code/artifacts/submissions.",
    )
    return parser.parse_args()


def _path_for_config(path_text: str, default_text: str, original_cwd: Path) -> str:
    """Preserve official relative defaults; resolve custom paths for robustness."""
    if path_text == default_text:
        return default_text
    path = Path(path_text)
    if path.is_absolute():
        return str(path)
    return str((original_cwd / path).resolve())


def _detect_default_data_root() -> str:
    """Prefer code/data, but support older local layout with ../data."""
    local_file = CODE_DIR / DEFAULT_DATA_ROOT / TRAIN_FEATURE_FILE
    fallback_file = CODE_DIR / FALLBACK_DATA_ROOT / TRAIN_FEATURE_FILE
    if local_file.exists() or not fallback_file.exists():
        return DEFAULT_DATA_ROOT
    return FALLBACK_DATA_ROOT


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _write_runtime_config(base_config_path: Path, data_root: str) -> Path:
    """Write a runtime config with official data paths and local artifact paths."""
    config = _load_yaml(base_config_path)
    config.setdefault("paths", {})
    config["paths"].update(
        {
            "train_features_path": f"{data_root}/train/mengxi_boundary_anon_filtered.csv",
            "train_labels_path": f"{data_root}/train/mengxi_node_price_selected.csv",
            "test_features_path": f"{data_root}/test/test_in_feature_ori.csv",
            "output_dir": "artifacts",
            "model_dir": "artifacts/models",
            "prediction_dir": "artifacts/predictions",
            "report_dir": "artifacts/reports",
            "backtest_dir": "artifacts/backtests",
            "submission_dir": "artifacts/submissions",
        }
    )
    config.setdefault("weather", {})
    config["weather"]["nc_dir"] = f"{data_root}/all_nc"

    runtime_dir = CODE_DIR / "artifacts" / "runtime"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    runtime_config_path = runtime_dir / "config_runtime.yaml"
    with runtime_config_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, allow_unicode=True, sort_keys=False)
    return runtime_config_path


def _validate_submission(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Submission file was not generated: {path}")

    df = pd.read_csv(path)
    expected_cols = ["times", "实时价格", "power"]
    if list(df.columns) != expected_cols:
        raise ValueError(f"output.csv columns must be {expected_cols}, got {list(df.columns)}")
    if len(df) == 0 or len(df) % POINTS_PER_DAY != 0:
        raise ValueError(f"output.csv row count must be a positive multiple of {POINTS_PER_DAY}, got {len(df)}")

    parsed_times = pd.to_datetime(df["times"], errors="coerce")
    if parsed_times.isna().any():
        raise ValueError("output.csv contains invalid timestamps in the times column")
    if not parsed_times.is_monotonic_increasing:
        raise ValueError("output.csv times column must be sorted in ascending order")
    if df[["实时价格", "power"]].isna().any().any():
        raise ValueError("output.csv contains missing values in 实时价格 or power")


def run_pipeline_entry(description: str) -> Path | None:
    """Run the full train-plus-inference pipeline and export official output.csv."""
    args = _parse_args(description)
    original_cwd = Path.cwd()
    os.chdir(CODE_DIR)
    sys.path.insert(0, str(CODE_DIR))

    data_root_arg = args.data_root or _detect_default_data_root()
    data_root = _path_for_config(data_root_arg, DEFAULT_DATA_ROOT, original_cwd)
    output_root = Path(_path_for_config(args.output_root, DEFAULT_OUTPUT_ROOT, original_cwd))
    base_config_path = Path(args.config)
    if not base_config_path.is_absolute():
        base_config_path = CODE_DIR / base_config_path

    runtime_config_path = _write_runtime_config(base_config_path, data_root)

    import run_pipeline

    run_pipeline.CONFIG_PATH = runtime_config_path
    run_pipeline.main()

    internal_output = CODE_DIR / "artifacts" / "submissions" / "output.csv"
    _validate_submission(internal_output)

    if args.skip_final_copy:
        return internal_output

    output_root.mkdir(parents=True, exist_ok=True)
    final_output = output_root / "output.csv"
    shutil.copy2(internal_output, final_output)
    _validate_submission(final_output)
    print(f"[submission] final output saved to {final_output}")
    return final_output
