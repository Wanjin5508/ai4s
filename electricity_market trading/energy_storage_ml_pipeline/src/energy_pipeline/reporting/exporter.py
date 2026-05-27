"""
实验结果导出模块。

职责：
- 导出模型评估指标、验证集预测、阈值搜索和收益导向选模结果；
- 导出 price-only / window-rerank / hybrid-residual 对照提交；
- 保证最终 output.csv 始终符合竞赛提交格式：times、实时价格、power。
- 在 outputs/submissions 下按实验序号和时间戳创建归档目录，保存本次实验的
  配置快照、Markdown 日志、策略 CSV 和本次 reports，便于提交后复盘。
"""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path
import hashlib
import json
import re
import shutil
from typing import TYPE_CHECKING, Any

import pandas as pd
import yaml

from ..utils.config_utils import get_config, namespace_to_dict
if TYPE_CHECKING:
    from ..optimization.backtester import BacktestResult
    from ..training.evaluator import EvaluationResult


class ExperimentExporter:
    def __init__(self, config):
        self.config = config
        self.output_dir = Path(config.paths.output_dir)
        self.prediction_dir = Path(config.paths.prediction_dir)
        self.report_dir = Path(config.paths.report_dir)
        self.backtest_dir = Path(config.paths.backtest_dir)
        self.submission_dir = Path(config.paths.submission_dir)
        self.model_dir = Path(config.paths.model_dir)
        self.experiment_dir = self._create_submission_experiment_dir()
        self.experiment_log_path = self.experiment_dir / "experiment_log.md"

        for path in [
            self.output_dir,
            self.prediction_dir,
            self.report_dir,
            self.backtest_dir,
            self.submission_dir,
            self.model_dir,
            self.experiment_dir,
        ]:
            path.mkdir(parents=True, exist_ok=True)

        self._export_config_snapshot()
        self._init_experiment_log()

    def export_evaluation(self, result: EvaluationResult) -> None:
        self.export_dataframe(result.metrics_frame, "reports", "model_metrics.csv")
        for evaluation in result.evaluations:
            safe_name = evaluation.model_name.replace("/", "_")
            self.export_dataframe(
                evaluation.prediction_frame,
                "predictions",
                f"{safe_name}_valid_predictions.csv",
            )
        self.export_json({"best_model_name": result.best_model_name}, "reports", "best_model.json")

    def export_backtest(self, result: BacktestResult) -> None:
        self.export_dataframe(result.detail_frame, "backtests", "backtest_detail.csv")
        summary = {
            "total_profit": result.total_profit,
            "total_charged_mwh": result.total_charged_mwh,
            "total_discharged_mwh": result.total_discharged_mwh,
            "final_soc_mwh": result.final_soc_mwh,
        }
        self.export_json(summary, "backtests", "backtest_summary.json")

    def export_threshold_search(self, threshold_result) -> None:
        self.export_dataframe(threshold_result, "reports", "threshold_search.csv")

    def export_best_threshold(self, best_threshold: float) -> None:
        self.export_json({"best_threshold": float(best_threshold)}, "reports", "best_threshold.json")

    def export_price_prediction_for_submission(self, prediction_df, filename: str = "sklearn_baseline_output.csv") -> None:
        self.export_dataframe(prediction_df, "predictions", filename)

    def export_power_submission(self, submission_df, filename: str = "output.csv") -> None:
        """导出充放电策略文件。

        输出格式固定为：
        - times / config.data.datetime_col
        - 实时价格：模型预测出来的实时价格
        - power：充放电功率，负数表示充电，正数表示放电

        导出位置：
        1. 兼容旧流程：`outputs/submissions/<filename>`；
        2. 实验归档：`outputs/submissions/experiment_XXX_YYYYmmdd_HHMMSS/<filename>`。

        第二个位置用于复盘：同一个实验目录里会同时保存配置快照和 Markdown 日志。
        """
        required_cols = [self.config.data.datetime_col, "实时价格", "power"]
        missing_cols = [col for col in required_cols if col not in submission_df.columns]
        if missing_cols:
            raise KeyError(f"提交结果缺少必要列: {missing_cols}")
        output = submission_df[required_cols].copy()
        legacy_path = self.submission_dir / filename
        archive_path = self.experiment_dir / filename
        output.to_csv(legacy_path, index=False)
        output.to_csv(archive_path, index=False)
        self._append_experiment_log(
            f"- 导出策略文件 `{filename}`: rows={len(output)}, "
            f"legacy=`{legacy_path}`, archive=`{archive_path}`"
        )
        self._export_submission_duplicate_report(output, filename)

    def export_dataframe(self, df: pd.DataFrame, subdir: str, filename: str) -> None:
        directory = self._resolve_dir(subdir)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / filename
        df.to_csv(path, index=False, encoding="utf-8-sig")
        self._archive_auxiliary_file(subdir, filename, path)

    def export_json(self, obj: dict[str, Any], subdir: str, filename: str) -> None:
        directory = self._resolve_dir(subdir)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / filename
        with path.open("w", encoding="utf-8") as f:
            json.dump(self._jsonable(obj), f, ensure_ascii=False, indent=2)
        self._archive_auxiliary_file(subdir, filename, path)

    def _resolve_dir(self, subdir: str) -> Path:
        mapping = {
            "outputs": self.output_dir,
            "predictions": self.prediction_dir,
            "reports": self.report_dir,
            "backtests": self.backtest_dir,
            "submissions": self.submission_dir,
            "models": self.model_dir,
        }
        return mapping.get(subdir, self.output_dir / subdir)

    def _create_submission_experiment_dir(self) -> Path:
        """创建本次实验的 submission 归档目录。

        目录名格式：
        `experiment_001_20260519_142501`

        其中序号来自当前 `outputs/submissions` 下已有 experiment_* 最大编号加一，
        时间戳来自运行时刻。这样可以同时满足：
        - 人眼按实验次数排序；
        - 多次运行不会覆盖；
        - 复盘时能快速定位某次 output.csv 对应的配置。
        """
        self.submission_dir.mkdir(parents=True, exist_ok=True)
        existing_ids = []
        pattern = re.compile(r"^experiment_(\d+)_")
        for path in self.submission_dir.iterdir():
            if not path.is_dir():
                continue
            match = pattern.match(path.name)
            if match:
                existing_ids.append(int(match.group(1)))
        trial_id = max(existing_ids, default=0) + 1
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        while True:
            experiment_dir = self.submission_dir / f"experiment_{trial_id:03d}_{timestamp}"
            if not experiment_dir.exists():
                return experiment_dir
            trial_id += 1

    def _export_config_snapshot(self) -> None:
        """保存本次实验使用的配置。

        优先复制 `configs/config.yaml`，确保注释也保留下来；如果运行目录变化导致
        找不到该文件，则退化为把当前 config namespace dump 成 yaml。
        """
        target = self.experiment_dir / "config.yaml"
        config_path = Path("configs/config.yaml")
        if config_path.exists():
            shutil.copy2(config_path, target)
            return
        with target.open("w", encoding="utf-8") as f:
            yaml.safe_dump(namespace_to_dict(self.config), f, allow_unicode=True, sort_keys=False)

    def _init_experiment_log(self) -> None:
        algorithm = get_config(self.config, "profit_pipeline.algorithm", "unknown")
        final_mode = get_config(self.config, "profit_pipeline.final_mode", "unknown")
        weather_enabled = get_config(self.config, "weather.enabled", False)
        risk_enabled = get_config(self.config, "risk_control.enabled", False)
        daily_decision_enabled = get_config(self.config, "daily_decision.enabled", False)
        window_decision_enabled = get_config(self.config, "window_decision.enabled", False)
        window_utility_enabled = get_config(self.config, "window_utility.enabled", False)
        window_quantile_enabled = get_config(self.config, "window_quantile.enabled", False)
        window_template_enabled = get_config(self.config, "window_template.enabled", False)
        holiday_template_enabled = get_config(self.config, "holiday_template_strategy.enabled", False)
        global_similar_day_enabled = get_config(self.config, "global_similar_day.enabled", False)
        lines = [
            "# Experiment Log",
            "",
            f"- 实验目录: `{self.experiment_dir}`",
            f"- 创建时间: `{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}`",
            f"- algorithm: `{algorithm}`",
            f"- final_mode: `{final_mode}`",
            f"- weather.enabled: `{weather_enabled}`",
            f"- risk_control.enabled: `{risk_enabled}`",
            f"- daily_decision.enabled: `{daily_decision_enabled}`",
            f"- window_decision.enabled: `{window_decision_enabled}`",
            f"- window_utility.enabled: `{window_utility_enabled}`",
            f"- window_quantile.enabled: `{window_quantile_enabled}`",
            f"- window_template.enabled: `{window_template_enabled}`",
            f"- holiday_template_strategy.enabled: `{holiday_template_enabled}`",
            f"- global_similar_day.enabled: `{global_similar_day_enabled}`",
            f"- 配置快照: `config.yaml`",
            "",
            "## 导出文件",
            "",
        ]
        self.experiment_log_path.write_text("\n".join(lines), encoding="utf-8")

    def _append_experiment_log(self, line: str) -> None:
        with self.experiment_log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    def _export_submission_duplicate_report(self, output: pd.DataFrame, filename: str) -> None:
        """检查当前提交文件是否与历史提交重复或高度相似。

        竞赛提交的真实得分只由 `power` 和隐藏真实价格决定；`实时价格` 主要用于
        复盘。因此本报告同时给出：
        - exact_duplicate: times / 实时价格 / power 三列完全一致；
        - power_duplicate: times / power 完全一致，即使预测价格不同，通常也不值得重复提交；
        - power_diff_rows / price_mae: 近似重复程度。

        报告只提示，不阻止导出，避免影响复现实验或手动提交策略。
        """
        history_files = self._iter_historical_submission_files(current_filename=filename)
        if not history_files:
            return

        current = self._normalize_submission_frame(output)
        current_full_hash = self._hash_submission_frame(current, ["times", "实时价格", "power"])
        current_power_hash = self._hash_submission_frame(current, ["times", "power"])

        records = []
        for path in history_files:
            try:
                previous = pd.read_csv(path)
                previous = self._normalize_submission_frame(previous)
            except Exception:
                continue

            if len(previous) == 0:
                continue

            previous_full_hash = self._hash_submission_frame(previous, ["times", "实时价格", "power"])
            previous_power_hash = self._hash_submission_frame(previous, ["times", "power"])
            exact_duplicate = current_full_hash == previous_full_hash
            power_duplicate = current_power_hash == previous_power_hash

            merged = current.merge(
                previous,
                on="times",
                how="inner",
                suffixes=("_current", "_previous"),
            )
            if len(merged) == 0:
                continue

            power_diff_rows = int((merged["power_current"] != merged["power_previous"]).sum())
            price_mae = float(
                (merged["实时价格_current"] - merged["实时价格_previous"]).abs().mean()
            )
            same_power_ratio = float(1.0 - power_diff_rows / max(len(current), 1))
            relation = self._duplicate_relation(exact_duplicate, power_duplicate, power_diff_rows)

            records.append(
                {
                    "current_filename": filename,
                    "history_path": str(path),
                    "relation": relation,
                    "exact_duplicate": bool(exact_duplicate),
                    "power_duplicate": bool(power_duplicate),
                    "rows_current": int(len(current)),
                    "rows_history": int(len(previous)),
                    "rows_matched_on_times": int(len(merged)),
                    "power_diff_rows": power_diff_rows,
                    "same_power_ratio": same_power_ratio,
                    "price_mae": price_mae,
                }
            )

        if not records:
            return

        report = pd.DataFrame(records).sort_values(
            ["power_diff_rows", "price_mae", "history_path"],
            ascending=[True, True, True],
        )
        report_name = f"submission_duplicate_check_{Path(filename).stem}.csv"
        self.export_dataframe(report, "reports", report_name)

        best = report.iloc[0]
        if bool(best["exact_duplicate"]):
            message = f"exact duplicate with `{best['history_path']}`"
        elif bool(best["power_duplicate"]):
            message = f"power duplicate with `{best['history_path']}`"
        else:
            message = (
                f"closest `{best['history_path']}`, "
                f"power_diff_rows={int(best['power_diff_rows'])}, "
                f"price_mae={float(best['price_mae']):.6f}"
            )
        self._append_experiment_log(f"- duplicate check `{filename}`: {message}")

    def _iter_historical_submission_files(self, current_filename: str) -> list[Path]:
        """列出历史提交 CSV，排除当前 experiment 目录和刚写出的 legacy 文件。

        只扫描 `output*.csv`。实验归档目录里还会保存 reports/predictions 等辅助 CSV，
        其中 window candidates 可能很大；把它们纳入去重检查既无业务意义，也会让
        duplicate report 变得臃肿。
        """
        files: list[Path] = []
        if not self.submission_dir.exists():
            return files

        submission_pattern = re.compile(r"^output.*\.csv$")
        for path in self.submission_dir.rglob("*.csv"):
            if not path.is_file():
                continue
            if not submission_pattern.match(path.name):
                continue
            if self.experiment_dir in path.parents:
                continue
            if path.parent == self.submission_dir and path.name == current_filename:
                # export_power_submission 已经覆盖了 legacy 文件，不能把它当历史重复项。
                continue
            files.append(path)
        return sorted(files)

    def _normalize_submission_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        datetime_col = self.config.data.datetime_col
        required_cols = [datetime_col, "实时价格", "power"]
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise KeyError(f"提交文件缺少必要列: {missing_cols}")

        output = df[required_cols].copy()
        output[datetime_col] = pd.to_datetime(output[datetime_col]).dt.strftime("%Y-%m-%d %H:%M:%S")
        output["实时价格"] = pd.to_numeric(output["实时价格"], errors="coerce").round(10)
        output["power"] = pd.to_numeric(output["power"], errors="coerce").fillna(0).astype(int)
        output = output.rename(columns={datetime_col: "times"})
        output = output.sort_values("times").reset_index(drop=True)
        return output

    @staticmethod
    def _hash_submission_frame(df: pd.DataFrame, cols: list[str]) -> str:
        payload = df[cols].to_csv(index=False, lineterminator="\n")
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @staticmethod
    def _duplicate_relation(exact_duplicate: bool, power_duplicate: bool, power_diff_rows: int) -> str:
        if exact_duplicate:
            return "exact_duplicate"
        if power_duplicate:
            return "power_duplicate"
        if power_diff_rows <= 20:
            return "near_duplicate"
        if power_diff_rows <= 200:
            return "related_variant"
        return "different"

    def _archive_auxiliary_file(self, subdir: str, filename: str, source_path: Path) -> None:
        """把本次实验的辅助产物同步归档到 experiment 目录。

        之前只有 `output*.csv` 会进入 `outputs/submissions/experiment_*`，而
        `outputs/reports` 会被下一次运行覆盖。这样复盘线上分数时，无法确认当次
        price model、window rerank、hybrid final mode 到底是如何被选出来的。

        当前只归档 reports/backtests/predictions 这类轻量文本产物；模型文件不复制，
        避免一次实验产生过大的 submission 目录。
        """
        if subdir not in {"reports", "backtests", "predictions"}:
            return
        archive_dir = self.experiment_dir / subdir
        archive_dir.mkdir(parents=True, exist_ok=True)
        archive_path = archive_dir / filename
        shutil.copy2(source_path, archive_path)
        self._append_experiment_log(f"- 归档 `{subdir}/{filename}`: archive=`{archive_path}`")

    def _jsonable(self, obj: Any) -> Any:
        if is_dataclass(obj):
            return self._jsonable(asdict(obj))
        if isinstance(obj, dict):
            return {str(k): self._jsonable(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [self._jsonable(v) for v in obj]
        if hasattr(obj, "item"):
            return obj.item()
        return obj
