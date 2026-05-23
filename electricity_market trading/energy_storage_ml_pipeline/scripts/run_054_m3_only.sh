#!/usr/bin/env bash
set -euo pipefail

# 054 / M3-only experiment.
# Run the normal pipeline after verifying that only weather-vs-forecast
# deviation features are enabled among market-derived feature modules.

python - <<'PY'
from pathlib import Path
import yaml

from src.energy_pipeline.config import load_config
from src.energy_pipeline.data.feature_engineering import FeatureEngineer

expected = {
    "wind_weather_proxy_minus_wind_forecast",
    "wind_weather_proxy_ratio_to_wind_forecast",
    "pv_ghi_proxy_minus_pv_forecast",
    "pv_ghi_proxy_ratio_to_pv_forecast",
    "renewable_weather_proxy_minus_forecast",
    "renewable_weather_proxy_ratio_to_forecast",
    "renewable_weather_proxy_daily_z",
}

config_path = Path("configs/config.yaml")
raw_cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
market = raw_cfg["feature_engineering"]["market_derived_features"]

checks = {
    "market_derived_features.enabled": market["enabled"],
    "supply_regime.disabled": not market["supply_regime"]["enabled"],
    "ramp_pressure.disabled": not market["ramp_pressure"]["enabled"],
    "weather_forecast_deviation.enabled": market["weather_forecast_deviation"]["enabled"],
}
failed = [name for name, ok in checks.items() if not ok]
if failed:
    raise SystemExit(f"054 config check failed: {failed}")

config = load_config(config_path)
features = set(FeatureEngineer(config).get_model_features())
missing = sorted(expected - features)
if missing:
    raise SystemExit(f"054 feature check failed, missing M3 features: {missing}")

print("054 config check passed: M3-only weather-vs-forecast deviation features enabled.")
PY

python run_pipeline.py
