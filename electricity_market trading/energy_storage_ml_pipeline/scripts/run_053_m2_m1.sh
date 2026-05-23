#!/usr/bin/env bash
set -euo pipefail

# 053 / M2 + M1 experiment.
# This script intentionally uses the normal pipeline entrypoint, but first
# verifies the active config so an expensive cloud run is not launched with the
# wrong feature switches.

python - <<'PY'
from pathlib import Path
import yaml

config_path = Path("configs/config.yaml")
cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))

market = cfg["feature_engineering"]["market_derived_features"]
checks = {
    "market_derived_features.enabled": market["enabled"],
    "supply_regime.enabled": market["supply_regime"]["enabled"],
    "ramp_pressure.enabled": market["ramp_pressure"]["enabled"],
    "weather_forecast_deviation.enabled": not market["weather_forecast_deviation"]["enabled"],
}

failed = [name for name, ok in checks.items() if not ok]
if failed:
    raise SystemExit(f"053 config check failed: {failed}")

print("053 config check passed: M2 ramp + M1 supply regime enabled; M3 disabled.")
PY

python run_pipeline.py
