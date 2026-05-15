from pathlib import Path
import pandas as pd

datetime_col = "times"

train_feat = pd.read_csv("/Users/wanjinli/code/ai4s/electricity_market trading/energy_storage_ml_pipeline/data/raw/train/mengxi_boundary_anon_filtered.csv")
test_feat = pd.read_csv("/Users/wanjinli/code/ai4s/electricity_market trading/energy_storage_ml_pipeline/data/raw/test/test_in_feature_ori.csv")

slot_df = pd.read_parquet("data/processed/nwp/nwp_slot_features.parquet")
day_df = pd.read_parquet("data/processed/nwp/nwp_day_features.parquet")

train_feat[datetime_col] = pd.to_datetime(train_feat[datetime_col])
test_feat[datetime_col] = pd.to_datetime(test_feat[datetime_col])
slot_df["date"] = pd.to_datetime(slot_df["date"]).dt.date

train_dates = set(train_feat[datetime_col].dt.date.unique())
test_dates = set(test_feat[datetime_col].dt.date.unique())
nwp_dates = set(slot_df["date"].unique())

print("train 日期数:", len(train_dates))
print("test 日期数:", len(test_dates))
print("nwp 日期数:", len(nwp_dates))

print("train 缺失 NWP 日期数:", len(train_dates - nwp_dates))
print("test 缺失 NWP 日期数:", len(test_dates - nwp_dates))

print("train 缺失日期示例:", sorted(train_dates - nwp_dates)[:10])
print("test 缺失日期示例:", sorted(test_dates - nwp_dates)[:10])

print("NWP 日期范围:", min(nwp_dates), max(nwp_dates))
print("test 日期范围:", min(test_dates), max(test_dates))