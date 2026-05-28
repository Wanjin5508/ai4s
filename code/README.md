# Energy Storage Trading Submission

## Directory Layout

This package is designed so that only the `code/` directory needs to be zipped
and submitted.

```text
code/
├── README.md
├── main.py
├── train.py
├── run.sh
├── run_pipeline.py
├── requirements.txt
├── configs/
├── src/
├── data/
│   ├── train/
│   │   ├── mengxi_boundary_anon_filtered.csv
│   │   └── mengxi_node_price_selected.csv
│   ├── test/
│   │   └── test_in_feature_ori.csv
│   └── all_nc/
└── output/
    └── output.csv
```

The data files are not included in this repository. During evaluation, place
the official files under `code/data/` with the exact filenames shown above.
The entrypoint also supports the older local layout: if `code/data/` does not
contain the official training file but `../data/` does, it will fall back to
`../data/` automatically.

## Environment

Recommended environment:

- OS: Ubuntu 22.04 LTS
- Python: 3.11
- GPU: not required
- CUDA / cuDNN: not used

Install dependencies:

```bash
cd code
pip install -r requirements.txt
```

`requirements.txt` pins the main Python packages, including `numpy`, `pandas`,
`scikit-learn`, `lightgbm`, `catboost`, `xgboost`, `xarray`, and `netCDF4`.

## Inference

Run from inside `code/`:

```bash
python main.py
```

or:

```bash
bash run.sh
```

The program reads the official training, test, and weather files from `data/`,
re-trains the price models, generates the test-period battery strategy, and
saves the final submission to:

```text
output/output.csv
```

The output columns are fixed by the competition schema:

```text
times,实时价格,power
```

`times` is a Beijing-time timestamp. The row count is `96 × D`.

## Training

Run from inside `code/`:

```bash
python train.py
```

This solution does not depend on pretrained weights. `train.py` trains from
the official files in `data/train/` and `data/all_nc/`, then stores models,
predictions, reports, and experiment archives under `artifacts/`.

## Method Summary

The main orchestration is in `run_pipeline.py`; reusable modules live under
`src/energy_pipeline/`.

- Feature engineering combines official boundary forecasts, intraday time
  features, supply-demand derived features, and NWP weather features.
- Price backbones are selected by validation-set storage arbitrage profit,
  not by point-forecast RMSE alone.
- The default configuration reproduces experiment 052: `v2_price_only`, with
  the best candidate selected from the validation fold.
- For each test day, the strategy searches one continuous 8-slot charging
  window and one later continuous 8-slot discharging window, with power
  fixed at `±1000`.

Default paths are configured in `configs/config.yaml`. Data is read from the
relative `data/` directory, intermediate artifacts are written to `artifacts/`,
and the checked final CSV is copied to `output/output.csv`.
