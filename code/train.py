"""Run the full model training flow.

The current solution retrains models from the official training files before
predicting the test period, so train.py intentionally executes the same
reproducible pipeline used by main.py.
"""

from entrypoints import run_pipeline_entry


if __name__ == "__main__":
    run_pipeline_entry("Run the full model training flow for official submission.")
