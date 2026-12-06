"""Stage 1 - Load: read the approved dataset and verify the required columns exist."""
import os
import re

import pandas as pd

from . import AnalysisError

REQUIRED_COLUMNS = ["token_count", "ttft", "latency", "tokens_per_second",
                    "output_length", "input_length", "library", "model_name"]


def normalize_columns(df):
    """'Tokens-per-Second' -> 'tokens_per_second' so small naming differences do not break the pipeline."""
    mapping = {c: re.sub(r"[^a-z0-9]+", "_", str(c).strip().lower()).strip("_") for c in df.columns}
    return df.rename(columns=mapping)


def load_dataset(path):
    if not os.path.exists(path):
        raise AnalysisError(f"Dataset file not found: {path}. Download it as described in data/README.txt.")
    try:
        # Everything is read as text so conversion failures can be counted in the Standardize stage.
        df = pd.read_csv(path, dtype=str)
    except pd.errors.EmptyDataError:
        raise AnalysisError("The dataset file is empty.")
    except (pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise AnalysisError(f"The dataset file could not be parsed as CSV ({exc.__class__.__name__}).")
    df = normalize_columns(df)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise AnalysisError(f"Required column(s) missing: {', '.join(missing)}. "
                            f"Columns found: {', '.join(df.columns)}.")
    if df.empty:
        raise AnalysisError("The dataset has a header but no rows.")
    return df
