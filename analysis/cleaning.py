"""Stages 2-4: Standardize -> Filter -> Clean (documented order; the filter runs BEFORE cleaning)."""
import numpy as np
import pandas as pd

from . import AnalysisError

NUMERIC_COLUMNS = ["token_count", "ttft", "latency", "tokens_per_second", "output_length", "input_length"]


def standardize(df):
    """Convert numeric fields (removing thousands separators) and record conversion failures."""
    out = df.copy()
    failures = {}
    for col in NUMERIC_COLUMNS:
        original = out[col]
        present = original.notna() & (original.astype(str).str.strip() != "")
        cleaned_text = original.astype(str).str.replace(",", "", regex=False).str.strip()
        converted = pd.to_numeric(cleaned_text, errors="coerce")
        failures[col] = int((converted.isna() & present).sum())
        out[col] = converted
    for col in ["library", "model_name"]:
        out[col] = out[col].astype("object").where(out[col].notna(), None)
        out[col] = out[col].map(lambda v: v.strip() if isinstance(v, str) and v.strip() else None)
    return out, failures


def apply_filter(df, library):
    """Stage 3 - the approved unique filter: keep one serving library."""
    if not library:
        return df.copy()
    mask = df["library"].fillna("").str.lower() == library.lower()
    subset = df[mask].copy()
    if subset.empty:
        available = ", ".join(sorted(df["library"].dropna().unique())) or "none"
        raise AnalysisError(f"The filter Library = '{library}' matched 0 rows. Libraries in the file: {available}.")
    return subset


def clean(df):
    """Stage 4 - drop exact duplicates, drop rows with missing required values, exclude invalid values."""
    required = ["token_count", "ttft", "latency", "tokens_per_second",
                "output_length", "input_length", "model_name"]
    summary = {"rows_in": int(len(df))}

    dup = df.duplicated(keep="first")
    summary["duplicates_removed"] = int(dup.sum())
    df = df[~dup]

    missing = df[required].isna().any(axis=1)
    summary["missing_removed"] = int(missing.sum())
    df = df[~missing]

    invalid_rules = {
        "latency <= 0": df["latency"] <= 0,
        "ttft < 0": df["ttft"] < 0,
        "tokens_per_second <= 0": df["tokens_per_second"] <= 0,
        "token_count <= 0": df["token_count"] <= 0,
        "input_length <= 0": df["input_length"] <= 0,
    }
    invalid = np.zeros(len(df), dtype=bool)
    reasons = {}
    for name, rule in invalid_rules.items():
        reasons[name] = int(rule.sum())
        invalid |= rule.to_numpy()
    summary["invalid_removed"] = int(invalid.sum())
    summary["invalid_reasons"] = reasons
    df = df[~invalid].copy()

    # Derived estimate (not a measured column): normalises latency by generated tokens.
    df["latency_per_token_ms"] = 1000.0 * df["latency"] / df["token_count"]
    summary["rows_final"] = int(len(df))
    return df.reset_index(drop=True), summary


def assign_groups(df, short_max, long_min):
    """Two comparison groups by input length; the middle range is kept but not compared."""
    groups = np.where(df["input_length"] <= short_max, "Short input",
                      np.where(df["input_length"] >= long_min, "Long input", "Medium input"))
    out = df.copy()
    out["input_group"] = groups
    return out


def require_groups(df):
    for g in ("Short input", "Long input"):
        n = int((df["input_group"] == g).sum())
        if n < 2:
            raise AnalysisError(f"Comparison group '{g}' has only {n} observation(s); adjust the thresholds in config.py.")
