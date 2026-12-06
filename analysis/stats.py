"""Stage 5 - Analyze. Statistics use NumPy; ddof=1 (sample) is used consistently."""
import numpy as np
import pandas as pd

from . import AnalysisError

VAR_INFO = {
    "latency": ("End-to-end latency", "s"),
    "ttft": ("Time to first token (TTFT)", "s"),
    "tokens_per_second": ("Generation speed", "tokens/s"),
    "latency_per_token_ms": ("Latency per generated token (derived)", "ms/token"),
}
CORR_PAIRS = [("input_length", "ttft"), ("input_length", "latency_per_token_ms"), ("input_length", "latency"),
              ("output_length", "latency"), ("latency", "tokens_per_second")]
HEAT_VARS = ["input_length", "output_length", "latency", "ttft", "tokens_per_second", "latency_per_token_ms"]


def _f(v):
    if v is None:
        return None
    v = float(v)
    return None if (np.isnan(v) or np.isinf(v)) else v


def describe(x, ddof=1):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if x.size <= ddof:
        raise AnalysisError("Not enough observations to compute sample statistics.")
    q1, q3 = np.percentile(x, [25, 75])
    return {"count": int(x.size), "mean": _f(np.mean(x)), "median": _f(np.median(x)),
            "std": _f(np.std(x, ddof=ddof)), "variance": _f(np.var(x, ddof=ddof)),
            "min": _f(x.min()), "max": _f(x.max()), "range": _f(x.max() - x.min()),
            "q1": _f(q1), "q3": _f(q3), "iqr": _f(q3 - q1)}


def skewness(x):
    """Fisher-Pearson moment coefficient g1 = mean(((x-mean)/sd_population)^3)."""
    x = np.asarray(x, dtype=float)
    sd = np.std(x)
    if x.size < 3 or sd == 0:
        return None
    return _f(np.mean(((x - x.mean()) / sd) ** 3))


def iqr_bounds(x, k=1.5):
    q1, q3 = np.percentile(np.asarray(x, dtype=float), [25, 75])
    return q1 - k * (q3 - q1), q3 + k * (q3 - q1)


def pearson(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.size < 3 or np.std(x) == 0 or np.std(y) == 0:
        return None          # a coefficient for a constant variable is not meaningful
    return _f(np.corrcoef(x, y)[0, 1])


def spearman(x, y):
    return pearson(pd.Series(x).rank().to_numpy(), pd.Series(y).rank().to_numpy())


def compute_all(df, cfg):
    ddof, k = cfg.DDOF, cfg.OUTLIER_IQR_K
    res = {"descriptive": {}, "distribution": {}, "outliers": {}}
    for var in VAR_INFO:
        d = describe(df[var], ddof)
        res["descriptive"][var] = d
        res["distribution"][var] = {"skewness": skewness(df[var]), "range": d["range"], "iqr": d["iqr"],
                                    "q1": d["q1"], "q3": d["q3"]}
        lo, hi = iqr_bounds(df[var], k)
        flagged = int(((df[var] < lo) | (df[var] > hi)).sum())
        res["outliers"][var] = {"lower": _f(lo), "upper": _f(hi), "count": flagged,
                                "pct": _f(100.0 * flagged / len(df))}

    pairs = []
    for a, b in CORR_PAIRS:
        pairs.append({"x": a, "y": b, "n": int(len(df)),
                      "pearson": pearson(df[a], df[b]), "spearman": spearman(df[a], df[b])})
    matrix = [[(1.0 if a == b and np.std(df[a]) > 0 else pearson(df[a], df[b])) for b in HEAT_VARS] for a in HEAT_VARS]
    res["correlation"] = {"pairs": pairs, "matrix": {"vars": HEAT_VARS, "values": matrix}}

    rows = []
    for g in ("Short input", "Long input"):
        sub = df[df["input_group"] == g]
        for var in ("latency", "ttft", "latency_per_token_ms"):
            d = describe(sub[var], ddof)
            rows.append({"group": g, "variable": var, "n": d["count"], "mean": d["mean"],
                         "median": d["median"], "std": d["std"]})
    res["groups"] = {"rows": rows,
                     "definition": f"Short input: input_length <= {cfg.SHORT_INPUT_MAX} tokens; "
                                   f"Long input: input_length >= {cfg.LONG_INPUT_MIN} tokens."}

    models = []
    for name, sub in df.groupby("model_name"):
        models.append({"model": name, "n": int(len(sub)),
                       "mean_latency": _f(np.mean(sub["latency"])), "median_latency": _f(np.median(sub["latency"])),
                       "median_ms_per_token": _f(np.median(sub["latency_per_token_ms"]))})
    res["models"] = sorted(models, key=lambda m: m["median_ms_per_token"])

    res["by_input_length"] = [{"input_length": int(n), "n": int(len(sub)), "mean_ttft": _f(np.mean(sub["ttft"]))}
                              for n, sub in df.groupby("input_length")]
    return res
