"""Orchestrates the 8 stages: Load, Standardize, Filter, Clean, Analyze, Visualize, (Present = Flask), Export."""
import json
import os
import time
from datetime import datetime

import pandas as pd

from . import AnalysisError
from .cleaning import apply_filter, assign_groups, clean, require_groups, standardize
from .loader import load_dataset
from .stats import VAR_INFO, compute_all
from . import visuals

STATIC_FILES = {"hist": "fig1_latency_histogram.png", "box": "fig2_latency_per_token_boxplot.png",
                "scatter": "fig3_ttft_vs_input_scatter.png", "heat": "fig4_correlation_heatmap.png"}
ANIM_FILES = {"anim1": "anim1_ttft_by_input_length.html", "anim2": "anim2_cumulative_observations.html"}


def run_pipeline(cfg):
    t = {}
    clock = time.perf_counter
    start = clock()
    for d in (cfg.DATA_DIR, cfg.OUT_STATIC, cfg.OUT_ANIM, cfg.OUT_TABLES):
        os.makedirs(d, exist_ok=True)

    t0 = clock(); raw = load_dataset(cfg.DATA_PATH); t["load"] = clock() - t0
    t0 = clock(); std, failures = standardize(raw); t["standardize"] = clock() - t0
    t0 = clock(); subset = apply_filter(std, cfg.FILTER_LIBRARY); t["filter"] = clock() - t0
    t0 = clock(); cleaned, csum = clean(subset); t["clean"] = clock() - t0
    if len(cleaned) < cfg.MIN_OBSERVATIONS:
        raise AnalysisError(f"Only {len(cleaned)} valid rows remain after cleaning; at least "
                            f"{cfg.MIN_OBSERVATIONS} are required for a meaningful analysis.")
    cleaned = assign_groups(cleaned, cfg.SHORT_INPUT_MAX, cfg.LONG_INPUT_MIN)
    require_groups(cleaned)

    t0 = clock(); results = compute_all(cleaned, cfg); t["analyze"] = clock() - t0

    lo, hi = results["outliers"]["latency"]["lower"], results["outliers"]["latency"]["upper"]
    cleaned["latency_outlier_flag"] = (cleaned["latency"] < lo) | (cleaned["latency"] > hi)   # flagged, NOT removed

    t0 = clock()
    visuals.plot_histogram(cleaned, os.path.join(cfg.OUT_STATIC, STATIC_FILES["hist"]))
    visuals.plot_boxplot(cleaned, os.path.join(cfg.OUT_STATIC, STATIC_FILES["box"]))
    visuals.plot_scatter(cleaned, os.path.join(cfg.OUT_STATIC, STATIC_FILES["scatter"]))
    visuals.plot_heatmap(results, os.path.join(cfg.OUT_STATIC, STATIC_FILES["heat"]))
    visuals.animate_ttft_by_input(cleaned, os.path.join(cfg.OUT_ANIM, ANIM_FILES["anim1"]))
    visuals.animate_cumulative(cleaned, os.path.join(cfg.OUT_ANIM, ANIM_FILES["anim2"]))
    t["visualize"] = clock() - t0

    t0 = clock()
    cleaned.to_csv(cfg.CLEAN_PATH, index=False)
    cleaned.to_csv(os.path.join(cfg.OUT_TABLES, "cleaned_data.csv"), index=False)
    pd.DataFrame(results["descriptive"]).T.to_csv(os.path.join(cfg.OUT_TABLES, "descriptive_stats.csv"))
    pd.DataFrame(results["groups"]["rows"]).to_csv(os.path.join(cfg.OUT_TABLES, "group_comparison.csv"), index=False)
    pd.DataFrame(results["correlation"]["pairs"]).to_csv(os.path.join(cfg.OUT_TABLES, "correlations.csv"), index=False)
    pd.DataFrame(results["models"]).to_csv(os.path.join(cfg.OUT_TABLES, "model_summary.csv"), index=False)

    filter_text = (f"Library = {cfg.FILTER_LIBRARY}" if cfg.FILTER_LIBRARY else "No library filter")
    results["cleaning"] = {
        "rows_loaded": int(len(raw)), "conversion_failures": failures,
        "rows_after_filter": int(len(subset)), "duplicates_removed": csum["duplicates_removed"],
        "missing_removed": csum["missing_removed"], "invalid_removed": csum["invalid_removed"],
        "invalid_reasons": csum["invalid_reasons"], "rows_final": csum["rows_final"],
        "stage_order": ["Load", "Standardize", f"Filter ({filter_text}) - applied before cleaning",
                        "Clean (duplicates, missing, invalid)", "Analyze", "Visualize", "Export"],
    }
    t["export"] = clock() - t0
    results["meta"] = {
        "title": cfg.PROJECT_TITLE, "topic_id": cfg.TOPIC_ID, "topic_name": cfg.TOPIC_NAME,
        "dataset_name": cfg.DATASET_NAME, "dataset_url": cfg.DATASET_URL, "license": cfg.DATASET_LICENSE,
        "filter_text": filter_text, "n_final": int(len(cleaned)),
        "run_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "runtime_s": round(clock() - start, 3), "stage_times_s": {k: round(v, 3) for k, v in t.items()},
        "timing_scope": f"Load, standardize, filter, clean, analyze, render 4 PNG + 2 HTML animations, "
                        f"export tables ({len(raw)} raw rows read, {len(cleaned)} analyzed).",
        "ddof": cfg.DDOF, "outlier_rule": f"Tukey IQR fences, k = {cfg.OUTLIER_IQR_K}",
        "files": {**STATIC_FILES, **ANIM_FILES},
    }
    results["var_info"] = {k: {"label": v[0], "unit": v[1]} for k, v in VAR_INFO.items()}
    results["interp"] = interpret(results)
    with open(os.path.join(cfg.OUT_TABLES, "results.json"), "w") as fh:
        json.dump(results, fh, indent=2)
    with open(os.path.join(cfg.OUT_TABLES, "cleaning_summary.json"), "w") as fh:
        json.dump(results["cleaning"], fh, indent=2)
    return results


def load_results(cfg):
    path = os.path.join(cfg.OUT_TABLES, "results.json")
    if not os.path.exists(path):
        return None
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, json.JSONDecodeError):
        return None


def load_preview(cfg, n=25):
    if not os.path.exists(cfg.CLEAN_PATH):
        return None
    df = pd.read_csv(cfg.CLEAN_PATH).head(n).round(4)
    return df.to_html(classes="data-table", index=False, border=0)


def _skew_word(s):
    if s is None:
        return "cannot be assessed (constant values)"
    if abs(s) < 0.5:
        return "approximately symmetric"
    return "right-skewed (a tail of slower runs)" if s > 0 else "left-skewed (a tail of faster runs)"


def _strength(r):
    if r is None:
        return "undefined"
    a = abs(r)
    return "weak" if a < 0.3 else ("moderate" if a < 0.7 else "strong")


def interpret(r):
    """Interpretation text is generated from the computed numbers - nothing is hard-coded."""
    d, dist, out = r["descriptive"], r["distribution"], r["outliers"]
    lat, sk, ol = d["latency"], dist["latency"]["skewness"], out["latency"]
    pairs = {(p["x"], p["y"]): p for p in r["correlation"]["pairs"]}
    text = {}
    text["hist"] = (f"Median latency is {lat['median']:.2f} s against a mean of {lat['mean']:.2f} s "
                    f"(SD {lat['std']:.2f} s, n = {lat['count']}). Skewness = "
                    f"{'n/a' if sk is None else format(sk, '.2f')}, so the distribution is {_skew_word(sk)}. "
                    f"{ol['count']} run(s) ({ol['pct']:.1f}%) lie outside the IQR fences "
                    f"({ol['lower']:.2f} to {ol['upper']:.2f} s). They are flagged, not removed: "
                    f"they may simply be runs with long outputs rather than faults.")
    m = r["models"]
    fast, slow = m[0], m[-1]
    ratio = slow["median_ms_per_token"] / fast["median_ms_per_token"] if fast["median_ms_per_token"] else None
    text["box"] = (f"Median latency per generated token ranges from {fast['median_ms_per_token']:.1f} ms/token "
                   f"({fast['model']}) to {slow['median_ms_per_token']:.1f} ms/token ({slow['model']})"
                   + (f", about {ratio:.1f}x" if ratio else "") + ". This is a derived estimate "
                   "(latency / token count) that removes most of the effect of output length.")
    p = pairs[("input_length", "ttft")]
    pr, sp = p["pearson"], p["spearman"]
    text["scatter"] = (f"TTFT and input length show a {_strength(pr)} association "
                       f"(Pearson r = {'n/a' if pr is None else format(pr, '.2f')}, Spearman rho = "
                       f"{'n/a' if sp is None else format(sp, '.2f')}). Longer prompts are associated with a longer "
                       f"wait for the first token in this sample; this does not prove causation, and each "
                       f"model/library setup behaves differently.")
    best = max((q for q in r["correlation"]["pairs"] if q["pearson"] is not None),
               key=lambda q: abs(q["pearson"]), default=None)
    text["heat"] = ("The strongest listed pair is " + (f"{best['x']} vs {best['y']} (r = {best['pearson']:.2f}). "
                    if best else "undefined. ") + "Pearson r only measures linear association; "
                    "'n/a' cells mean one variable is constant in the subset.")
    g = {(x["group"], x["variable"]): x for x in r["groups"]["rows"]}
    s, l = g[("Short input", "ttft")], g[("Long input", "ttft")]
    gr = l["median"] / s["median"] if s["median"] else None
    text["groups"] = (f"Short-input runs (n = {s['n']}) have median TTFT {s['median']:.3f} s; long-input runs "
                      f"(n = {l['n']}) have {l['median']:.3f} s" + (f" ({gr:.1f}x)." if gr else "."))
    bi = r["by_input_length"]
    text["anim1"] = (f"Frames step through {len(bi)} input lengths, from {bi[0]['input_length']:,} to "
                     f"{bi[-1]['input_length']:,} tokens. Bars are mean TTFT per model on a fixed y-axis; "
                     f"the average across models rises from {bi[0]['mean_ttft']:.3f} s to "
                     f"{bi[-1]['mean_ttft']:.3f} s. Frames are categories, not time.")
    text["anim2"] = (f"Each frame adds more of the {r['meta']['n_final']} analyzed observations, ordered by input "
                     f"length (not by time), so you can watch latency-per-token spread out as longer inputs are "
                     f"included. Axes stay fixed across frames.")
    return text
