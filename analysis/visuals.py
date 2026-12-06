"""Stage 6 - Visualize: 4 static PNG graphs and 2 playable Matplotlib HTML animations (Play/Pause controls)."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation

PINK, ROSE, BERRY = "#FF6FA5", "#FFC8DE", "#7A2E4F"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": BERRY, "axes.labelcolor": BERRY,
                     "text.color": BERRY, "xtick.color": BERRY, "ytick.color": BERRY,
                     "axes.spines.top": False, "axes.spines.right": False})


def _colors(names):
    cmap = plt.get_cmap("tab20")
    return {n: cmap(i % 20) for i, n in enumerate(names)}


def _short(name, n=24):
    return name if len(name) <= n else name[: n - 1] + "…"


def plot_histogram(df, path):
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=110)
    ax.hist(df["latency"], bins=30, color=PINK, edgecolor="white")
    ax.axvline(df["latency"].mean(), color=BERRY, ls="--", label=f"Mean = {df['latency'].mean():.2f} s")
    ax.axvline(df["latency"].median(), color="#2A9D8F", ls="-", label=f"Median = {df['latency'].median():.2f} s")
    ax.set_title("Distribution of end-to-end latency")
    ax.set_xlabel("Latency (s)")
    ax.set_ylabel("Number of benchmark runs")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_boxplot(df, path):
    order = df.groupby("model_name")["latency_per_token_ms"].median().sort_values().index.tolist()
    data = [df.loc[df["model_name"] == m, "latency_per_token_ms"].to_numpy() for m in order]
    fig, ax = plt.subplots(figsize=(7.5, max(3.5, 0.45 * len(order) + 1.5)), dpi=110)
    bp = ax.boxplot(data, vert=False, patch_artist=True, flierprops={"markersize": 3})
    for patch in bp["boxes"]:
        patch.set_facecolor(ROSE)
    ax.set_yticks(range(1, len(order) + 1))
    ax.set_yticklabels([_short(m) for m in order])
    ax.set_title("Latency per generated token by model (derived)")
    ax.set_xlabel("Latency per token (ms/token)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_scatter(df, path):
    models = sorted(df["model_name"].unique())
    col = _colors(models)
    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=110)
    for m in models:
        sub = df[df["model_name"] == m]
        ax.scatter(sub["input_length"], sub["ttft"], s=18, alpha=0.75, color=col[m], label=_short(m, 28))
    ax.set_xscale("log")
    ax.set_title("Time to first token vs. input length")
    ax.set_xlabel("Input length (tokens, log scale)")
    ax.set_ylabel("TTFT (s)")
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_heatmap(results, path):
    vars_ = results["correlation"]["matrix"]["vars"]
    vals = np.array([[np.nan if v is None else v for v in row] for row in results["correlation"]["matrix"]["values"]])
    fig, ax = plt.subplots(figsize=(6.8, 5.4), dpi=110)
    im = ax.imshow(np.ma.masked_invalid(vals), cmap="RdPu", vmin=-1, vmax=1)
    ax.set_xticks(range(len(vars_)))
    ax.set_yticks(range(len(vars_)))
    ax.set_xticklabels(vars_, rotation=40, ha="right")
    ax.set_yticklabels(vars_)
    for i in range(len(vars_)):
        for j in range(len(vars_)):
            txt = "n/a" if np.isnan(vals[i, j]) else f"{vals[i, j]:.2f}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=8,
                    color="white" if (not np.isnan(vals[i, j]) and abs(vals[i, j]) > 0.6) else BERRY)
    fig.colorbar(im, ax=ax, label="Pearson r")
    ax.set_title("Correlation matrix (Pearson r)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _write_html(anim, path, title, fps=1):
    body = anim.to_jshtml(fps=fps, default_mode="loop")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(f'<!DOCTYPE html><html><head><meta charset="utf-8"><title>{title}</title></head>'
                 f'<body style="margin:0;font-family:sans-serif;background:#fff5f9">{body}</body></html>')


def animate_ttft_by_input(df, path):
    """Frame variable: input length (tokens). Each frame = mean TTFT per model at one input length."""
    lengths = sorted(df["input_length"].unique())
    models = sorted(df["model_name"].unique())
    piv = df.groupby(["input_length", "model_name"])["ttft"].mean().unstack().reindex(index=lengths, columns=models)
    ymax = float(np.nanmax(piv.to_numpy())) * 1.15
    col = _colors(models)
    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=80)
    fig.subplots_adjust(bottom=0.36, left=0.1, right=0.97, top=0.9)

    def update(i):
        ax.clear()
        vals = np.nan_to_num(piv.iloc[i].to_numpy(dtype=float))
        ax.bar(range(len(models)), vals, color=[col[m] for m in models])
        ax.set_ylim(0, ymax)
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels([_short(m, 22) for m in models], rotation=35, ha="right", fontsize=8)
        ax.set_ylabel("Mean TTFT (s)")
        ax.set_title(f"Input length = {int(lengths[i]):,} tokens   (frame {i + 1} of {len(lengths)})")

    anim = FuncAnimation(fig, update, frames=len(lengths))
    _write_html(anim, path, "Mean TTFT by input length", fps=1)
    plt.close(fig)


def animate_cumulative(df, path, n_frames=15):
    """Frame variable: cumulative number of observations, ordered by input length (not chronological)."""
    d = df.sort_values("input_length", kind="stable").reset_index(drop=True)
    models = sorted(d["model_name"].unique())
    col = _colors(models)
    n_frames = min(n_frames, len(d))
    steps = np.linspace(len(d) / n_frames, len(d), n_frames).astype(int)
    xmax, ymax = d["input_length"].max() * 1.3, d["latency_per_token_ms"].max() * 1.1
    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=80)
    fig.subplots_adjust(right=0.7, bottom=0.14)

    def update(i):
        ax.clear()
        sub = d.iloc[: steps[i]]
        for m in models:
            s = sub[sub["model_name"] == m]
            ax.scatter(s["input_length"], s["latency_per_token_ms"], s=16, alpha=0.8, color=col[m], label=_short(m, 24))
        ax.set_xscale("log")
        ax.set_xlim(d["input_length"].min() * 0.8, xmax)
        ax.set_ylim(0, ymax)
        ax.set_xlabel("Input length (tokens, log scale)")
        ax.set_ylabel("Latency per token (ms/token)")
        ax.set_title(f"Cumulative observations: {steps[i]} of {len(d)} (frame {i + 1} of {n_frames})", fontsize=10)
        ax.legend(fontsize=6, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)

    anim = FuncAnimation(fig, update, frames=n_frames)
    _write_html(anim, path, "Cumulative latency per token", fps=2)
    plt.close(fig)
