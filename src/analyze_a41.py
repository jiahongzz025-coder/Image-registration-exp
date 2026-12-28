"""Validate A4.1 logs and bootstrap whole scenes without loading LightGlue."""

import argparse
from itertools import combinations, product
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from a3 import transforms
from run_a3_full import SCENES

CONFIGS = ["cpu_default", "cpu_no_prune", "gpu_no_flash", "gpu_default"]
LABELS = ["CPU default", "CPU without pruning", "GPU without flash", "GPU default"]
KEY = ["scene", "condition"]
CONDS = list(dict(transforms(512, 512)))
PAIRS = list(combinations(CONFIGS, 2))
BLUE, TEAL, INK = "#345F99", "#00796D", "#152D47"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate(t, d):
    for frame, cols, expected in [
        (t, KEY + ["config"], product(SCENES, CONDS, CONFIGS)),
        (
            d,
            KEY + ["first", "second"],
            ((s, c, a, b) for s, c in product(SCENES, CONDS) for a, b in PAIRS),
        ),
    ]:
        require(
            not frame.duplicated(cols).any()
            and set(frame[cols].itertuples(index=False, name=None)) == set(expected),
            "Missing, duplicate or unexpected trial keys",
        )
    times = t.filter(regex=r"^ms_\d+$").to_numpy()
    require(
        times.shape[1] > 0
        and np.isfinite(times).all()
        and (times > 0).all()
        and np.allclose(np.median(times, axis=1), t.median_ms, rtol=1e-9),
        "Invalid repeated timings",
    )
    require(
        t.unstable.isin([True, False]).all()
        and (t.groupby(KEY)[["n0", "n1"]].nunique() == 1).all().all(),
        "Invalid repeats or feature counts",
    )
    fit = t.status.eq("fit")
    require(
        (
            (t.inliers >= 0)
            & (t.inliers <= t.matches)
            & (t.matches <= t[["n0", "n1"]].min(axis=1))
        ).all(),
        "Invalid match counts",
    )
    require(
        (
            (fit == np.isfinite(t.corner_px))
            & (~fit | ((t.inliers >= 4) & (t.corner_px >= 0)))
        ).all(),
        "Invalid fit",
    )
    for k in (1, 3, 5):
        require((t[f"ok{k}"] == (fit & (t.corner_px <= k))).all(), "Invalid pass flag")
    require(
        (d[["shared", "only_first", "only_second"]] >= 0).all().all(), "Invalid overlap"
    )
    for side in ("first", "second"):
        other = "second" if side == "first" else "first"
        v = d.merge(
            t.rename(columns={"config": side}), on=KEY + [side], validate="many_to_one"
        )
        require(
            ((v.shared + v["only_" + side]) == v.matches).all(),
            "Invalid correspondence totals",
        )
        w = v.merge(
            t[KEY + ["config", "stop", "ok3"]].rename(columns={"config": other}),
            on=KEY + [other],
            suffixes=("", "_other"),
            validate="many_to_one",
        )
        require(
            (w[side + "_pass_only"] == (w.ok3 > w.ok3_other)).all()
            and (w.stop_changed == (w.stop != w.stop_other)).all(),
            "Invalid paired outcomes",
        )
    require(
        (d.changed == ((d.only_first + d.only_second) > 0)).all()
        and d.order_only.isin([0, 1]).all()
        and (d.changed + d.order_only <= 1).all(),
        "Invalid change flag",
    )


def summarize(t, d, draws=50000):
    summary = (
        t.groupby("config")
        .agg(
            trials=("ok3", "size"),
            fits=("corner_px", "count"),
            within1=("ok1", "sum"),
            within3=("ok3", "sum"),
            within5=("ok5", "sum"),
            median_ms=("median_ms", "median"),
            unstable=("unstable", "sum"),
        )
        .loc[CONFIGS]
    )
    ordered = t.set_index(KEY + ["config"]).loc[
        pd.MultiIndex.from_product([SCENES, CONDS, CONFIGS])
    ]
    shape = (len(SCENES), len(CONDS), len(CONFIGS))
    latency = ordered.median_ms.to_numpy().reshape(shape)
    hits = ordered.ok3.to_numpy().reshape(shape)
    # Each draw uses the same sampled scenes across all conditions and settings.
    rng = np.random.default_rng(42)
    blocks = []
    for start in range(0, draws, 500):
        idx = rng.integers(len(SCENES), size=(min(500, draws - start), len(SCENES)))
        blocks.append(
            (hits[idx].mean(axis=(1, 2)), np.median(latency[idx], axis=(1, 2)))
        )
    rates, medians = (np.concatenate(parts) for parts in zip(*blocks))
    rows = []
    for a, b in PAIRS:
        i, j = CONFIGS.index(a), CONFIGS.index(b)
        sub = d[(d["first"] == a) & (d["second"] == b)]
        gap = (rates[:, i] - rates[:, j]) * 100
        ratio = medians[:, i] / medians[:, j]
        rows.append(
            [
                a,
                b,
                *sub[
                    [
                        "changed",
                        "order_only",
                        "stop_changed",
                        "first_pass_only",
                        "second_pass_only",
                    ]
                ].sum(),
                (hits[:, :, i] - hits[:, :, j]).mean() * 100,
                *np.percentile(gap, [2.5, 97.5]),
                summary.at[a, "median_ms"] / summary.at[b, "median_ms"],
                *np.percentile(ratio, [2.5, 97.5]),
                (latency[:, :, j] < latency[:, :, i]).sum(),
            ]
        )
    return summary, pd.DataFrame(
        rows,
        columns=[
            "first",
            "second",
            "changed",
            "order_only",
            "stop_changed",
            "first_pass_only",
            "second_pass_only",
            "gap_pp",
            "gap_low",
            "gap_high",
            "time_ratio",
            "ratio_low",
            "ratio_high",
            "second_faster",
        ],
    )


def plot(summary, t, out):
    plt.rcParams.update(
        {
            "font.size": 11,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
        }
    )
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.5))
    fig.subplots_adjust(left=0.2, right=0.98, bottom=0.15, top=0.72, wspace=0.14)
    fig.text(
        0.025,
        0.89,
        "LightGlue on 224 RGB–hyperspectral pairs",
        weight="bold",
        fontsize=17,
    )
    for ax, field, title, limit, ticks in [
        (a, "median_ms", "Median matching time (ms)", 79, [0, 20, 40, 60]),
        (b, "within3", "Pairs within 3 pixels", 228, [0, 56, 112, 168, 224]),
    ]:
        ax.set_title(title, loc="left", weight="bold", fontsize=12)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#DBE4EB")
        ax.barh(range(4), summary[field], height=0.54, color=[BLUE, BLUE, TEAL, TEAL])
        ax.set(
            xlim=(0, limit),
            xticks=ticks,
            yticks=range(4),
            yticklabels=LABELS if ax == a else [""] * 4,
        )
        ax.tick_params(length=0, pad=6)
        ax.invert_yaxis()
        for y, x in enumerate(summary[field]):
            ax.text(
                x + limit * 0.02,
                y,
                f"{x:.2f}" if ax == a else str(x),
                va="center",
                weight="bold",
            )
    fig.savefig(out / "overview.png", dpi=155)
    plt.close(fig)
    table = t.pivot(index=KEY, columns="config", values="median_ms")
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    fig.subplots_adjust(left=0.12, bottom=0.16, right=0.96, top=0.80)
    fig.text(
        0.06, 0.90, "Matching time for each image pair", fontsize=17, weight="bold"
    )
    ax.grid(color="#E4EBEF")
    ax.set_axisbelow(True)
    limit = table[["cpu_no_prune", "gpu_no_flash"]].max().max() * 1.06
    lower = table[["cpu_no_prune", "gpu_no_flash"]].min().min() * 0.85
    ax.set(xscale="log", yscale="log")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(plt.FixedLocator([10, 20, 40, 80, 160, 320]))
        axis.set_major_formatter(plt.ScalarFormatter())
        axis.set_minor_locator(plt.NullLocator())
    ax.plot([lower, limit], [lower, limit], "--", color="#788FA0", label="Equal time")
    ax.scatter(
        table.cpu_no_prune,
        table.gpu_no_flash,
        s=25,
        alpha=0.65,
        color=TEAL,
        label="One pair",
    )
    ax.set(
        xlim=(lower, limit),
        ylim=(lower, limit),
        xlabel="CPU without pruning (ms)",
        ylabel="GPU without flash (ms)",
    )
    ax.legend(frameon=False, loc="upper left")
    fig.savefig(out / "paired.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("results/a41"))
    parser.add_argument("--out", type=Path, default=Path("results/a41_analysis"))
    args = parser.parse_args()
    trials = pd.read_csv(args.input / "trials.csv")
    diffs = pd.read_csv(args.input / "differences.csv")
    validate(trials, diffs)
    summary, paired = summarize(trials, diffs)
    args.out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.out / "summary.csv", float_format="%.6f")
    paired.to_csv(args.out / "paired.csv", index=False, float_format="%.6f")
    plot(summary, trials, args.out)
    print(summary.to_string())
    print(paired.round(3).to_string(index=False))
