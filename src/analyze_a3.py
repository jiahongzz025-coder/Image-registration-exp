"""Run from the registration root. Reads local A3 full results, writes only to results/a3_analysis."""

from __future__ import annotations

import argparse
from itertools import combinations, product
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import binomtest, spearmanr

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

names = {"pseudo": "Pseudo-RGB", "selected": "Selected bands", "pca": "PCA"}
conditions = dict(
    identity="Unchanged",
    shift="Translation",
    rot10="Rotation 10°",
    rot30="Rotation 30°",
    **{"scale0.8": "Scale 0.8×", "scale1.2": "Scale 1.2×"},
    perspective="Perspective",
)
colors = ["#006e74", "#c35922", "#574596"]
ink = "#172d45"


def load_trials(root: Path) -> pd.DataFrame:
    """Reject inconsistent trial flags and summaries before generating any outputs."""
    trials = pd.read_csv(root / "trials.csv")
    scenes = sorted(trials.scene.unique())
    keys = ["scene", "condition", "representation"]
    if (
        len(scenes) != 32
        or len(trials) != 672
        or set(trials[keys].itertuples(index=False, name=None))
        != set(product(scenes, conditions, names))
    ):
        raise ValueError("Expected one trial per scene, transform and representation")
    fit = trials.status.eq("fit")
    for col in ("corner_px", "grid_px"):
        if (
            not trials[col].notna().equals(fit)
            or not np.isfinite(trials.loc[fit, col]).all()
            or (trials[col] < 0).any()
        ):
            raise ValueError(col)
    for t in (1, 3, 5):
        np.testing.assert_array_equal(trials["ok" + str(t)], trials.corner_px.le(t))
    np.testing.assert_allclose(
        trials.ratio, trials.inliers / trials.matches.replace(0, np.nan), equal_nan=True
    )
    for fields in [
        ["representation"],
        ["scene", "representation"],
        ["condition", "representation"],
    ]:
        g = trials.groupby(fields).agg(
            trials=("scene", "size"),
            fits=("corner_px", "count"),
            within1=("ok1", "sum"),
            within3=("ok3", "sum"),
            within5=("ok5", "sum"),
            median_corner_fit_px=("corner_px", "median"),
            median_grid_fit_px=("grid_px", "median"),
            median_ms=("ms", "median"),
        )
        g["success3_pct"] = 100 * g.within3 / g.trials
        saved = pd.read_csv(root / (fields[0] + ".csv")).set_index(fields).sort_index()
        pd.testing.assert_frame_equal(
            g, saved, check_dtype=False, check_exact=False, rtol=1e-8
        )
    print("Verified 672 trials and all three summary tables.")
    return trials


def paired_comparisons(trials: pd.DataFrame, out: Path) -> pd.DataFrame:
    """Bootstrap scene-level gaps and test win frequency among untied scenes."""
    # Draw entire scenes, keeping all methods and conditions together.
    hits = trials.groupby(["scene", "representation"]).ok3.sum().unstack()[list(names)]
    hits["pseudo_minus_selected"] = hits.pseudo - hits.selected
    hits.to_csv(out / "paired_scenes.csv")
    draws = np.random.default_rng(42).integers(0, 32, size=(50000, 32))
    pairs = []
    for a, b in combinations(names, 2):
        delta = (hits[a] - hits[b]).to_numpy()
        lo, hi = np.percentile(delta[draws].mean(axis=1) * 100 / 7, [2.5, 97.5])
        win, loss = int((delta > 0).sum()), int((delta < 0).sum())
        p = binomtest(win, win + loss).pvalue if win + loss else 1.0
        pairs.append(
            [a, b, delta.mean() * 100 / 7, lo, hi, win, 32 - win - loss, loss, p]
        )
    pair = pd.DataFrame(
        pairs,
        columns=[
            "first",
            "second",
            "gap_pp",
            "low95",
            "high95",
            "wins",
            "ties",
            "losses",
            "sign_p_raw",
        ],
    )
    pair.to_csv(out / "paired_comparisons.csv", index=False)
    print(pair.to_string(index=False))
    return hits


def inlier_association(trials: pd.DataFrame, out: Path) -> pd.DataFrame:
    """Calculate descriptive rank correlations only for usable homographies."""
    fit = trials.status.eq("fit")
    corr = []
    for m in names:
        f = trials.loc[fit & (trials.representation == m)]
        high = f[f.ratio >= 0.90]
        corr.append(
            [
                m,
                len(f),
                spearmanr(f.ratio, f.corner_px).statistic,
                len(high),
                len(high) - high.ok3.sum(),
            ]
        )
    stats = pd.DataFrame(
        corr,
        columns=[
            "method",
            "fits",
            "spearman_rho",
            "high_ratio_fits",
            "high_ratio_misses",
        ],
    )
    stats.to_csv(out / "inlier_association.csv", index=False)
    print(stats.to_string(index=False))
    return stats


def save(fig, name: str, out: Path) -> None:
    fig.savefig(out / (name + ".png"), dpi=200, bbox_inches="tight", pad_inches=0.24)
    plt.close(fig)


def plot_accuracy(trials: pd.DataFrame, out: Path) -> None:
    fig, (ax, bx) = plt.subplots(
        1, 2, figsize=(13, 5.6), gridspec_kw={"width_ratios": [1.45, 1]}
    )
    fig.subplots_adjust(wspace=0.45, top=0.78, bottom=0.19)
    fig.text(
        0.06,
        0.93,
        "A3   /   Registration accuracy across 32 CAVE scenes",
        size=19,
        weight="bold",
    )
    fig.text(
        0.06,
        0.865,
        "Each method faced the same 224 trials. Failed estimates count as misses at every threshold.",
        size=12,
    )
    curve = pd.DataFrame({"threshold_px": np.arange(0, 10.01, 0.05)})
    for (m, n), color, ls in zip(names.items(), colors, ["-", "--", "-."]):
        q = trials.loc[trials.representation == m, "corner_px"].to_numpy()
        curve[m] = (q[:, None] <= curve.threshold_px.to_numpy()).mean(axis=0)
        ax.step(
            curve.threshold_px,
            curve[m],
            where="post",
            label=n,
            color=color,
            lw=2.4,
            ls=ls,
        )
    curve.to_csv(out / "thresholds.csv", index=False)
    ax.axvline(3, color=ink, ls=":", lw=1.3)
    ax.set(
        xlim=(0, 10),
        ylim=(0, 1),
        xlabel="Mean corner error threshold (pixels)",
        ylabel="Success rate",
    )
    ax.set_xticks([0, 1, 3, 5, 7, 10])
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="y", alpha=0.22)
    ax.legend(loc="lower right", frameon=False)
    ax.set_title("Success by error threshold", loc="left", pad=12)
    counts = (
        trials.groupby(["condition", "representation"])
        .ok3.sum()
        .unstack()
        .loc[list(conditions), list(names)]
    )
    bx.imshow(counts, cmap="Blues", vmin=0, vmax=34, aspect="auto")
    bx.set_yticks(range(7), conditions.values())
    bx.set_xticks(range(3), ["Pseudo-RGB", "Selected", "PCA"], fontsize=10)
    bx.tick_params(length=0, pad=7)
    for i, j in np.ndindex(counts.shape):
        count = counts.iat[i, j]
        bx.text(
            j,
            i,
            str(count),
            ha="center",
            va="center",
            color="white" if count >= 20 else ink,
            weight="bold",
        )
    bx.set_title("Passes at 3 px, out of 32", pad=12)
    fig.text(
        0.06,
        0.035,
        "Synthetic warps of the RGB reference   /   SIFT matching and RANSAC homography estimation",
        size=10,
    )
    save(fig, "accuracy", out)


def plot_inliers(trials: pd.DataFrame, stats: pd.DataFrame, out: Path) -> None:
    fit = trials.status.eq("fit")
    fig, axes = plt.subplots(1, 3, figsize=(13, 5), sharex=True, sharey=True)
    fig.subplots_adjust(top=0.73, bottom=0.22, wspace=0.12)
    fig.text(
        0.065, 0.94, "A3   /   Inlier ratio and geometric error", size=19, weight="bold"
    )
    fig.text(
        0.065,
        0.86,
        "Each point is a valid fit. The dashed line marks the 3-pixel cutoff. Lower error is better.",
        size=12,
    )
    for i, ((m, n), ax) in enumerate(zip(names.items(), axes)):
        f = trials.loc[fit & (trials.representation == m)]
        ax.scatter(
            f.ratio * 100,
            f.corner_px,
            s=17,
            alpha=0.65,
            color=colors[i],
            edgecolors="none",
        )
        ax.axhline(3, color=ink, ls="--", lw=1)
        ax.set(yscale="log", xlim=(-1, 103), xticks=[0, 25, 50, 75, 100])
        ax.set_title(f"{n}   ·   ρ = {stats.spearman_rho[i]:.2f}", fontsize=12)
        ax.grid(axis="y", alpha=0.2)
        ax.set_xlabel(f"Inlier ratio (%)   ·   {len(f)} fits")
    axes[0].set_ylabel("Mean corner error (pixels, log scale)")
    fig.text(
        0.065,
        0.035,
        "Spearman rank correlations describe the valid fits only. Each scene contributes up to seven points per method.",
        size=10,
    )
    save(fig, "inliers", out)


def plot_paired(hits: pd.DataFrame, out: Path) -> None:
    diff = hits.pseudo_minus_selected.sort_values()
    diff = diff[diff != 0]
    if len(diff):
        fig, ax = plt.subplots(figsize=(10, 5.2))
        fig.subplots_adjust(left=0.29, right=0.94, top=0.77, bottom=0.2)
        fig.text(
            0.045,
            0.92,
            "A3   /   Which scenes changed the result?",
            size=18,
            weight="bold",
        )
        fig.text(
            0.045,
            0.84,
            f"Pseudo-RGB won {sum(diff > 0)} scenes. Selected bands won {sum(diff < 0)}. The other {32 - len(diff)} tied on pass count.",
            size=12,
        )
        ax.barh(
            range(len(diff)),
            diff,
            color=[colors[0] if x > 0 else colors[1] for x in diff],
            height=0.59,
        )
        ax.set_yticks(
            range(len(diff)), [s.replace("_", " ").capitalize() for s in diff.index]
        )
        ax.axvline(0, color=ink, lw=1)
        ax.set_xlim(min(-1, diff.min()) - 0.6, max(1, diff.max()) + 0.6)
        ax.set_xticks(range(min(-1, diff.min()), max(1, diff.max()) + 1))
        ax.set_xlabel("Pseudo-RGB passes minus selected-band passes at 3 px")
        ax.spines["left"].set_visible(False)
        ax.tick_params(length=0, pad=6)
        for i, n in enumerate(diff):
            ax.text(
                n + (0.08 if n > 0 else -0.08),
                i,
                f"{n:+d}",
                va="center",
                ha="left" if n > 0 else "right",
            )
        fig.text(
            0.045,
            0.03,
            "Seven conditions per scene. Tied counts can come from different sets of successful transformations.",
            size=10,
        )
        save(fig, "paired", out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("results/a3_full"))
    parser.add_argument("--out", type=Path, default=Path("results/a3_analysis"))
    args = parser.parse_args()
    trials = load_trials(args.input)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    hits = paired_comparisons(trials, out)
    stats = inlier_association(trials, out)
    plt.rcParams.update(
        {
            "font.size": 11,
            "text.color": ink,
            "axes.labelcolor": ink,
            "xtick.color": ink,
            "ytick.color": ink,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#a9bac6",
            "figure.facecolor": "white",
            "axes.titleweight": "bold",
        }
    )
    plot_accuracy(trials, out)
    plot_inliers(trials, stats, out)
    plot_paired(hits, out)


if __name__ == "__main__":
    main()
