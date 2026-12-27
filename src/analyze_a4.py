"""Validate the full A4 grid and compare paired success rates."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from a3 import transforms
from run_a3_full import SCENES

RAW, ROOT, LEARNED = "sift_ratio", "rootsift_ratio", "rootsift_lightglue"


def summarize(df):
    keys = ["scene", "condition", "method"]
    grid = set(product(SCENES, dict(transforms(512, 512)), (RAW, ROOT, LEARNED)))
    if (
        df.duplicated(keys).any()
        or set(df[keys].itertuples(index=False, name=None)) != grid
    ):
        raise ValueError("Expected exactly one result per scene, condition and matcher")
    if (df.groupby(keys[:2])[["n0", "n1"]].nunique() != 1).any().any():
        raise ValueError("Feature counts changed between matchers")
    fit = df.status.eq("fit")
    if (
        (fit != np.isfinite(df.corner_px)).any()
        or (df.inliers > df.matches).any()
        or (fit & (df.inliers < 4)).any()
    ):
        raise ValueError("Inconsistent fit")
    for k in (1, 3, 5):
        if not (df[f"ok{k}"] == (fit & (df.corner_px <= k))).all():
            raise ValueError("Inconsistent threshold")
    totals = df.groupby("method").agg(
        trials=("ok3", "size"),
        fits=("corner_px", "count"),
        within1=("ok1", "sum"),
        within3=("ok3", "sum"),
        within5=("ok5", "sum"),
        median_match_ms=("match_ms", "median"),
    )
    hits = df.groupby(["scene", "method"]).ok3.sum().unstack()
    draws = np.random.default_rng(42).integers(0, len(hits), size=(50000, len(hits)))
    rows = []
    for first, second in [(LEARNED, ROOT), (ROOT, RAW), (LEARNED, RAW)]:
        diff = (hits[first] - hits[second]).to_numpy()
        lo, hi = np.percentile(diff[draws].mean(axis=1) * 100 / 7, [2.5, 97.5])
        rows.append(
            [
                first,
                second,
                diff.mean() * 100 / 7,
                lo,
                hi,
                (diff > 0).sum(),
                (diff == 0).sum(),
                (diff < 0).sum(),
            ]
        )
    pairs = pd.DataFrame(
        rows,
        columns=[
            "first",
            "second",
            "gap_pp",
            "low95",
            "high95",
            "wins",
            "ties",
            "losses",
        ],
    )
    return totals, pairs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "trials", type=Path, nargs="?", default=Path("results/a4/trials.csv")
    )
    totals, pairs = summarize(pd.read_csv(parser.parse_args().trials))
    print(totals.to_string())
    print(pairs.round(3).to_string(index=False))
