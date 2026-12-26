"""Controlled warp recovery with the existing RGB -> spectral SIFT baseline."""

from __future__ import annotations

import argparse
import csv
import time
from collections.abc import Iterable, Iterator
from pathlib import Path

import cv2
import numpy as np

from load_data import load_multispectral_cube, load_rgb
from preprocessing import (
    pca_representation,
    pseudo_rgb_representation,
    selected_band_representation,
)
from registration import detect_features, estimate_homography, match_features

SCENES = [
    "face",
    "beads",
    "cd",
    "clay",
    "cloth",
    "flowers",
    "jelly_beans",
    "oil_painting",
    "sponges",
    "watercolors",
]
METHODS = {
    "selected": selected_band_representation,
    "pseudo": pseudo_rgb_representation,
    "pca": pca_representation,
}


def corners(w: int, h: int) -> np.ndarray:
    """Pixel centres in clockwise order, starting at the top left."""
    return np.float64([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])


def transforms(w: int, h: int) -> Iterator[tuple[str, np.ndarray]]:
    """All matrices map clean RGB pixels to perturbed RGB pixels."""
    yield "identity", np.eye(3)
    yield "shift", np.float64([[1, 0, 20], [0, 1, 10], [0, 0, 1]])
    for angle, scale in [(10, 1), (30, 1), (0, 0.8), (0, 1.2)]:
        affine = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), angle, scale)
        yield (
            f"rot{angle}" if angle else f"scale{scale}",
            np.vstack([affine, [0, 0, 1]]),
        )
    c = corners(w, h).astype("float32")
    target = np.float32([[0.09, 0.05], [0.96, 0.1], [0.99, 0.91], [0.03, 0.99]]) * [
        w - 1,
        h - 1,
    ]
    yield "perspective", cv2.getPerspectiveTransform(c, target.astype("float32"))


def project(H: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Map an N x 2 array to Cartesian coordinates, rejecting horizon crossings."""
    xyw = np.column_stack([points, np.ones(len(points))]) @ H.T
    z = xyw[:, 2:]
    if not np.isfinite(xyw).all() or z.min() <= 0 <= z.max():
        raise ValueError("Projective horizon crosses the evaluation region")
    return xyw[:, :2] / z


def errors(H: np.ndarray, T: np.ndarray, w: int, h: int) -> tuple[float, float]:
    """Corner extrapolation plus interior error on a fixed grid in the overlap."""
    truth = np.linalg.inv(T)
    if np.linalg.matrix_rank(H) < 3:
        raise ValueError("Singular estimate")
    c = corners(w, h)
    ce = np.linalg.norm(project(H, c) - project(truth, c), axis=1).mean()
    grid = np.mgrid[0 : w - 1 : 21j, 0 : h - 1 : 21j].reshape(2, -1).T
    expected = project(truth, grid)
    keep = ((expected >= 0) & (expected <= [w - 1, h - 1])).all(axis=1)
    if not keep.any():
        raise ValueError("No overlap")
    ge = np.linalg.norm(project(H, grid[keep]) - expected[keep], axis=1)
    return float(ce), float(np.median(ge))


def trial(rgb: np.ndarray, spectral: np.ndarray, T: np.ndarray) -> dict:
    """Estimate RGB-to-spectral geometry. Use T only after fitting to score it."""
    h, w = rgb.shape[:2]
    start = time.perf_counter()
    rgb_points, rgb_descriptors = detect_features(rgb)
    spectral_points, spectral_descriptors = detect_features(spectral)
    matches = (
        []
        if rgb_descriptors is None
        or spectral_descriptors is None
        or len(spectral_descriptors) < 2
        else match_features(rgb_descriptors, spectral_descriptors)
    )
    H, mask = estimate_homography(rgb_points, spectral_points, matches)
    ms = 1000 * (time.perf_counter() - start)
    inlier_count = int(mask.sum()) if mask is not None else 0
    row = dict(
        matches=len(matches),
        inliers=inlier_count,
        ratio=inlier_count / len(matches) if matches else None,
        ms=round(ms, 3),
        status="too_few" if len(matches) < 4 else "no_fit",
        corner_px=None,
        grid_px=None,
        **{f"ok{k}": 0 for k in (1, 3, 5)},
    )
    if H is None or inlier_count < 4:
        return row
    try:
        corner_error, grid_error = errors(H, T, w, h)
    except (ValueError, np.linalg.LinAlgError):
        row["status"] = "invalid"
        return row
    row.update(status="fit", corner_px=corner_error, grid_px=grid_error)
    for k in (1, 3, 5):
        row[f"ok{k}"] = int(corner_error <= k)
    return row


def run(root: Path, scenes: Iterable[str]) -> Iterator[dict]:
    """Share each warped RGB image across all three representations."""
    cv2.setNumThreads(1)
    cv2.setRNGSeed(42)
    np.random.seed(42)
    for name in scenes:
        print(name, flush=True)
        folder = root / (name + "_ms")
        if (folder / folder.name).is_dir():
            folder = folder / folder.name
        rgb = load_rgb(folder, name)[:, :, :3]
        cube = load_multispectral_cube(folder, name).squeeze()
        h, w = rgb.shape[:2]
        if cube.shape != (h, w, 31):
            raise ValueError(f"{name}: expected aligned RGB and 31 bands")
        images = {m: fn(cube) for m, fn in METHODS.items()}
        for label, T in transforms(w, h):
            warped = cv2.warpPerspective(rgb, T, (w, h))
            for method, ref in images.items():
                yield dict(
                    scene=name,
                    condition=label,
                    representation=method,
                    **trial(warped, ref, T),
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data/GAP"))
    parser.add_argument("--scenes", nargs="+", default=SCENES)
    parser.add_argument("--out", type=Path, default=Path("results/a3/trials.csv"))
    args = parser.parse_args()
    rows = list(run(args.root, args.scenes))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for method in METHODS:
        group = [r for r in rows if r["representation"] == method]
        print(method, sum(r["ok3"] for r in group), "/", len(group), "within 3 px")
