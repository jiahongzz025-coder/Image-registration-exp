"""Controlled warp recovery with the existing RGB -> spectral SIFT baseline."""
import argparse
import csv
from pathlib import Path
import time

import cv2
import numpy as np
from load_data import load_rgb, load_multispectral_cube
from preprocessing import (selected_band_representation, pseudo_rgb_representation,
                           pca_representation)
from registration import detect_features, match_features, estimate_homography

SCENES = "face beads cd clay cloth flowers jelly_beans oil_painting sponges watercolors".split()
METHODS = {"selected": selected_band_representation, "pseudo": pseudo_rgb_representation,
           "pca": pca_representation}


def corners(w, h):
    return np.float64([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])


def transforms(w, h):
    """All matrices map clean RGB pixels to perturbed RGB pixels."""
    yield "identity", np.eye(3)
    yield "shift", np.float64([[1, 0, 20], [0, 1, 10], [0, 0, 1]])
    for angle, scale in [(10, 1), (30, 1), (0, 0.8), (0, 1.2)]:
        affine = cv2.getRotationMatrix2D(((w-1)/2, (h-1)/2), angle, scale)
        yield f"rot{angle}" if angle else f"scale{scale}", np.vstack([affine, [0, 0, 1]])
    c = corners(w, h).astype('float32')
    target = np.float32([[.09, .05], [.96, .1], [.99, .91], [.03, .99]]) * [w-1, h-1]
    yield "perspective", cv2.getPerspectiveTransform(c, target.astype('float32'))


def project(H, points):
    xyw = np.column_stack([points, np.ones(len(points))]) @ H.T
    z = xyw[:, 2:]
    if not np.isfinite(xyw).all() or z.min() <= 0 <= z.max():
        raise ValueError("Projective horizon crosses the evaluation region")
    return xyw[:, :2] / z


def errors(H, T, w, h):
    """Corner extrapolation plus interior error on a fixed grid in the overlap."""
    truth = np.linalg.inv(T)
    if np.linalg.matrix_rank(H) < 3:
        raise ValueError("Singular estimate")
    c = corners(w, h)
    ce = np.linalg.norm(project(H, c) - project(truth, c), axis=1).mean()
    grid = np.mgrid[0:w-1:21j, 0:h-1:21j].reshape(2, -1).T
    expected = project(truth, grid)
    keep = ((expected >= 0) & (expected <= [w-1, h-1])).all(axis=1)
    if not keep.any():
        raise ValueError("No overlap")
    ge = np.linalg.norm(project(H, grid[keep]) - expected[keep], axis=1)
    return float(ce), float(np.median(ge))


def trial(rgb, spectral, T):
    h, w = rgb.shape[:2]
    start = time.perf_counter()
    a, da = detect_features(rgb)
    b, db = detect_features(spectral)
    matches = [] if da is None or db is None or len(db) < 2 else match_features(da, db)
    H, mask = estimate_homography(a, b, matches)
    ms = 1000 * (time.perf_counter() - start)
    n = int(mask.sum()) if mask is not None else 0
    row = dict(matches=len(matches), inliers=n, ratio=n/len(matches) if matches else None,
               ms=round(ms, 3), status="too_few" if len(matches)<4 else "no_fit",
               corner_px=None, grid_px=None, **{f"ok{k}": 0 for k in (1, 3, 5)})
    if H is None or n < 4:
        return row
    try:
        ce, ge = errors(H, T, w, h)
    except (ValueError, np.linalg.LinAlgError):
        row["status"] = "invalid"
        return row
    row.update(status="fit", corner_px=ce, grid_px=ge)
    for k in (1, 3, 5):
        row[f"ok{k}"] = int(ce <= k)
    return row


def run(root, scenes):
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
                yield dict(scene=name, condition=label, representation=method,
                           **trial(warped, ref, T))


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
