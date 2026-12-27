"""Compare classical and learned matching on the same pseudo-RGB image pairs."""

import argparse
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import pandas as pd
import torch
from lightglue import LightGlue
from lightglue.sift import sift_to_rootsift

from a3 import errors, transforms
from load_data import load_multispectral_cube, load_rgb
from preprocessing import pseudo_rgb_representation
from registration import detect_features, estimate_homography, match_features
from run_a3_full import SCENES

METHODS = ("sift_ratio", "rootsift_ratio", "rootsift_lightglue")


def extract(image, limit=1024):
    points, d = detect_features(image)
    if d is None:
        return [], np.empty((0, 128), dtype=np.float32)
    order = np.argsort([-k.response for k in points], kind="stable")[:limit]
    return [points[i] for i in order], d[order]


def pack(points, root, size, device):
    """OpenCV pixel centres, keypoint sizes and orientations in radians."""
    return {
        k: torch.as_tensor(v, dtype=torch.float32, device=device)[None]
        for k, v in {
            "image_size": size,
            "keypoints": [p.pt for p in points],
            "scales": [p.size for p in points],
            "oris": np.deg2rad([p.angle for p in points]),
            "descriptors": root,
        }.items()
    }


def score(a, b, matches, T, size):
    cv2.setRNGSeed(42)
    H, mask = estimate_homography(a, b, matches)
    count = int(mask.sum()) if mask is not None else 0
    result = {
        "matches": len(matches),
        "inliers": count,
        "status": "too_few" if len(matches) < 4 else "no_fit",
        "corner_px": None,
        "grid_px": None,
        "ok1": 0,
        "ok3": 0,
        "ok5": 0,
    }
    if H is None or count < 4:
        return result
    try:
        corner, grid = errors(H, T, *size)
    except (ValueError, np.linalg.LinAlgError):
        result["status"] = "invalid"
        return result
    result.update(status="fit", corner_px=corner, grid_px=grid)
    for k in (1, 3, 5):
        result[f"ok{k}"] = int(corner <= k)
    return result


def compare(left, right, T, size, model, device):
    a, x = left
    b, y = right
    enough = min(len(a), len(b)) >= 4
    if enough:
        rx, ry = [sift_to_rootsift(torch.from_numpy(d)).numpy() for d in (x, y)]
    for method in METHODS:
        start = perf_counter()
        if not enough:
            matches = []
        elif method == "rootsift_lightglue":
            inputs = {
                "image0": pack(a, rx, size, device),
                "image1": pack(b, ry, size, device),
            }
            pairs = model(inputs)["matches"][0].cpu().tolist()
            matches = [cv2.DMatch(int(i), int(j), 0.0) for i, j in pairs]
        else:
            matches = (
                match_features(x, y)
                if method == "sift_ratio"
                else match_features(rx, ry)
            )
        elapsed = (perf_counter() - start) * 1000
        yield dict(
            method=method,
            n0=len(a),
            n1=len(b),
            match_ms=round(elapsed, 3),
            **score(a, b, matches, T, size),
        )


def feature_pairs(root, scenes):
    for scene in scenes:
        folder = root / (scene + "_ms")
        if (folder / folder.name).is_dir():
            folder /= folder.name
        rgb = load_rgb(folder, scene)[:, :, :3]
        cube = load_multispectral_cube(folder, scene).squeeze()
        h, w = rgb.shape[:2]
        if cube.shape != (h, w, 31):
            raise ValueError(f"{scene}: expected aligned RGB and 31 bands")
        ref = extract(pseudo_rgb_representation(cube))
        for label, T in transforms(w, h):
            left = extract(cv2.warpPerspective(rgb, T, (w, h)))
            yield scene, label, left, ref, T, (w, h)
        print(scene, flush=True)


def run(root, scenes, model, device):
    for scene, label, left, ref, T, size in feature_pairs(root, scenes):
        for row in compare(left, ref, T, size, model, device):
            yield dict(scene=scene, condition=label, **row)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/GAP"))
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--scenes", nargs="+", choices=SCENES, default=["flowers"])
    selection.add_argument("--all", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    scenes = SCENES if args.all else args.scenes
    if len(set(scenes)) != len(scenes):
        parser.error("Duplicate scenes")
    torch.manual_seed(42)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    model = LightGlue(features="sift").eval().to(args.device)
    frame = pd.DataFrame(run(args.root, scenes, model, args.device))
    if (
        len(frame) != len(scenes) * 7 * len(METHODS)
        or frame.duplicated(["scene", "condition", "method"]).any()
    ):
        raise ValueError("Invalid trial grid")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out, index=False)
    print(
        frame.groupby("method").agg(
            trials=("ok3", "size"),
            within3=("ok3", "sum"),
            median_ms=("match_ms", "median"),
        )
    )


if __name__ == "__main__":
    main()
