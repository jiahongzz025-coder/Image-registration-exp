"""A4.1 paired LightGlue diagnostics. Reuse identical A4 features across settings."""

import argparse
from itertools import combinations
from pathlib import Path
from statistics import median
from time import perf_counter

import cv2
import pandas as pd
import torch
from lightglue import LightGlue
from lightglue.sift import sift_to_rootsift

from a4 import feature_pairs, pack, score
from run_a3_full import SCENES

# With the 1024 point cap neither CUDA setting reaches the pruning threshold.
CONFIGS = {
    "cpu_default": ("cpu", {}),
    "cpu_no_prune": ("cpu", {"width_confidence": -1}),
    "gpu_no_flash": ("cuda", {"flash": False}),
    "gpu_default": ("cuda", {}),
}


def difference(first, second):
    a, b = set(first), set(second)
    return {
        "only_first": len(a - b),
        "only_second": len(b - a),
        "shared": len(a & b),
        "changed": int(a != b),
        "order_only": int(a == b and first != second),
    }


def measure(model, device, left, right, size, repeats):
    def sync():
        if device == "cuda":
            torch.cuda.synchronize()

    def predict():
        result = model(
            {"image0": pack(*left, size, device), "image1": pack(*right, size, device)}
        )
        pairs = [tuple(pair) for pair in result["matches"][0].cpu().tolist()]
        matches = [cv2.DMatch(i, j, 0.0) for i, j in pairs]
        return pairs, matches, int(result["stop"])

    # Warm up at the actual input size. Score the first measured prediction.
    predict()
    times = []
    unstable = False
    for i in range(repeats):
        sync()
        start = perf_counter()
        current = predict()
        sync()
        times.append((perf_counter() - start) * 1000)
        if i == 0:
            first = current
        elif current[0] != first[0]:
            unstable = True
    return (*first, times, unstable)


def run(root, scenes, models, repeats):
    rows = []
    differences = []
    names = list(models)
    for index, (scene, label, left, right, T, size) in enumerate(
        feature_pairs(root, scenes)
    ):
        key = {"scene": scene, "condition": label}
        a, b = left[0], right[0]
        if max(len(a), len(b)) > 1024:
            raise ValueError("Check CUDA pruning thresholds before increasing the cap")
        enough = min(len(a), len(b)) >= 4
        if enough:
            x, y = [
                (pts, sift_to_rootsift(torch.from_numpy(desc)).numpy())
                for pts, desc in (left, right)
            ]
        results = {}
        offset = index % len(names)
        for name in names[offset:] + names[:offset]:
            device, kwargs = CONFIGS[name]
            # LightGlue construction can change PyTorch's process-wide Flash SDP setting.
            if device == "cuda":
                torch.backends.cuda.enable_flash_sdp(kwargs.get("flash", True))
            if enough:
                pairs, matches, stop, times, unstable = measure(
                    models[name], device, x, y, size, repeats
                )
            else:
                pairs, matches, stop, times, unstable = [], [], 0, [], False
            stats = score(a, b, matches, T, size)
            rows.append(
                {
                    **key,
                    "config": name,
                    "n0": len(a),
                    "n1": len(b),
                    "stop": stop,
                    "unstable": unstable,
                    "median_ms": median(times) if times else None,
                    **{f"ms_{i + 1}": t for i, t in enumerate(times)},
                    **stats,
                }
            )
            results[name] = (pairs, stats["ok3"], stop)
        for first, second in combinations(names, 2):
            p, u, s = results[first]
            q, v, t = results[second]
            differences.append(
                {
                    **key,
                    "first": first,
                    "second": second,
                    **difference(p, q),
                    "stop_changed": int(s != t),
                    "first_pass_only": int(u > v),
                    "second_pass_only": int(v > u),
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(differences)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/GAP"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--repeats", type=int, default=3)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--scenes", nargs="+", choices=SCENES, default=["fake_and_real_strawberries"]
    )
    selection.add_argument("--all", action="store_true")
    args = parser.parse_args()
    scenes = SCENES if args.all else args.scenes
    if len(set(scenes)) != len(scenes) or args.repeats < 1:
        parser.error("Use unique scenes and a positive repeat count")
    if not args.cpu_only and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Activate hsi_gpu or use --cpu-only")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.manual_seed(42)
    models = {
        name: LightGlue(features="sift", **kwargs).eval().to(device)
        for name, (device, kwargs) in CONFIGS.items()
        if device == "cpu" or not args.cpu_only
    }
    trials, diffs = run(args.root, scenes, models, args.repeats)
    if (
        len(trials) != 7 * len(scenes) * len(models)
        or trials.duplicated(["scene", "condition", "config"]).any()
    ):
        raise ValueError("Invalid trial grid")
    args.out.mkdir(parents=True, exist_ok=True)
    trials.to_csv(args.out / "trials.csv", index=False)
    diffs.to_csv(args.out / "differences.csv", index=False)
    print(
        trials.groupby("config")
        .agg(
            trials=("ok3", "size"),
            passes=("ok3", "sum"),
            median_ms=("median_ms", "median"),
            unstable=("unstable", "sum"),
        )
        .to_string()
    )
    print(
        diffs.groupby(["first", "second"])[
            [
                "changed",
                "order_only",
                "stop_changed",
                "first_pass_only",
                "second_pass_only",
            ]
        ]
        .sum()
        .to_string()
    )


if __name__ == "__main__":
    main()
