"""Run the full CAVE experiment alongside the ten-scene pilot. Run from repo root."""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import sys

import pandas as pd
import sklearn
from a3 import METHODS, transforms, run, cv2, np

SCENES = """balloons
beads
cd
chart_and_stuffed_toy
clay
cloth
egyptian_statue
face
fake_and_real_beers
fake_and_real_food
fake_and_real_lemon_slices
fake_and_real_lemons
fake_and_real_peppers
fake_and_real_strawberries
fake_and_real_sushi
fake_and_real_tomatoes
feathers
flowers
glass_tiles
hairs
jelly_beans
oil_painting
paints
photo_and_face
pompoms
real_and_fake_apples
real_and_fake_peppers
sponges
stuffed_toys
superballs
thread_spools
watercolors""".split()


def compare_pilot(path):
    # The seven PCA corner errors from the original Flowers pilot, in pixels.
    reference = pd.Series({"identity":6.832296, "shift":1.746026, "rot10":2.164011,
        "rot30":2.890104, "scale0.8":3.427822, "scale1.2":3.238380,
        "perspective":3.097278}, name="reference_px")
    pilot = pd.read_csv(path)
    rows = pilot[(pilot.scene=="flowers") & (pilot.representation=="pca")]
    if len(rows)!=7 or set(rows.condition)!=set(reference.index):
        raise ValueError("Expected all seven Flowers PCA conditions")
    table = reference.to_frame().join(rows.set_index("condition")[["corner_px","ok3"]])
    table["different_pass"] = table.reference_px.le(3).ne(table.ok3.eq(1))
    print(table.round(4).to_string())


def check(root):
    missing = []
    for scene in SCENES:
        folder = root / (scene + "_ms")
        if (folder / folder.name).is_dir():
            folder /= folder.name
        names = [scene+"_RGB.bmp"] + [f"{scene}_ms_{i:02}.png" for i in range(1, 32)]
        absent = [folder / name for name in names if not (folder / name).is_file()]
        if absent:
            missing.append(f"{len(absent)} missing, first: {absent[0]}")
    if missing:
        raise SystemExit("\n".join(missing))
    print("Found all 32 RGB files and 992 bands.")


def one(args):
    root, scene = args
    return list(run(root, [scene]))


def summarize(d, out):
    expected = set(product(SCENES, dict(transforms(512, 512)), METHODS))
    keys = ["scene", "condition", "representation"]
    if len(d)!=672 or set(d[keys].itertuples(index=False, name=None))!=expected:
        raise ValueError("Missing, duplicate or unexpected trial")
    if not d.status.eq("fit").equals(d.corner_px.notna()):
        raise ValueError("Invalid fit record")
    for k in (1, 3, 5):
        if not d[f"ok{k}"].eq(d.corner_px.le(k)).all():
            raise ValueError("Threshold mismatch")
    out.mkdir(exist_ok=True, parents=True)
    d.to_csv(out/"trials.csv", index=False)
    for fields in [["representation"], ["scene","representation"], ["condition","representation"]]:
        summary = d.groupby(fields).agg(trials=("scene","size"),fits=("corner_px","count"),
            within1=("ok1","sum"),within3=("ok3","sum"),within5=("ok5","sum"),
            median_corner_fit_px=("corner_px","median"),median_grid_fit_px=("grid_px","median"),
            median_ms=("ms","median"))
        summary["success3_pct"] = 100*summary.within3/summary.trials
        summary.to_csv(out/(fields[0]+".csv"))
        if len(fields)==1:
            print(summary.round(3).to_string())
    versions = f"Python {sys.version}\nOpenCV {cv2.__version__}\nNumPy {np.__version__}\nscikit-learn {sklearn.__version__}\npandas {pd.__version__}\n"
    (out/"versions.txt").write_text(versions, encoding="utf-8")
    print("Validated 672 trials in", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data/GAP"))
    parser.add_argument("--out", type=Path, default=Path("results/a3_full"))
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--pilot", type=Path, help="Optional local flowers_pilot.csv")
    args = parser.parse_args()
    if args.pilot:
        compare_pilot(args.pilot)
    check(args.root)
    if args.check:
        sys.exit()
    jobs = [(args.root, scene) for scene in SCENES]
    if args.workers == 1:
        groups = list(map(one, jobs))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            groups = list(pool.map(one, jobs))
    summarize(pd.DataFrame([r for group in groups for r in group]), args.out)
