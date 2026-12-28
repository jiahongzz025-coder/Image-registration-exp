# A4 · Does LightGlue improve registration with the same SIFT features?

**LightGlue and the classical RootSIFT ratio test each passed 185 of 224 pairs (82.6%).** Both passed 174 pairs and missed 28. Each succeeded on 11 pairs the other missed.

| Matcher | Valid fits | ≤1 px | ≤3 px | ≤5 px | Median matching time on CPU |
|---|---:|---:|---:|---:|---:|
| SIFT + ratio test | 218 | 107 | 183 | 196 | 1.30 ms |
| RootSIFT + ratio test | 220 | 113 | 185 | 195 | 1.17 ms |
| RootSIFT + LightGlue | 222 | 116 | 185 | 197 | 92.04 ms |

LightGlue gained two passes over raw SIFT. The classical matcher achieved the same gain with RootSIFT normalization alone. Compared with the RootSIFT ratio test, LightGlue won four scenes, tied 25 and lost three. The paired 95% bootstrap interval for the success-rate difference ranged from −4.02 to +3.57 percentage points. The observed tie leaves room for differences in either direction.

For this CPU workload, the RootSIFT ratio test is the practical choice given the matching times. A4.1 measures GPU performance in a separate laptop run. Real camera alignment remains untested.

## Protocol

Each of the 32 CAVE scenes supplies seven [A3 conditions](a3-registration-accuracy.md). We chose pseudo-RGB after comparing representations on this same collection, so these results are exploratory. The task measures recovery of known synthetic warps.

OpenCV detects SIFT features once per image. We keep up to 1,024 keypoints ranked by response to bound CPU memory. Each matcher receives the same locations. We rerun the classical baseline because the cap and ordering can change A3 results.

1. **SIFT + ratio test** uses the raw descriptors and Lowe’s 0.75 threshold.
2. **RootSIFT + ratio test** changes only descriptor normalization.
3. **RootSIFT + LightGlue** uses the same normalized descriptors as step 2 with pretrained SIFT weights. LightGlue also receives scales, orientations in radians and image dimensions.

The primary comparison is 3 versus 2. All arms use the same 5-pixel RANSAC setting and inverse-warp reference. A pass requires a valid fit with mean corner error at most 3 pixels. Failed fits count as misses. For each comparison we resample 32 entire scenes with replacement 50,000 times (seed 42) and take percentile intervals for the paired difference. These intervals reflect sensitivity to the mix of scenes in CAVE.

## Reproduce

Read the [recorded trials](../results/a4/trials.csv) without installing the neural network or downloading images. Run from the repository root.

    python -m pip install -r requirements.txt
    python src/analyze_a4.py

For a new run, use the [A3 dataset layout](a3-registration-accuracy.md). Install in a separate environment with Git available. The first run downloads the pretrained SIFT checkpoint. CPU is the default.

    python -m pip install -r requirements-a4.txt
    python -m unittest discover -s src -p "test_a*.py"
    python src/a4.py --scenes flowers --out results/a4_local/pilot.csv
    python src/a4.py --all --out results/a4_local/trials.csv
    python src/analyze_a4.py results/a4_local/trials.csv

The recorded CPU run used Python 3.12, PyTorch 2.16.0+cpu (two threads), torchvision 0.29.2+cpu, Kornia 0.10.0, OpenCV 5.1.0 (one thread), NumPy 2.3.5 and pandas 2.2.3. [LightGlue](https://github.com/cvg/LightGlue) is pinned in [requirements-a4.txt](../requirements-a4.txt). No model was trained on CAVE.

Matching time includes input packing and result conversion for LightGlue. It excludes image loading, SIFT extraction, descriptor normalization, model loading and RANSAC. Timings come from a single run in fixed method order and depend on hardware.

See [A4.1 device comparison](a41-device-comparison.md) for paired pruning and CUDA attention experiments.
