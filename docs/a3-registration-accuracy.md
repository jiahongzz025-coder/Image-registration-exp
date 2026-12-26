# A3 | How well did SIFT recover a known warp?

Pseudo-RGB passed 182 of 224 trials at the 3-pixel threshold. Selected bands passed 170 and PCA passed 74. The benchmark measures recovery of a synthetic transformation. It assumes the original RGB image and spectral cube are aligned, so it cannot establish absolute alignment between two physical cameras.

## Reproduce the analysis

Run these commands from the repository root. The [recorded trials](../results/a3_full/trials.csv) and summaries are included, so this step needs no images.

    python -m pip install -r requirements.txt
    python src/test_a3.py -v
    python src/analyze_a3.py --out results/a3_reanalysis

The [analysis script](../src/analyze_a3.py) checks the trial grid, thresholds, inlier ratios and three summary tables, then writes four CSV files and three figures. The separate output directory preserves the published analysis.

## Run the benchmark from images

Extract all 32 [CAVE scenes](https://cave.cs.columbia.edu/repository/Multispectral) under `data/GAP`. For example, `flowers_ms/` contains `flowers_RGB.bmp` and `flowers_ms_01.png` through `flowers_ms_31.png`. A second nested `flowers_ms/` directory is also supported.

    python src/run_a3_full.py --check
    python src/run_a3_full.py --out results/a3_rerun
    python src/analyze_a3.py --input results/a3_rerun --out results/a3_rerun_analysis

Pass `--root PATH` to both runner commands if the dataset lives elsewhere. Compare the generated `versions.txt` with the [recorded environment](../results/a3_full/versions.txt). A separate run with OpenCV 5.1.0 yielded 181, 169 and 73 passes respectively. The tables below use the original run. The cause of the small differences across environments is unconfirmed.

## Geometry and scoring

The [benchmark](../src/a3.py) applies a known warp T to each 512 × 512 RGB image. The seven conditions are identity, translation 20 pixels right and 10 down, rotations of 10° and 30°, scaling by 0.8× and 1.2×, and a perspective warp. Rotation and scaling use the image centre. Each representation receives the same warped RGB image.

SIFT matches estimate a homography from warped RGB coordinates to spectral coordinates. The expected mapping is the inverse of T. RANSAC uses a 5-pixel threshold to classify individual matches during fitting. The primary 3-pixel criterion scores the resulting homography against the known mapping.

Corner error averages the Euclidean distances between estimated and expected positions at all four corners, including corners outside the overlap. A separate 21 × 21 grid measures error where the reference mapping lands inside the image. Median errors include only valid fits. Success rates include every trial.

## Accuracy

Each of 32 scenes contributed seven trials per method, including the unmodified control. Success requires a valid fit with a mean error across four corners at or below the threshold. The reference mapping is the inverse of the warp applied to the RGB image. The test assumes initial alignment with the spectral cube.

| Representation | Valid fits | ≤1 px | ≤3 px | ≤5 px |
|---|---:|---:|---:|---:|
| Pseudo-RGB | 217 | 104 | 182 | 197 |
| Selected bands | 213 | 104 | 170 | 191 |
| PCA | 131 | 36 | 74 | 96 |

![Threshold curves and counts by transformation](../results/a3_analysis/accuracy.png)

At 0.8× scale, 54 of 96 trials passed, the lowest total across conditions. Pseudo-RGB and selected bands each passed 22 of 32. At 10° rotation, pseudo-RGB gained six successes over selected bands (29 vs 23). At 1.2× scaling it lost two (24 vs 26). The three-pixel threshold is the primary benchmark. The one- and five-pixel results show sensitivity to that choice.

## Paired comparison

Of 224 matched scene and condition combinations, both passed 163 and both missed 35. Pseudo-RGB alone passed 19 and selected bands alone passed 7. Those extra 12 passes give a 5.36 percentage point gap.

![Difference in pass counts by scene](../results/a3_analysis/paired.png)

For each scene, subtract the two pass counts and divide by seven. Average those 32 differences. Resample entire scenes with replacement 50,000 times using seed 42 and take the 2.5th and 97.5th percentiles of the mean gaps. This preserves the paired measurements. The approximate 95% bootstrap interval for pseudo-RGB minus selected bands is +0.89 to +10.71 percentage points. The corresponding gap against PCA is +48.21 points (+33.93 to +62.50).

The separate two-sided exact sign test asks whether either method wins more often among scenes with unequal counts. Only nine scenes differentiated pseudo-RGB from selected bands. Seven wins out of nine yield p = 0.180. This test ignores the size of each win. The bootstrap uses its size. These are exploratory, unadjusted comparisons. The intervals describe sensitivity to scene composition under an exchangeable-scene assumption. CAVE is a fixed collection with related subjects, so generalization beyond it remains uncertain.

## Inlier ratio as a diagnostic

![Fit quality and errors](../results/a3_analysis/inliers.png)

Spearman rank correlations between inlier ratio and mean corner error were −0.51 for pseudo-RGB, −0.33 for selected bands and −0.25 for PCA. These describe valid fits only, with repeated measurements per scene. They do not measure out-of-sample predictive accuracy. Of 128 valid fits with at least 90% inliers, 12 missed the 3-pixel criterion. Inspect the beers scene at 0.8× scale as a failure case. Some large errors reflect extrapolation of a locally fitted model to the corners. Grid errors measure the overlapping interior separately.
