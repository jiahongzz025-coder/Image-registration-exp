# A3 | How well did SIFT recover a known warp?

Pseudo-RGB passed 182 of 224 trials at the 3-pixel threshold. Selected bands passed 170 and PCA passed 74. For the learned matcher comparison, keep pseudo-RGB as the primary representation and selected bands as a sensitivity check.

## Reproduce the analysis

Extract at the repository root. This package contains the script and analysis outputs. It reads the existing Windows run from results/a3_full and leaves those files intact. Use the original A3_my_results.zip to restore the five input files to that folder if needed. From the project root, run the following in the hsi_registration environment.

    python -m pip install numpy pandas scipy matplotlib
    python src/analyze_a3.py

The script verifies the full grid, recorded thresholds, inlier ratios and three summaries before writing four CSV files and three figures to results/a3_analysis. The numbers in this note describe the uploaded run. The script regenerates plots and tables for subsequent runs.

## Accuracy

Each of 32 scenes contributed seven trials per method, including the unmodified control. Success requires a valid fit with a mean error across four corners at or below the threshold. The reference mapping is the inverse of the warp applied to the RGB image. The test assumes initial alignment with the spectral cube.

| Representation | Valid fits | ≤1 px | ≤3 px | ≤5 px |
|---|---:|---:|---:|---:|
| Pseudo-RGB | 217 | 104 | 182 | 197 |
| Selected bands | 213 | 104 | 170 | 191 |
| PCA | 131 | 36 | 74 | 96 |

![Threshold curves and counts by transformation](results/a3_analysis/accuracy.png)

At 0.8× scale, 54 of 96 trials passed, the lowest total across conditions. Pseudo-RGB and selected bands each passed 22 of 32. At 10° rotation, pseudo-RGB gained six successes over selected bands (29 vs 23). At 1.2× scaling it lost two (24 vs 26). The three-pixel threshold is the primary benchmark. The one- and five-pixel results show sensitivity to that choice.

## Paired comparison

Of 224 matched scene and condition combinations, both passed 163 and both missed 35. Pseudo-RGB alone passed 19 and selected bands alone passed 7. Those extra 12 passes give a 5.36 percentage point gap.

![Difference in pass counts by scene](results/a3_analysis/paired.png)

For each scene, subtract the two pass counts and divide by seven. Average those 32 differences. Resample entire scenes with replacement 50,000 times using seed 42 and take the 2.5th and 97.5th percentiles of the mean gaps. This preserves the paired measurements. The approximate 95% bootstrap interval for pseudo-RGB minus selected bands is +0.89 to +10.71 percentage points. The corresponding gap against PCA is +48.21 points (+33.93 to +62.50).

The separate two-sided exact sign test asks whether either method wins more often among scenes with unequal counts. Only nine scenes differentiated pseudo-RGB from selected bands. Seven wins out of nine yield p = 0.180. This test ignores the size of each win. The bootstrap uses its size. These are exploratory, unadjusted comparisons. The intervals describe sensitivity to scene composition under an exchangeable-scene assumption. CAVE is a fixed collection with related subjects, so generalization beyond it remains uncertain.

## Inlier ratio as a diagnostic

![Fit quality and errors](results/a3_analysis/inliers.png)

Spearman rank correlations between inlier ratio and mean corner error were −0.51 for pseudo-RGB, −0.33 for selected bands and −0.25 for PCA. These describe valid fits only, with repeated measurements per scene. They do not measure out-of-sample predictive accuracy. Of 128 valid fits with at least 90% inliers, 12 missed the 3-pixel criterion. Inspect the beers scene at 0.8× scale as a failure case. Some large errors reflect extrapolation of a locally fitted model to the corners. Grid errors measure the overlapping interior separately.

## A4 comparison

Use the same 224 pseudo-RGB pairs with identical SIFT features, coordinates, and a shared RANSAC procedure. Compare nearest-neighbour matching against pretrained LightGlue. Save model versions and preprocessing details. Count failures, score the same thresholds, and compare paired scene differences. Retain a separate controlled baseline if the LightGlue extractor changes descriptor normalization. These results measure synthetic warp recovery only. Real stereo or camera calibration claims require independent evaluation.
