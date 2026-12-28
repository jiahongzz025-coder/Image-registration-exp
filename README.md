# RGB and hyperspectral image registration

How does the choice of spectral bands affect feature matching against an RGB reference? These experiments use 31-band CAVE scenes, OpenCV SIFT descriptors, a 0.75 nearest-neighbor ratio test and RANSAC homography estimation with a 5-pixel reprojection threshold.

![Feature matches between the balloons RGB reference and selected spectral bands](results/figures/balloons_selected_bands_matches.png)

## A1 · Comparing representations

The [balloons notebook](notebooks/01-balloons-registration.ipynb) explores three ways to reduce the cube to an image. PCA uses the first three principal components. Selected bands use 450, 550 and 700 nm. Pseudo-RGB uses 650, 550 and 450 nm in RGB order.

The [original balloons notes](results/metrics/selected_bands.txt) record 48 inliers from 56 selected-band matches. PCA produced only two matches, too few to fit a homography. The original ten-scene A1 report lacks a matching set of per-scene records in this repository.

## A2 · Robustness across ten scenes

The five sweeps contain **550 trials** including controls. Each link opens the means for each representation and parameter setting.

| RGB adjustment | Settings | Trials |
| --- | --- | ---: |
| [Rotation](results/metrics/rotation_summary.csv) | 0°, 5°, 10°, 20°, 30° | 150 |
| [Scale](results/metrics/scaling_summary.csv) | 0.7×, 0.85×, 1×, 1.15×, 1.3× | 100 |
| [Gaussian noise](results/metrics/noise_summary.csv) | σ = 0, 5, 10, 20, 30 | 100 |
| [Gaussian blur](results/metrics/blur_summary.csv) | Kernel widths of 1, 3, 5, 9, 15 pixels | 100 |
| [Brightness](results/metrics/brightness_summary.csv) | 0.5×, 0.75×, 1×, 1.25×, 1.5× | 100 |

Only the rotation sweep includes PCA. Across its five angles, pseudo-RGB yielded about 81 more matches per trial than selected bands, with nearly identical mean inlier ratios.

| Representation | Mean matches | Mean inliers | Mean inlier ratio |
| --- | ---: | ---: | ---: |
| Pseudo-RGB | 474.02 | 447.08 | 82.31% |
| Selected bands | 393.32 | 366.68 | 82.25% |
| PCA | 66.44 | 50.82 | 64.55% |

The [ten-scene summary](results/metrics/summary_results_10_scenes.csv) averages the [rotation trials](results/metrics/rotation_results.csv) across all angles. Each trial contributes equally. The inlier ratio measures the fraction of matches consistent with the fitted homography. A3 measures how closely the fitted transformation recovers a known warp.

## A3 · Registration accuracy across 32 scenes

How often does SIFT recover a known transformation within 3 pixels? Each representation faced the same 32 scenes and seven conditions. A trial passes when the mean error across the four image corners is at most 3 pixels. Failed fits count as misses.

| Representation | Passes | Success rate |
|---|---:|---:|
| Pseudo-RGB | 182/224 | 81.25% |
| Selected bands | 170/224 | 75.89% |
| PCA | 74/224 | 33.04% |

Pseudo-RGB recorded 12 more passes than selected bands, with equal pass counts on 23 of 32 scenes. A high inlier ratio alone could be misleading. Of 128 fits with at least 90% inliers, 12 missed the accuracy threshold.

![Success rates by pixel threshold and transformation](results/a3_analysis/accuracy.png)

See the [methods and reproduction instructions](docs/a3-registration-accuracy.md), [672 trials](results/a3_full/trials.csv), [benchmark runner](src/run_a3_full.py) and [geometry tests](src/test_a3.py).

## A4 · Classical matching versus pretrained LightGlue

On 224 pseudo-RGB image pairs, the RootSIFT ratio test and LightGlue each recovered 185 warps within 3 pixels. Each passed 11 pairs the other missed. The classical RootSIFT matcher took a median of 1.17 ms per pair on CPU, compared with 92.04 ms for LightGlue.

See the [paired comparison and reproduction steps](docs/a4-lightglue.md) and [trial data](results/a4/trials.csv).

## A4.1 · LightGlue on CPU and an RTX 5060 Laptop GPU

With CPU pruning disabled and the GPU flash option off, LightGlue returned the same ordered matches on **224 of 224 image pairs**. Median matching time fell from 63.01 to 18.14 ms, a **3.47× speedup**. Both configurations passed 175 pairs. With default settings, CPU passed 185 and GPU passed 177.

![Median matching times and successful registrations by LightGlue setting](results/a41_analysis/overview.png)

The timing covers matching and data transfers. SIFT extraction and RANSAC are excluded. See the [paired analysis and reproduction steps](docs/a41-device-comparison.md) for the device settings, uncertainty estimates and failure example.

## Verify the archived A2 results

From the repository root, run this with Python 3. It requires only the standard library and the checked-in CSVs.

```sh
python3 scripts/verify_results.py
```

The script checks all five summaries and the pooled rotation table. The [metrics directory](results/metrics/) also preserves an additional noise run (`registration_results.csv`) and an older aggregate (`summary_results.csv`) of uncertain provenance. Both are excluded from the trial count.

## Run the notebooks

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/check_environment.py
python -m jupyter lab
```

Place the [CAVE multispectral dataset](https://cave.cs.columbia.edu/repository/Multispectral) under `data/GAP/`. Each scene needs an RGB bitmap and 31 numbered PNG bands. For example, the [loader](src/load_data.py) expects the following paths.

```text
data/GAP/balloons_ms/balloons_ms/
    balloons_RGB.bmp
    balloons_ms_01.png
    ...
    balloons_ms_31.png
```

Open the notebooks in JupyterLab with the working directory set to `notebooks/`. Use the balloons notebook for a single scene. The [batch notebook](notebooks/02-brightness-and-examples.ipynb) runs the brightness sweep and generates [registration examples](results/figures/registration_examples/). Its export cells write to tracked result paths. Use a fresh checkout to preserve local outputs.

The current [batch runner](src/batch_experiment.py) implements brightness. The other four sweeps are available as archived trials and summaries.
