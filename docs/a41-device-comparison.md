# A4.1 · Why do CPU and CUDA match different points?

On this laptop, **CPU point pruning made the largest difference to registration accuracy**. Enabling pruning changed the correspondence set on 200 of 224 pairs. It turned 15 misses into passes and five passes into misses. The GPU flash option changed 33 sets and gained two passes.

## Results

Each row covers the same 32 CAVE scenes and seven synthetic transformations. The experiment uses pseudo-RGB, a cap of 1,024 SIFT features per image and pretrained LightGlue. A pass requires a valid homography with mean corner error at most 3 pixels. Failed fits count as misses.

| LightGlue configuration | Valid fits | Passes | Pass rate | Median matching time |
|---|---:|---:|---:|---:|
| CPU default | 222 | 185 | 82.59% | 58.60 ms |
| CPU without pruning | 222 | 175 | 78.13% | 63.01 ms |
| GPU without flash | 222 | 175 | 78.13% | 18.14 ms |
| GPU default | 222 | 177 | 79.02% | 18.96 ms |

![Latency and 3-pixel pass counts across four configurations](../results/a41_analysis/overview.png)

**Default settings.** CPU passed 13 pairs that GPU missed, and GPU passed five that CPU missed. The difference was 3.57 percentage points in favour of CPU (95% interval 0.45 to 6.70). The defaults use different computational paths, so this comparison alone cannot isolate the effect of hardware.

**Within each device.** Enabling CPU pruning increased the pass rate by 4.46 points (0.89 to 8.48). Enabling the GPU flash option increased it by 0.89 points (0.00 to 2.23). The observed difference between defaults equals 4.46 minus 0.89 points. The design does not estimate interactions between pruning and flash.

**Comparing matching times at equal outputs.** With CPU pruning disabled and the GPU flash option off, the runner recorded zero differences in match indices, ordering, stopping layers or pass decisions across all 224 pairs. The GPU was faster on every pair. The ratio of median times was **3.47×** (2.72× to 4.88×), a 71.2% reduction. The comparison logs record set overlap and order flags rather than the raw indices. Agreement here does not guarantee identical floating-point scores.

![All 224 pairs fall below the equal-time line](../results/a41_analysis/paired.png)

Each dot represents one scene and transformation. Both axes use logarithmic scales. The [recorded environment](../results/a41/environment.txt) used an RTX 5060 Laptop GPU, Windows 11, PyTorch 2.9.1 and CUDA 12.8. CPU inference used two PyTorch threads. A4's earlier CPU benchmark ran in a different environment and used a different timing protocol.

## Statistical analysis

The [summary table](../results/a41_analysis/summary.csv) reports medians of per-pair median times. In the [six paired comparisons](../results/a41_analysis/paired.csv), the pass-rate gap is first minus second in percentage points. The time ratio divides the first median by the second. The analysis recomputes both statistics on 50,000 bootstrap samples of 32 scenes drawn with replacement, retaining all seven conditions and four configurations together (seed 42).

The 95% intervals use the 2.5th and 97.5th percentiles. They describe sensitivity to scene composition under an exchangeable-scene assumption. They do not cover variation across laptops or sessions. Comparisons are exploratory and unadjusted. CAVE contains related scenes and these tests measure synthetic warp recovery.

## Reproduce the report

Run from the repository root with the base dependencies. The analysis uses the archived [896 trial rows](../results/a41/trials.csv) and [1,344 pairwise comparisons](../results/a41/differences.csv). No GPU, model weights or image downloads are needed.

    python -m pip install -r requirements.txt
    python src/test_analyze_a41.py
    python src/analyze_a41.py --out results/a4_local/report41

The script checks the full grid, repeated timings, match totals, threshold flags and paired outcomes. It writes two CSV files and two figures. All 896 rows had stable ordered matches across three timed repeats.

## Run the benchmark on new hardware

Use the [A4 environment and dataset](a4-lightglue.md) with a CUDA build of PyTorch. The default pilot uses the strawberries scene. The full run evaluates four settings on each of the same 224 image pairs.

    python src/a41.py --out results/a4_local/pilot41
    python src/a41.py --all --out results/a4_local/full41
    python src/analyze_a41.py --input results/a4_local/full41 --out results/a4_local/new_report41

Use `--cpu-only` for the two CPU settings. The report script requires all four settings and all 32 scenes. Each run writes trials.csv and differences.csv in the selected folder. Use separate output folders to preserve earlier runs.

| Comparison | Question |
|---|---|
| cpu_default vs cpu_no_prune | What changes when CPU point pruning is disabled? |
| gpu_no_flash vs gpu_default | What changes when LightGlue's CUDA flash option is enabled? |
| cpu_no_prune vs gpu_no_flash | What differences persist with pruning inactive and the CUDA flash option off? |
| cpu_default vs gpu_default | How do the original A4 configurations compare? |

In the [pinned LightGlue implementation](https://github.com/cvg/LightGlue/blob/5a650c444718caffc2669dc0094cde908f42dd73/lightglue/lightglue.py), pruning requires a point count strictly above the device threshold. CPU uses −1, CUDA uses 1,024 and CUDA with flash support uses 1,536. A4 caps each image at 1,024. Neither GPU configuration can prune points. The flash option changes the attention path and can change precision. It does not identify the kernel selected by PyTorch. Early stopping remains active in all configurations. Differences in stopping layer are recorded.

## Reading the output

The runner extracts SIFT and computes RootSIFT once per input, then rotates configuration order across pairs. Each measurement includes packing, device transfer, model inference, returning match indices to CPU and conversion to OpenCV matches. It excludes feature extraction, normalization and RANSAC. Each setting gets one warm-up per pair, then three timed runs with explicit CUDA synchronization. Use --repeats to change this count. The reported time is the median of per-pair medians.

The first measured prediction determines the registration score. An unstable flag means match indices or their order differed across measured repeats. A changed pair has different sets of (query, target) matches even if their counts agree. Order-only differences are tracked separately because the same RANSAC seed can select different correspondences after reordering. The only_first, only_second and shared columns count correspondences. The first_pass_only and second_pass_only columns compare the 3-pixel outcome.

## Example

On the 30° strawberries pair, a CPU run with PyTorch 2.9.1 kept 157 matches with pruning. Disabling pruning retained those 157 and added two. Both runs stopped at layer seven. RANSAC reported 156 versus 136 inliers and mean corner error changed from 0.479 to 14.933 pixels. The change in consensus is larger than the change in match count. Establishing the influence of each new match separately would require further tests.
