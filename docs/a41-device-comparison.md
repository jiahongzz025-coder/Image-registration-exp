# A4.1 · Why do CPU and CUDA match different points?

Use the [A4 environment and dataset](a4-lightglue.md) with a CUDA build of PyTorch. The default pilot uses the strawberries scene. The full run evaluates four settings on each of the same 224 image pairs.

    python src/a41.py --out results/a4_local/pilot41
    python src/a41.py --all --out results/a4_local/full41

Use --cpu-only for the two CPU settings. Each run writes trials.csv and differences.csv in the selected folder. Use separate output folders to preserve earlier runs.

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
