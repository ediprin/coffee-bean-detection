# Auliya Two-Stage ROI coordinate correction

## Scope

The original [Fold A validation](AULIYA_SNI21_IMPROVEMENT_RESULTS_2026-12-17.md) and [Group A evaluation](AULIYA_GROUP_A_ONESHOT_RESULT_2026-12-17.md) used the previous crop implementation. Their metrics are historical. A new Group A evaluation would be a post-hoc audit. Do not pool the two versions or use Group A to select settings. No new dataset scores are reported here.

Both validation pipelines and both group evaluators now call [predicted_roi_batch](../src/coffee_detector/auliya_roi_classifier.py). The detector, score fusion, GT-polygon training inputs and stored predictions are unchanged. A matching trained classifier can be re-evaluated without training.

## Coordinate contract

The detector emits boxes in padded input pixels. [CommonMaskGridValidator](../src/coffee_detector/auliya_mask2.py) uses [process_mask](https://github.com/ultralytics/ultralytics/blob/v8.4.210/ultralytics/utils/ops.py) at prototype resolution. Previously a network-pixel box indexed a smaller mask directly. An empty slice silently disabled background suppression. In v3 the same units mismatch affected the contour fill ratio.

For an original RGB pixel column x, select mask column `floor(((x + 0.5) * gain_x + pad_x) * mask_width / input_width)`. Apply the corresponding vertical mapping independently. Ultralytics supplies `((gain_y, gain_x), (pad_x, pad_y))`. Sampling the clipped RGB context avoids stretching the letterbox border into the crop. The v3 contour denominator uses the network box scaled into mask pixels. The v2 geometry still uses the source-resolution box. Genuine empty masks retain the RGB fallback.

## Validation

1. Open [Fold A ROI v2](../notebooks/Auliya_Two_Stage_ROI_V2_Colab.ipynb) for each existing seed (0, 1, 2). The default is evaluation only. It verifies the archive comparison keys and reports the fixed LIN55 change against the same seed. A shift in the Stage-1 control stops interpretation.
2. For [Fold C Stage 2](../notebooks/Auliya_Fold_C_Stage2_Colab.ipynb), the notebook reuses existing best checkpoints by default and trains or resumes if they are absent. The CLI flag `--eval-only` requires a checkpoint.
3. Look for `evaluation_grid2_aligned_v1/summary.json` under each seed and arm, with `roi_mask_mapping` equal to `letterbox-grid-v1`. Old `evaluation_grid2` directories are preserved. Compare identical checkpoints, rules, thresholds and splits. Report each seed separately before averaging.
4. Group notebooks retain explicit authorization flags defaulting to false. Preflight can stage data and check contracts. It does not run model inference. Group C requires all three aligned validation summaries with matching checkpoint hashes, seed, Stage-1 policy and background factor. Group A uses a separate post-hoc output directory.

## Regression tests

Use Ultralytics 8.4.210 for the Auliya Two-Stage evaluators and the versions of PyTorch and torchvision appropriate for your runtime. Some older experiments in this repository use 8.4.96.

```bash
python -m pytest -q tests/test_auliya_roi_grid.py tests/test_auliya_roi_classifier.py tests/test_auliya_fold_c_pipeline.py tests/test_auliya_group_a_oneshot.py tests/test_auliya_roi_notebooks.py
```

The tests use synthetic inputs and local metadata. They check mask strides 1, 2 and 4, off-center objects, rectangular inputs, independent axis gains, clipped context, empty masks, geometry, tied scores and incompatible validation summaries. They do not establish an accuracy or mAP improvement.
