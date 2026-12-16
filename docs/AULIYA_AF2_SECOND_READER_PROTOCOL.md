# Auliya: frozen AF2 second reader for Biji Hitam ↔ Biji Hitam Pecah

Use the verified 119-image official development validation fold only. Keep acquisition group A closed. No fitting, training, score tuning, checkpoint changes, or filter sweeps. This is an exploratory paired screen of a single rule on an already studied split.

- Primary: seed-0 `T1_HAAR` (HAAR_MASK2), evaluated on grid 2 with the existing inference-only isotropic luminance policy (σ=.12, angular mix=0, dose=.50). Reader: frozen official seed-0 AF2 with its stock input operator. Pin both checkpoint hashes, the existing development contract and per-image box/mask GT fingerprints; verify identical pre-transform input rasters in the two passes.
- On the already emitted predictions, find mutually unique best box-IoU counterparts among all detections scored at least .25 in each model. Require box IoU ≥ .90 and opposite labels inside the pair `{Biji Hitam, Biji Hitam Pecah}`. Abstain on ties, unmatched detections, agreement and all other class pairs. These fixed diagnostic points come from the prior B→C audit; do not fit them to Fold A. Apply the rule symmetrically in both directions. Predictions below .25 remain in the AP evaluation at the native .001 floor.
- Replace only that row's class ID; keep the primary confidence, all rows, boxes, masks and ordering. No re-NMS, duplicates removed, appended reader boxes, or score averaging. This intentionally tests label correction alone, not late suppression/calibration.
- For rescue/damage, fix geometry-only one-to-one assignments between primary rows and GT at confidence ≥ .25 and box IoU ≥ .50. A rescue is wrong→correct and damage correct→wrong at that fixed assignment. Report both target-class and overall diagnostics. Recompute mask and box AP using the original Ultralytics 8.4.210 matchers, including unchanged low-confidence rows. AP is based on class-aware matching and can change despite identical mask geometry.
- Compare measured endpoints to archived AF2 identity and HAAR_MASK2 + ISO metrics (≤.10 percentage point absolute drift on five AP metrics); if not reproduced, mark the result as runtime-endpoint drift, not equivalent to the archived endpoint. No test claim. A proposal with zero rescues, or rescues not exceeding damage while target mask AP declines, does not justify replacing the base.

Runner (repository `src` on `PYTHONPATH`, pinned Ultralytics):

```bash
python tools/auliya_af2_second_reader.py --development /path/to/prepared-development-only-fold-a \
  --haar /path/to/T1_HAAR/weights/best.pt --af2 /path/to/AF2/weights/best.pt \
  --output outputs/auliya-af2-second-reader-v1/run --device cpu
```

Prepare the development fold via `coffee_detector.experiments.prepare_auliya_official_fold` with the frozen Zenodo metadata and pilot archive. There is no test or training CLI option.
