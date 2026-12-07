# Auliya B→C — SHAPECOEF1

Research question: does supervision of object shape during detector training improve *Biji Hitam Sebagian* discrimination on group C? Earlier frozen-detector corrections after and before top-k did not recover enough targets at the operating threshold. The candidate is untrained; the hypothesis is open.

## Intervention

Read a scalar from the native 32-dimensional mask coefficients at each anchor. An auxiliary smooth-L1 term teaches the scalar to predict the solidity of the matched, augmented ground-truth mask for classes 7 and 12–14. Solidity is contour area divided by convex-hull area, computed on the native training raster. Tiny or disconnected masks are skipped. Normalize as `(solidity - 0.96)/0.04`, clipped to [-1,1]. The auxiliary loss is 0.10× native classification gain; both native E2E branches and the existing assignment method remain in use.

The scalar can adjust **only** class-7 logits through a learned, zero-initialized gain bounded by `log(4)`. Mask coefficients are detached before this projection: the extra loss has no direct gradient to the mask/box heads. Shared detector training and assignment can still change those predictions empirically. The two branches add 68 parameters while training, 34 in the fused inference graph. No second crop, no extra mask decode, no spatial transform at inference. The runtime cost has not been benchmarked.

## Matched screen

Run a fresh RGB arm and SHAPECOEF1, starting from the same official pretrained YOLO26n-seg asset (not a coffee checkpoint), same runtime and same GPU. Use 375 group-B training images and 420 group-C validation images, seed 42, 50 fixed epochs, 640 px, batch 8, 2 workers, and the same Ultralytics 8.4.96 schedule as the RGB pilot. Use fixed epoch-50 `last.pt`, not an epoch picked on C. Group A stays closed. This is an exploratory development screen because C has already informed the research direction.

Report Biji Hitam Sebagian box AP50–95, correct class on matched boxes and target false positives at fixed confidence 0.25/IoU 0.50, and 18-class box/mask AP with tail metrics. A gain in the target class is not enough if it mostly produces extra false positives or visibly degrades the control's detection quality. An improvement in the diagnostic is not a claim of generalization on A. Do not tune auxiliary weight, residual bound or threshold using C in this screen.

## Run

Use the prepared B/C development directory and the SHA-pinned `yolo26n-seg.pt` already used by the prior RGB pilot. From an installed checkout, run the CPU preflight first (default, no training):

```sh
python -m coffee_detector.experiments.run_auliya_shape_coeff \
  --development /path/to/auliya-development \
  --weights /path/to/yolo26n-seg.pt \
  --output /path/to/auliya-bc-shape-coeff-v1
```

Only after explicit training authorization, append `--device 0 --arm RGB --authorize-training` or `--device 0 --arm SHAPECOEF1 --authorize-training` to that command. The candidate automatically runs its GPU preflight before training. Use a separate session per arm and the same persistent output root. Each arm maintains its own exclusive lock, contract, progress marker, optimizer-bearing `last.pt`, and validation report. A lock left by a hard interruption must only be removed after verifying the original session is no longer active. Do not use a legacy RGB pilot checkpoint as an initializer.

### Kaggle

Import `notebooks/Auliya_BC_SHAPECOEF1_Kaggle.ipynb`, attach the private
`auliya-shape-coeff-kaggle-code-v1.zip` input and the existing B/C development
input (extracted directory or `auliya-robusta-sni-b-train-c-val.zip`). The code
input includes pinned official `yolo26n-seg.pt`, but no dataset or trial
checkpoint. The notebook verifies the code manifest and the SHA256 of the
individual dataset files, so it can reuse the same B/C dataset as Semantic
Transfer when the contents match exactly. Open a GPU T4 session with Internet
enabled for the pinned dependencies and Ultralytics runtime assets. GitHub
access is not needed. The packaged run keeps the 8.4.96, YOLO26n-seg, 50-epoch
protocol above, separate from the Semantic Transfer run.

Default execution only audits. After a GPU PASS and authorization, set
`AUTHORIZE_TRAINING=True`. `RUN_ARMS` defaults to RGB then SHAPECOEF1. For one
arm per Notebook set `RUN_ARMS` to one item; attach the saved outputs from
the other arm to collect the paired report. To resume, attach a previously
saved full Notebook Output; the runner checks the arm, bundle, dataset,
official weight, runtime/GPU, and `last.pt` hash. The small `*-reports.zip`
is for analysis and does not contain checkpoint weights. Unsaved Kaggle
session state cannot be restored by this notebook.

Rebuild the code input using `python tools/build_auliya_shape_coeff_kaggle.py
--weights PATH --development-zip PATH --output
outputs/auliya-shape-coeff-kaggle-code-v1.zip`. If the payload changes, pin the
new manifest SHA in the notebook and keep checkpoints from the old payload
separate.

### Post-hoc zero-gain diagnostic (validation C)

For the completed Kaggle run, use the same two mounted inputs and original
setup cell. Use the saved Notebook Output containing
`SHAPECOEF1/weights/last.pt` and `SHAPECOEF1/validation_result.json`; the
report ZIP alone cannot be used. Paste the entire
`tools/auliya_shape_gain_audit_cell.py` into a new code cell after setup. Do not
run the training cell. The diagnostic pins the epoch-50 checkpoint SHA and
original runtime, reproduces the complete active box/mask AP endpoint before
the intervention, and then zeros only the two shape gains on a separate model
load. It records changes in class AP and per-object transitions, including
localized but wrong labels, on C. The report is `shape_gain_audit.json` under
the experiment output. This separates the contribution of the inference
correction from the trained checkpoint, but cannot isolate the effect of the
auxiliary training loss. No group A access or optimization is authorized.

### Post-hoc prediction-flow comparison (validation C)

Paste `tools/auliya_shape_prediction_flow_cell.py` into one new Kaggle code
cell after the same setup. Use the full saved Notebook Output with both
epoch-50 `last.pt` checkpoints and their validation reports. The cell pins
both checkpoint hashes and calibrates both historical AP endpoints. On the
same 60 validation-C objects it measures geometric accessibility across all
raw one-to-one anchors, raw score/rival on the top-500 anchor pool, survival
of eligible target predictions in native top-k and the final output, and the
original class-agnostic one-to-one match outcome. Native YOLO26 top-k and
the diagnostic top-500 pool are distinct; an existing final target box may
still lose one-to-one matching. Output: `shape_prediction_flow_audit.json`.
This check is descriptive, uses no training, and does not open group A.

## Recorded result: native-score deduplication on validation C (2026-12-07)

**Disposition: retain as a diagnostic finding; do not promote the rule as a
detector improvement.** On train B, deduplication with native class scores
kept 22 additional correct target detections while cutting additional false
positives from 36 to 15. Replacing the native class decision with relative
colour gave only 7 additional true positives and 27 additional false
positives, so the colour rule was not carried to validation.

The C audit used the same frozen RGB epoch-50 checkpoint, 420 validation
images, and 60 Biji Hitam Sebagian annotations. The rule preserved detections
at confidence >= 0.25, then queued at most five lower-confidence candidates
per image (floor 0.001, class-agnostic deduplication IoU 0.70). It appended
only candidates whose native label was Biji Hitam Sebagian, with their
native scores unchanged. The full native RGB AP endpoint at confidence
0.001 reproduced exactly for boxes and masks.

| C operating stream | RGB | RGB + deduplication | Change |
|---|---:|---:|---:|
| Target true positives at IoU 0.50, box and mask | 7 | 22 | +15 |
| Target false positives at IoU 0.50, box and mask | 40 | 113 | +73 |
| Target precision at IoU 0.50 | 14.89% | 16.30% | +1.40 pp |
| Target recall at IoU 0.50 | 11.67% | 36.67% | +25.00 pp |
| Target box AP50–95, operating stream | 1.58% | 6.90% | +5.32 pp |
| Target mask AP50–95, operating stream | 1.48% | 6.38% | +4.90 pp |
| Box mAP50–95 over 18 classes, operating stream | 10.13% | 10.42% | +0.30 pp |
| Mask mAP50–95 over 18 classes, operating stream | 9.05% | 9.32% | +0.27 pp |

Fourteen of 15 additional correct detections occurred in the 20 images with
two repeated visual patterns (40 annotations); only one additional correct
detection occurred on the other 20 target annotations. These are appearance
groups, not verified physical specimen IDs. Of the 73 additional target
false positives, 69 occurred on images without any target annotation.
Non-target predictions and AP were unchanged. The 6.90% target box AP is
relative to the truncated operational stream and remains below 9.83% for
the full native RGB stream. This is evidence of recovery at an operating
point, not evidence of improved class discrimination or increased standard
mAP. Do not lower the confidence globally or add seeds for this rule. No
new training was executed; test A remained closed.

Reproduction: `notebooks/Auliya_C_RGB_Dedup_Audit_Kaggle.ipynb` at `2149bfc`.
Raw reports are preserved locally under `outputs/auliya-bc-shape-coeff-v1/`
(not committed):

- `shape_val_c_rgb_dedup_audit.json`: SHA256 `10b8ec0cb1140dbc3dfbac8bc3b617f8805af80c58d0e8da017df19d1423d8fb`.
- `shape_train_b_rgb_color_rescue_audit.json`: SHA256 `460f63d9d7bc2ccd45319def8205f37e4746b8aecb1ef45ffb678d6575eb378f`.
- `shape_visual_group_audit.json`: SHA256 `0eafbb0f33fe0ed390a8e628bf39bbda22dbc80360aaa0eea96f4677ab2dc2f3`.
