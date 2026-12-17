# Auliya Official Fold A: SNI-21 Classification Improvement Screens (2026-12-16 to 2026-12-17)

Scope: three follow-up experiments building on the frozen `T1_HAAR + ISO` (`HAAR_MASK2`, seed 0) baseline from [the 2026-12-16 evidence snapshot](AULIYA_EXPERIMENT_RESULTS_2026-12-16.md). All evaluations use the **119 official Fold A development validation images** (376 total annotations; 302 `primary18`; 70 local defects), grid 2 (`imgsz=640`, `batch=4`), Ultralytics `8.4.210`, PyTorch `2.14.1+cu130` on Tesla T4. **Physical Group A (1,351 held-out test images) remains closed and unaccessed.**

## 1. Class-Agnostic NMS Audit (`auliya-agnostic-nms-audit-v1`)

Motivation: `T1_HAAR + ISO` produces 58 unmatched predictions (`conf >= 0.25`) across 45/119 images even though 300/302 primary GT boxes are localized (`Box mAP21 = 94.25%`).

| Condition | `agnostic_nms` | Post-hoc Box NMS | `correct_local` | `correct_all` | `unmatched` | `Mask mAP18` | `Bottom-3` | `Worst` | `Mask AP95` | `Box mAP21` | Rescue / Damage (`primary18`) |
| --- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `BASELINE` | `False` | `—` | **62/70** | 270/302 | 58 | **90.97%** | **83.96%** | **81.54%** | **55.16%** | **94.25%** | — |
| `SAME_ANCHOR_TOP1` | `True` | `—` | 61/70 | 270/302 | **3** | 83.62% | 69.15% | 64.48% | 50.52% | 86.33% | +9 / -9 |
| `BOX_NMS_IOU70` | `True` | `0.70` | 61/70 | 270/302 | **3** | 83.62% | 69.15% | 64.48% | 50.52% | 86.33% | +9 / -9 |
| `BOX_NMS_IOU50` | `True` | `0.50` | 61/70 | 270/302 | **3** | 83.62% | 69.15% | 64.48% | 50.52% | 86.33% | +9 / -9 |

Findings:
- Enabling `SAME_ANCHOR_TOP1` drops `unmatched_predictions` from **58 to 3**, confirming that **55/58 unmatched predictions come from the same anchor emitting multiple classes simultaneously** rather than neighboring boxes.
- Dropping rank-2 per-anchor candidates lowers Mask mAP by **-7.35 pp** (`biji_kulit_tanduk` `-24.46 pp`, `tanah_batu_ranting_sedang` `-22.85 pp`, `kulit_kopi_ukuran_sedang` `-20.29 pp`, `kulit_kopi_ukuran_kecil` `-16.28 pp`, `biji_coklat` `-15.91 pp`). In `BASELINE`, COCO per-class AP is inflated by rank-2 emissions on anchors whose rank-1 prediction was a rival class.
- Consequently, any real-world deployment requiring **1 class per bean (`TOP1`)** faces an `83.62%` baseline rather than `90.97%`, motivating explicit classification improvements that promote the true class to rank-1.

Source: [nms_metrics.csv](evidence/auliya-agnostic-nms-audit-v1/20261216T155207046189Z/nms_metrics.csv), [per_class_delta_pp.csv](evidence/auliya-agnostic-nms-audit-v1/20261216T155207046189Z/per_class_delta_pp.csv), [summary.json](evidence/auliya-agnostic-nms-audit-v1/20261216T155207046189Z/summary.json).

---

## 2. Option 2 (1-Stage): `HAAR_MASK2_SUPCON` (`auliya-haar-mask2-supcon-v1`)

Design: identical `HaarMask2Model` architecture and seed-0 80-epoch `YOLO26s-seg` training schedule as `T1_HAAR`, adding L2-normalized Supervised Contrastive loss (`tau=0.10`, `weight=0.05` relative to `hyp.cls`) on penultimate `cv3` and `one2one_cv3` P3–P5 embeddings across positive anchors (`best.pt` selected at epoch 59/80).

| Mode | Policy | `agnostic_nms` | `correct_local` | `correct_all` | `unmatched` | `Mask mAP18` | `Bottom-3` | `Worst` | `Mask AP95` | `Box mAP21` |
| --- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `NONE_BASELINE` | `NONE` | `False` | 55/70 | 262/302 | 43 | 88.60% | 78.22% | 71.65% | 45.04% | 93.01% |
| `NONE_SAME_ANCHOR_TOP1` | `NONE` | `True` | 57/70 | 266/302 | **3** | 82.17% | 65.51% | 60.29% | 42.67% | 85.92% |
| `ISO_BASELINE` | `ISO` | `False` | 57/70 | 268/302 | 44 | 89.12% | 79.25% | 70.47% | 46.19% | 93.58% |
| `ISO_SAME_ANCHOR_TOP1` | `ISO` | `True` | 61/70 | 273/302 | **3** | 84.12% | 67.49% | 58.68% | 43.98% | 88.00% |

Comparison vs `T1_HAAR + ISO`:
- Under `ISO_SAME_ANCHOR_TOP1`, `HAAR_MASK2_SUPCON` beats `T1_HAAR_TOP1` on `Mask mAP18` (**+0.50 pp**: `84.12%` vs `83.62%`), `Box mAP21` (**+1.67 pp**: `88.00%` vs `86.33%`), and `correct_all` (**+3**: `273/302` vs `270/302`; +17 rescue / -14 damage), notably improving `kulit_kopi_ukuran_sedang` (+21.21 pp), `kulit_kopi_ukuran_kecil` (+19.81 pp), `biji_berlubang_lebih_satu` (+5.57 pp), `biji_coklat` (+4.07 pp), and `biji_hitam_pecah` (+2.81 pp).
- However, under `ISO_BASELINE` it trails `T1_HAAR` by **-1.85 pp Mask mAP18** (`89.12%` vs `90.97%`), **-4.71 pp Bottom-3**, and **-8.98 pp Mask AP95** (`46.19%` vs `55.16%`), because SupCon gradients backpropagated into shared backbone/neck features disrupted fine mask-boundary precision and degraded `biji_kulit_tanduk` (`-18.47 pp`) and `kulit_tanduk_ukuran_*`.

Source: [supcon_metrics.csv](evidence/auliya-haar-mask2-supcon-v1/seed_0/HAAR_MASK2_SUPCON/supcon_metrics.csv), [supcon_vs_t1_per_class_pp.csv](evidence/auliya-haar-mask2-supcon-v1/seed_0/HAAR_MASK2_SUPCON/supcon_vs_t1_per_class_pp.csv), [validation_result.json](evidence/auliya-haar-mask2-supcon-v1/seed_0/HAAR_MASK2_SUPCON/validation_result.json).

---

## 3. Option 1 (Two-Stage): Frozen `T1_HAAR + ISO` + `ConvNeXt-Tiny + Geom` (`auliya-two-stage-roi-v1`)

Design: freeze `T1_HAAR + ISO` (`agnostic_nms=True`, 1 proposal per object) for boxes/masks, and train a `ConvNeXt-Tiny` classifier (25 epochs on 676 Fold A train GT crops, `224x224` full-resolution RGB + 4-dim rotation-invariant normalized box-size descriptor) yielding `91.49%` GT-ROI validation accuracy (`roi_val_gt_acc`).

| Mode | `1 class/bean` | `correct_local` | `correct_all` | `unmatched` | `Mask mAP18` | `Bottom-3` | `Worst` | `Mask AP95` | `Box mAP21` | Rescue / Damage (`vs TOP1`) |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `STAGE1_BASELINE` (`T1_HAAR+ISO`) | `No` | 62/70 | 270/302 | 58 | **90.97%** | **83.96%** | **81.54%** | **55.16%** | **94.25%** | — |
| `STAGE1_TOP1` | `Yes` | 61/70 | 270/302 | **3** | 83.62% | 69.15% | 64.48% | 50.52% | 86.33% | — |
| `TWO_STAGE_TOP1_GEOMEAN` | `Yes` | **64/70** | 271/302 | 8 | 84.51% | 68.50% | 58.99% | 52.44% | 88.60% | +22 / -21 |
| `TWO_STAGE_FUSED21_POE40` | `Yes` | 60/70 | 263/302 | 4 | 85.48% | 72.67% | 64.67% | 51.45% | 89.11% | +2 / -9 |
| `TWO_STAGE_FUSED21_POE50` | `Yes` | 61/70 | 263/302 | 5 | 86.16% | 72.69% | **64.85%** | 52.65% | 89.80% | +4 / -11 |
| **`TWO_STAGE_FUSED21_LIN45`** | `Yes` | **62/70** | **279/302 (92.4%)** | **8** | **87.00%** | **74.06%** | 64.67% | **53.00%** | **90.38%** | **+12 / -3** |

Findings:
- Replacing Stage-1 labels unconditionally (`TWO_STAGE_TOP1_GEOMEAN`) achieved `64/70` local correctness and strong gains on `biji_berlubang_satu` (`85.78%`, `+10.32 pp` vs `TOP1`, `+4.24 pp` vs `BASELINE`) and `kulit_kopi_ukuran_kecil` (`92.95%`, `+21.22 pp` vs `TOP1`, `+4.94 pp` vs `BASELINE`), but overrode `kulit_tanduk_ukuran_besar` (`23/24` correct in Stage-1) to `biji_kulit_tanduk` 9 times (`-32.44 pp`). Across `STAGE1_TOP1` and `TWO_STAGE_TOP1_GEOMEAN`, union accuracy reached `292/302` (`96.7%`).
- Extracting the **full 21-class Stage-1 anchor distribution** and fusing linearly (`0.55 * s1 + 0.45 * s2` in `TWO_STAGE_FUSED21_LIN45`) eliminated most spurious overrides (**+12 rescue vs -3 damage** against `STAGE1_TOP1`; **+18 rescue vs -9 damage** against `STAGE1_BASELINE`), achieving:
  - Highest semantic accuracy recorded so far: **279/302 (`92.4%`)**, reducing primary18 errors from 32 to 23 (`-28%`).
  - Under the clean **1-class-per-bean (`TOP1`)** constraint, `+3.37 pp Mask mAP18` (`87.00%`), `+4.91 pp Bottom-3` (`74.06%`), `+2.48 pp Mask AP95` (`53.00%`), and `+4.05 pp Box mAP21` (`90.38%`) over `STAGE1_TOP1`, while also beating 1-stage `HAAR_MASK2_SUPCON_TOP1` on every single metric (`+2.88 pp` Mask mAP18, `+6.57 pp` Bottom-3, `+9.02 pp` Mask AP95).

Source: [roi_training_log.csv](evidence/auliya-two-stage-roi-v1/seed_0/TWO_STAGE_ROI_CONVNEXT_TINY/roi_training_log.csv), [two_stage_metrics.csv](evidence/auliya-two-stage-roi-v1/seed_0/TWO_STAGE_ROI_CONVNEXT_TINY/evaluation_grid2/two_stage_metrics.csv), [two_stage_vs_stage1_per_class_pp.csv](evidence/auliya-two-stage-roi-v1/seed_0/TWO_STAGE_ROI_CONVNEXT_TINY/evaluation_grid2/two_stage_vs_stage1_per_class_pp.csv), [summary.json](evidence/auliya-two-stage-roi-v1/seed_0/TWO_STAGE_ROI_CONVNEXT_TINY/evaluation_grid2/summary.json).

---

## 4. Option 1A (Two-Stage Fusion Sweep): `auliya-two-stage-fusion-sweep-v1`

Design: single-pass 14-point fusion weight/gating sweep reusing frozen `T1_HAAR + ISO` (`agnostic_nms=True`) 21-class anchor distributions and `TWO_STAGE_ROI_CONVNEXT_TINY` (`seed_0`, `91.49%` GT-ROI val acc) (`tools/auliya_two_stage_fusion_sweep.py`).

| Rule | `1 class/bean` | `correct_local` | `correct_all` | `unmatched` | `Mask mAP18` | `Bottom-3` | `Worst` | `Mask AP95` | `Box mAP21` | Rescue / Damage (`vs TOP1`) |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `STAGE1_TOP1` | `Yes` | 61/70 | 270/302 | **3** | 83.62% | 69.15% | 64.48% | 50.52% | 86.33% | — |
| `lin_45` (prior baseline) | `Yes` | 62/70 | 279/302 | 8 | 87.00% | 74.06% | 64.67% | 53.00% | 90.38% | +12 / -3 |
| **`lin_50` (1A winner)** | `Yes` | **64/70** | **282/302 (93.38%)** | 8 | **87.96%** | **74.98%** | **64.85%** | **53.86%** | **91.76%** | **+16 / -4** |
| `lin_55` | `Yes` | 63/70 | 277/302 | 8 | 87.02% | 70.22% | **64.85%** | 53.18% | 90.93% | +17 / -10 |
| `lin_65` | `Yes` | **65/70** | 274/302 | 8 | 86.34% | 69.05% | 62.68% | 52.60% | 90.32% | +19 / -15 |
| `poe_50` | `Yes` | 61/70 | 263/302 | 5 | 86.16% | 72.69% | **64.85%** | 52.65% | 89.80% | +4 / -11 |
| `gated_70_lin_50` | `Yes` | 62/70 | 276/302 | 8 | 85.61% | 71.84% | 64.48% | 51.63% | 88.97% | +8 / -2 |

Findings:
- Raising Stage-2 probability weight from `0.45` (`lin_45`) to `0.50` (`lin_50`) improved `Mask mAP18` by `+0.97 pp` (`87.00% -> 87.96%`), `correct_all` from `279 -> 282/302`, and `Box mAP21` to `91.76%` (`+5.44 pp` over `STAGE1_TOP1`), whereas `lin_55` / `lin_65` over-rode Stage-1 too aggressively on v1.
- Across all 14 rules, simple linear probability averaging (`lin_*`) consistently outperformed product-of-experts (`poe_*`), logit mixing (`logit_*`), and confidence-gated Stage-1 overrides (`gated_*`).

Source: [fusion_sweep_metrics.csv](evidence/auliya-two-stage-fusion-sweep-v1/20261217T081627224321Z/fusion_sweep_metrics.csv), [summary.json](evidence/auliya-two-stage-fusion-sweep-v1/20261217T081627224321Z/summary.json).

---

## 5. Option 1B (Multi-Seed Mask-Guided + Hard-Focal Two-Stage ROI v2): `auliya-two-stage-roi-v2`

Design: frozen `T1_HAAR + ISO` (`agnostic_nms=True`) proposals + Stage-2 `ConvNeXt-Tiny + Geom` trained for 25 epochs with mask-guided background suppression (`bg_alpha=0.35`) and `ClassBalancedFocalLoss` (`gamma=1.5`, hard-class upweighting), replicated across **`seed_0`, `seed_1`, and `seed_2`** (`tools/auliya_roi_v2_train_and_eval.py`).

### 5.1 Multi-Seed Aggregate (`mean ± std` over seeds `0, 1, 2`)

| Rule | `correct_local` (70) | `correct_all` (302) | `Mask mAP18` | `Bottom-3 AP` | `Worst AP` | `Mask AP95` | `Box mAP21` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `STAGE1_TOP1` | 61.00 ± 0.00 | 270.00 ± 0.00 | 83.62 ± 0.00% | 69.15 ± 0.00% | 64.48 ± 0.00% | 50.52 ± 0.00% | 86.33 ± 0.00% |
| `lin_35` | 61.33 ± 0.58 | 274.67 ± 1.15 | 85.42 ± 0.30% | 71.86 ± 1.54% | 64.66 ± 0.19% | 51.60 ± 0.42% | 88.33 ± 0.23% |
| `lin_45` | 63.00 ± 1.00 | 280.33 ± 1.15 | 87.07 ± 0.15% | 74.49 ± 1.30% | 67.60 ± 4.60% | 52.51 ± 0.15% | 90.30 ± 0.06% |
| **`lin_55` (Winner)** | **64.00 ± 1.00** | **283.00 ± 1.73 (93.71%)** | **88.04 ± 0.50%** | **76.30 ± 0.62%** | **70.82 ± 5.02%** | **53.73 ± 0.02%** | **91.66 ± 0.47%** |
| `poe_45` | 60.33 ± 0.58 | 270.67 ± 1.53 | 85.48 ± 0.41% | 72.46 ± 1.57% | 67.11 ± 3.76% | 51.75 ± 0.38% | 89.01 ± 0.56% |
| `gated_70_lin_50` | 62.00 ± 1.00 | 277.00 ± 1.00 | 85.81 ± 0.30% | 71.32 ± 0.45% | 64.48 ± 0.00% | 51.62 ± 0.03% | 88.88 ± 0.27% |

### 5.2 Per-Seed Results for `lin_55` (vs `STAGE1_TOP1`)

| Seed | `val_gt_roi_acc` (ep 25) | `correct_local` | `correct_all` | `unmatched` | Rescue / Damage | `Mask mAP18` | `Bottom-3` | `Worst` | `Mask AP95` | `Box mAP21` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `seed_0` | 89.89% | **65/70** | **284/302 (94.04%)** | 8 | **+16 / -2** | 88.24% | 76.55% | 65.03% | 53.73% | 91.84% |
| `seed_1` | **92.82%** | 64/70 | **284/302 (94.04%)** | 8 | **+16 / -2** | **88.41%** | **76.76%** | **73.96%** | 53.71% | **92.01%** |
| `seed_2` | 92.29% | 63/70 | 281/302 (93.05%) | 8 | +16 / -5 | 87.47% | 75.60% | 73.47% | **53.74%** | 91.13% |

Findings:
- Mask-guided ROI cropping (`bg_alpha=0.35`) + `ClassBalancedFocalLoss` produced better probability calibration in Stage-2, shifting the optimal fusion weight to `lin_55` with **`+4.42 pp` Mask mAP18**, **`+7.15 pp` Bottom-3 AP**, **`+6.34 pp` Worst AP**, **`+3.21 pp` Mask AP95** (`0.02%` std across seeds), and **`+5.33 pp` Box mAP21** over `STAGE1_TOP1`.
- Conservative `lin_45` delivered zero-to-one damage (`0`, `1`, `0` across seeds 0, 1, 2) with `87.07 ± 0.15%` Mask mAP18 and `280.33 ± 1.15 / 302`.
- On `seed_0 lin_55`, major per-class AP boosts over `STAGE1_TOP1` included `tanah_batu_ranting_sedang` (`+23.45 pp`), `kulit_kopi_ukuran_kecil` (`+15.04 pp`), `kulit_kopi_ukuran_sedang` (`+12.98 pp`), `biji_coklat` (`+12.88 pp`), `biji_normal` (`+11.73 pp`), `kulit_tanduk_ukuran_kecil` (`+9.32 pp`), and `biji_berlubang_satu` (`+5.71 pp`), while only `kulit_tanduk_ukuran_besar` dipped (`-6.12 pp`). Remaining 18/302 `seed_0 lin_55` errors are led by `biji_kulit_tanduk <-> kulit_tanduk_ukuran_besar` (`5` errors: `3` + `2`), `kulit_kopi_ukuran_sedang -> kulit_kopi_ukuran_besar` (`2`), `biji_berlubang_satu -> biji_normal` (`2`), `kulit_tanduk_ukuran_sedang <-> kulit_tanduk_ukuran_kecil` (`2`), plus `2` unmatched (`biji_berlubang_lebih_satu`, `biji_pecah`).

Source: `seed_0` ([metrics](evidence/auliya-two-stage-roi-v2/seed_0/TWO_STAGE_ROI_V2_MASK_FOCAL/evaluation_grid2/two_stage_v2_metrics.csv), [per-class](evidence/auliya-two-stage-roi-v2/seed_0/TWO_STAGE_ROI_V2_MASK_FOCAL/evaluation_grid2/two_stage_v2_per_class_pp.csv), [summary](evidence/auliya-two-stage-roi-v2/seed_0/TWO_STAGE_ROI_V2_MASK_FOCAL/evaluation_grid2/summary.json)), `seed_1` ([metrics](evidence/auliya-two-stage-roi-v2/seed_1/TWO_STAGE_ROI_V2_MASK_FOCAL/evaluation_grid2/two_stage_v2_metrics.csv), [summary](evidence/auliya-two-stage-roi-v2/seed_1/TWO_STAGE_ROI_V2_MASK_FOCAL/evaluation_grid2/summary.json)), `seed_2` ([metrics](evidence/auliya-two-stage-roi-v2/seed_2/TWO_STAGE_ROI_V2_MASK_FOCAL/evaluation_grid2/two_stage_v2_metrics.csv), [summary](evidence/auliya-two-stage-roi-v2/seed_2/TWO_STAGE_ROI_V2_MASK_FOCAL/evaluation_grid2/summary.json)).

---

## 6. Option 2B (1-Stage Detached-Neck SupCon): `auliya-haar-mask2-supcon-detached-v1`

Design: identical `HaarMask2Model` (`YOLO26s-seg`, seed 0, 80 epochs), isolating Supervised Contrastive loss (`weight=0.025`, `tau=0.10`) strictly inside recomputed `cv3` / `one2one_cv3` classification branches with detached neck inputs and frozen BatchNorm running statistics so `0.0` SupCon gradients enter the backbone/neck/prototype branch (`tools/auliya_supcon_detached_train_and_eval.py`).

| Mode | Policy | `agnostic_nms` | `correct_local` | `correct_all` | `unmatched` | `Mask mAP18` | `Bottom-3` | `Worst` | `Mask AP95` | `Box mAP21` |
| --- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `NONE_BASELINE` | `NONE` | `False` | 59/70 | 260/302 | 43 | 88.40% | 82.02% | 80.36% | 46.46% | 93.38% |
| `NONE_SAME_ANCHOR_TOP1` | `NONE` | `True` | 58/70 | 260/302 | **3** | 79.07% | 56.96% | 54.68% | 41.51% | 84.21% |
| `ISO_BASELINE` | `ISO` | `False` | 59/70 | 257/302 | 45 | **88.85%** | **82.61%** | **82.23%** | **48.39%** | **93.59%** |
| `ISO_SAME_ANCHOR_TOP1` | `ISO` | `True` | 58/70 | 257/302 | **3** | 78.59% | 58.95% | 55.50% | 42.75% | 83.61% |

Findings vs Option 2A (`HAAR_MASK2_SUPCON`) and `T1_HAAR + ISO`:
- Detaching neck gradients recovered `+11.76 pp` `Worst AP` (`82.23%` vs `70.47%` in 2A, exceeding `T1_HAAR+ISO`'s `81.54%`) and `+2.20 pp` `Mask AP95` (`48.39%` vs `46.19%` in 2A) under multi-emission `ISO_BASELINE`, yet still trailed `T1_HAAR+ISO` `Mask AP95` (`55.16%`) by `-6.77 pp` because modified `cv3` scores alter dynamic `TaskAlignedAssigner` anchor selection during training.
- Under practical **`ISO_SAME_ANCHOR_TOP1`** (1 prediction per bean), Option 2B dropped sharply to **`78.59%` Mask mAP18** (`-5.03 pp` below `STAGE1_TOP1` `83.62%` and `-5.53 pp` below Option 2A `84.12%`) and `257/302` (`-13` instances), with heavy drops on `kulit_tanduk_ukuran_sedang` (`-28.09 pp`), `biji_hitam_sebagian` (`-20.34 pp`), and `kulit_kopi_ukuran_sedang` (`-10.59 pp`).

Source: [supcon_detached_metrics.csv](evidence/auliya-haar-mask2-supcon-detached-v1/seed_0/HAAR_MASK2_SUPCON_DETACHED/supcon_detached_metrics.csv), [supcon_detached_vs_t1_per_class_pp.csv](evidence/auliya-haar-mask2-supcon-detached-v1/seed_0/HAAR_MASK2_SUPCON_DETACHED/supcon_detached_vs_t1_per_class_pp.csv), [validation_result.json](evidence/auliya-haar-mask2-supcon-detached-v1/seed_0/HAAR_MASK2_SUPCON_DETACHED/validation_result.json).

---

## 7. Updated Disposition and Readiness for Sealed Group A

1. **Frozen Protocol Winner (`1 class/bean` real-world deployment)**: **`TWO_STAGE_ROI_V2_MASK_FOCAL` (`lin_55`)**, validated across **3 seeds (`0, 1, 2`)** at **`88.04 ± 0.50%` Mask mAP18**, **`76.30 ± 0.62%` Bottom-3**, **`53.73 ± 0.02%` Mask AP95**, **`91.66 ± 0.47%` Box mAP21**, and **`283.00 ± 1.73 / 302` (`93.71%`)** Fold A validation accuracy.
2. **1-Stage vs 2-Stage Verdict**: Both Option 2A (shared SupCon) and Option 2B (detached-neck SupCon) confirm that 1-stage `cv3` feature regularization alone cannot match full-resolution mask-guided Stage-2 ROI classification under the strict `TOP1` single-prediction constraint (`78.59%–84.12%` vs **`88.04%`**).
3. **Group A Readiness (`1,351` held-out test images)**: Fold A development is complete; Group A remains **closed and unaccessed**. Note that `tools/auliya_roi_v2_train_and_eval.py` is currently hard-wired to `evaluation_split="val"` (`check_dataset`), so executing the one-shot Group A evaluation requires:
   - Freezing the inference rule upfront (`lin_55`, plus whether to evaluate a single frozen seed e.g. `seed_0` or multi-seed Stage-2 ensemble across `seed_0/1/2`), and
   - Adding/auditing a dedicated Group A one-shot evaluator script (with strict SHA verification on `T1_HAAR` + `best_roi_v2.pt` checkpoints).
