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

## 4. Current Disposition and Next Steps

1. **For real-world 1-prediction-per-bean deployment (`TOP1`)**: `TWO_STAGE_FUSED21_LIN45` is the strongest candidate (`279/302` = `92.4%`, `87.00%` Mask mAP18, `53.00%` Mask AP95), preserving `T1_HAAR + ISO` mask geometry while using full-resolution RGB + size features for fine-grained classification.
2. **If 1-stage end-to-end remains mandatory**: future `SupCon` / metric-learning regularization in `Detect.cv3` should isolate gradients from the shared backbone/prototype branch (e.g., detaching `cv3` inputs or adding a lightweight decoupled projection) so `Mask AP95` does not drop (`55.16% -> 46.19%`).
3. **Validation limits**: all experiments remain **seed-0** on the 119-image Fold A validation split; multi-seed replication (`seed 1, 2`) is required before freezing a protocol for held-out Group A evaluation.
