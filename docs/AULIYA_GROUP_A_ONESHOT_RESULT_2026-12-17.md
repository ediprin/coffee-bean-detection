# Auliya Held-Out Group A: Final One-Shot Evaluation Result (2026-12-17)

Scope: single pre-registered evaluation on the **1,351 held-out physical Group A images** (acquisition variations V1/V2; **1,352 total annotations**, **1,160 `primary18`**, **194 local defects**, IDs `0–2`) using strictly frozen Fold A checkpoints and the frozen fusion rule **`lin_55`** (`bg_alpha=0.35`, `agnostic_nms=True`). No model training, threshold sweep, or checkpoint selection occurred on Group A (`test_images_accessed: true`, `training_executed: false`).

## 1. Frozen Provenance & Checkpoints

- Protocol: `auliya-group-a-oneshot-eval-v1` (executed `2026-12-17T11:02:31.996801+00:00` on Colab Tesla T4, Ultralytics `8.4.210`, grid 2 `imgsz=640`, `batch=4`).
- Dataset preparation: `auliya-group-a-oneshot-test-prep-v1` (`metadata_sha256: 798bb53b0cfad35dfcfbcc463fbcb79ff4af61f9807803d6bcc65d37f7c8feaa`, `images_archive_sha256: e39cb0343bc19de5e3a5307985f43575a537977a96fde8d745c7e4524ba9bf9f`, `test_split_sha256: 1b068287677cdb78b2cd672309aed1bc2fc6bbfd1805e93c451ccd3e619814a8`).
- Stage-1 checkpoint (`T1_HAAR + ISO`): `a7bc86b802bdd4e7cdc506c5f8d2fb45735806dc826afa9d406ea103995e4cc2`.
- Stage-2 checkpoints (`TWO_STAGE_ROI_V2_MASK_FOCAL`):
  - `seed_0`: `1b838722515de918b7c7019359de67c9f2753a22172fe14fdcc2860397f0ba75`
  - `seed_1`: `3994d7562fc980b3fd5eb0a04b3c64cafd48a3c104422f9f0e1d181bdec2b63e`
  - `seed_2`: `cfbf20f0a5282dc5f538f45e53c418a0f02e0efc59734d08eb1dcbdb1aee23f9`

---

## 2. Main Results on Held-Out Group A (1,351 Images)

| Condition | Rule | `1 class/bean` | `correct_local` (194) | `correct_all` (1,160) | `unmatched` | Rescue / Damage (`vs TOP1`) | `Mask mAP18` | `Bottom-3` | `Worst` | `Mask AP95` | `Box mAP21` |
| --- | :---: | :---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `STAGE1_BASELINE` (`T1_HAAR+ISO`) | `—` | `No` | 53 (27.3%) | 372 (32.1%) | 353 | +26 / -35 | 33.99% | 11.65% | 5.55% | 10.47% | 36.04% |
| `STAGE1_TOP1` (`T1_HAAR+ISO`) | `—` | `Yes` | 57 (29.4%) | 381 (32.8%) | **10** | — | 17.95% | 1.10% | 0.00% | 6.07% | 18.92% |
| `V2_SEED0_LIN55` | `lin_55` | `Yes` | **123 (63.4%)** | 670 (57.8%) | 21 | **+309 / -20** | 43.19% | **12.86%** | **7.66%** | 12.94% | 43.17% |
| `V2_SEED1_LIN55` | `lin_55` | `Yes` | 115 (59.3%) | 663 (57.2%) | 24 | +304 / -22 | 42.98% | 12.68% | 5.72% | **13.43%** | 43.33% |
| `V2_SEED2_LIN55` | `lin_55` | `Yes` | 112 (57.7%) | **671 (57.8%)** | 36 | +304 / -14 | **43.61%** | 9.23% | 5.66% | 12.56% | **44.33%** |
| **`V2_ENS3_LIN55`** | `lin_55` | `Yes` | 118 (60.8%) | 656 (56.6%) | 21 | **+285 / -10** | 43.19% | 11.13% | 6.39% | 12.75% | 43.44% |
| **`V2_SEEDS_MEAN ± STD`** | `lin_55` | `Yes` | **116.7 ± 5.7** | **668.0 ± 4.4** | **27.0 ± 7.9** | **+305.7 / -18.7** | **43.26 ± 0.32%** | **11.59 ± 2.04%** | **6.35 ± 1.14%** | **12.98 ± 0.44%** | **43.61 ± 0.63%** |

---

## 3. Key Scientific Findings

1. **Severe Acquisition Domain Shift Exists in 1-Stage `T1_HAAR + ISO`, Primarily in Classification (Not Box Localization)**:
   - On `STAGE1_TOP1`, box matching on Group A primary18 objects remained **97.0%** (`1,125 / 1,160` matched at IoU ≥ 0.5; rising to **98.5%** `1,143 / 1,160` on `V2_SEED0_LIN55`), yet 1-stage semantic accuracy dropped to **32.8%** (`17.95%` Mask mAP18; `0/63` `biji_normal` = `0.00%` AP) due to extreme bias toward classes like `biji_hitam_pecah` (`185` false predictions), `kulit_kopi_ukuran_kecil` (`128`), `biji_hitam_sebagian` (`114`), and `biji_berlubang_satu` (`80`).
2. **Two-Stage `TWO_STAGE_ROI_V2_MASK_FOCAL` (`lin_55`) More Than Doubles 1-Stage `TOP1` Performance**:
   - **+25.31 pp Mask mAP18** (`17.95% -> 43.26 ± 0.32%`), **+24.69 pp Box mAP21** (`18.92% -> 43.61 ± 0.63%`), **+6.91 pp Mask AP95** (`6.07% -> 12.98 ± 0.44%`), and **+287.0 net rescued primary beans** (`+305.7 / -18.7`), while keeping `unmatched_predictions` low (`27.0` vs `353` on `STAGE1_BASELINE`).
   - It even outperforms the multi-emission `STAGE1_BASELINE` (`33.99%` Mask mAP18) by **+9.26 pp** (`+316.7 rescue / -20.7 damage`) while strictly honoring **1 prediction per bean**.
   - Multi-seed ensemble **`V2_ENS3_LIN55`** halves damages to only **-10** (`+285 rescue`) with `43.19%` Mask mAP18.
3. **Per-Class Out-of-Distribution Gains (`V2_SEED0_LIN55` vs `STAGE1_TOP1`)**:
   - 17 of 18 primary classes gained instance accuracy and all 18 gained Mask AP: notably `biji_gelondong` (`+37` beans, `+51.06 pp` AP), `biji_coklat` (`+36`, `+47.77 pp`), `biji_bertutul_tutul` (`+32`, `+38.91 pp`), `biji_muda` (`+29`, `+30.11 pp`), `biji_berlubang_lebih_satu` (`+28`, `+34.33 pp`), and `kulit_kopi_ukuran_besar` (`+28`, `+41.36 pp`).
4. **Remaining Cross-Domain Gap (`~43%` Group A vs `~88%` Fold A Val)**:
   - Because Fold A training groups B/C consist mainly of multi-bean tray layouts whereas Group A (`V1/V2`) captures single beans zoomed closer into the 640×640 frame, relative-frame size features (`GEOM_DIM=4`) and Stage-1's `0.45 * P_S1` prior still induce confusion on size-tiered hull classes (`kulit_tanduk_ukuran_sedang -> kecil`, `biji_kulit_tanduk <-> kulit_tanduk_ukuran_besar`) and over-represented `biji_hitam_pecah`.

Source: [group_a_metrics.csv](evidence/auliya-group-a-oneshot-v1/run_lin55_v1/group_a_metrics.csv), [group_a_per_class_pp.csv](evidence/auliya-group-a-oneshot-v1/run_lin55_v1/group_a_per_class_pp.csv), [group_a_summary.json](evidence/auliya-group-a-oneshot-v1/run_lin55_v1/group_a_summary.json).
