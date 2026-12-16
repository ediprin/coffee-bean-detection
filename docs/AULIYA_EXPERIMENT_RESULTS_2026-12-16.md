# Auliya experiment results — evidence snapshot, 2026-12-16

Scope: experiment outputs available under the 12 Auliya experiment groups in the project Drive at the snapshot date. Original quantitative files are retained without editing; the evidence manifest records their locations, SHA-256 for Git-versioned files, and external-only artifacts. This is a research log, not a claim of independent test-set superiority.

## Experimental history

| Group (directory name in evidence) | Status and purpose |
| --- | --- |
| auliya-robusta-sni-frequency-v1 | Historical 50-epoch seed-42 RGB/HAAR/AF2 validation, distinct protocol; not the official fold-A benchmark. |
| auliya-official-fold-a-frequency-v1 | Completed seed-0 RGB/HAAR/AF2 baseline; 80 epochs. |
| auliya-official-fold-a-haar-mask2-v1 | Completed HAAR_MASK2 training and paired grid-4/grid-2 evaluation. |
| auliya-official-fold-a-rgbmargin1-v1 | RGBMARGIN1 completed (73 epochs); paired comparison to RGB. Negative result retained. |
| auliya-official-fold-a-rgb-mask2-factorial-v1 | Completed RGB_MASK2 training; four-arm comparison of input preprocessing and mask resolution. |
| auliya-complementarity-colab-six-v1 | Six frozen checkpoints; paired rescue/damage, subset/per-class and oracle analyses. Oracles use ground truth; not deployable routing performance. |
| auliya-visual-cue-audit-v1 | Exploratory feature associations, cue redundancy and paired classification; source identity limitations retained. |
| auliya-controlled-cue-intervention-v1 | Controlled inference perturbations vs noise; exploratory pointwise intervals. |
| auliya-directional-selectivity-v2 | Three completed repetitions with matching frozen checkpoint hashes; one empty run folder (not a result). Repetitions are not independent training seeds. |
| auliya-frequency-angular-response-surface-v1 | Response surface with HAAR_MASK2 and RGB_MASK2; exploratory shortlist including isotropic, angular and matched-isotropic candidates. |
| auliya-frequency-attenuation-training-v1 | Two completed seed-0 arms (T1_HAAR, T3_HAAR_ISO, 80 epochs) plus frozen-checkpoint bridge for ISO/ANG/MATCHED_ISO. No claim that other planned arms/seeds completed. |
| auliya-train-inference-crossed-v1 | Four frozen train/inference combinations; single seed, validation only, with paired instance contrasts. |

## Historical baseline and controlled ablations

All values below are percentages of the recorded mask AP metrics for the 18 primary classes; rows use their own documented validation protocol. Do not combine the historical 50-epoch run with the official fold.

| Protocol / arm | Mask mAP50–95 | Bottom-3 AP | Worst AP |
| --- | ---: | ---: | ---: |
| Historical RGB | 21.27 | 6.47 | 5.30 |
| Historical HAAR | 20.70 | 7.39 | 5.69 |
| Historical AF2 | 21.98 | 5.58 | 4.57 |
| Official RGB | 82.67 | 72.68 | 72.27 |
| Official HAAR | 82.91 | 74.93 | 72.90 |
| Official AF2 | 82.12 | 72.92 | 72.75 |
| Official HAAR_MASK2 | 83.04 | 74.47 | 72.77 |
| Official RGB_MASK2 | 80.07 | 70.78 | 69.87 |
| Official RGBMARGIN1 | 81.06 | 71.14 | 70.58 |

Source: each arm's `validation_result.json`. HAAR improves the official baseline by 0.24 pp mAP and 2.24 pp Bottom-3, but changes are descriptive. RGBMARGIN1 decreases mask mAP by 1.61 pp and box mAP (21 classes) by 2.24 pp versus RGB in `paired_classification.json`.

The factorial report gives the following grid-2 results for the 18 primary classes (grid-4 results above, see `factorial_validation.json` for both grids and all contrasts):

| Arm | Mask mAP50–95 | Bottom-3 AP | Worst AP | Mask AP95 |
| --- | ---: | ---: | ---: | ---: |
| RGB | 85.59 | 75.39 | 73.50 | 18.30 |
| HAAR | 86.17 | 79.94 | 79.01 | 17.83 |
| RGB_MASK2 | 87.47 | 77.82 | 75.67 | 43.86 |
| HAAR_MASK2 | 90.51 | 83.09 | 80.55 | 53.50 |

Mask-grid changes and input preprocessing are separate factors. The improvement in strict mask AP at grid 2 is not proof of improved fine-grained semantic discrimination. In the six-checkpoint complementarity audit (grid 2, confidence 0.25, box match IoU 0.5), semantic-correct counts were RGB/HAAR 266/302 each, AF2 261, RGB_MASK2 265, HAAR_MASK2 261, RGBMARGIN1 253. Positive and negative paired transitions coexist. Ground-truth-dependent oracle results are diagnostic upper bounds, not a trained fusion improvement.

The visual-cue audit examined 52 features and 832 associations (119 images; 302 primary GT; 238 same-class ambiguous instances for native identity linkage). It is exploratory, with GT correspondence limits and no causal interpretation. The controlled perturbation study found, among other exploratory contrasts, HAAR diagonal attenuation at dose 1 versus noise +3.97 pp correctness (pointwise interval +0.33 to +8.10 pp); directional-v2 legacy contrast had p=0.0881, q=0.40864 in the latest run. A high-diagonal vs high-diagonal-amplitude primary contrast on HAAR_MASK2 gave +7.28 pp, q=0.048 in the same run. This does not establish angular superiority over isotropic attenuation. Full contrasts and negative results are preserved.

## Frequency response surface and bridge

Frozen HAAR_MASK2 validation shortlist (see `shortlist.json`, `candidate_ranking.csv`, `surface_contrasts.csv`, and bridge report):

| Policy | Sigma | Angular mix | Dose | Local correct (70) | Mask mAP delta (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Identity | — | — | 0 | 56 | 0 |
| ISO | 0.12 | 0 | 0.50 | 62 | +0.4595 |
| ANG | 0.18 | 0.5 | 0.75 | 60 | +0.2914 |
| MATCHED_ISO | 0.18 | 0 | 0.75 | 61 | +0.2653 |

ISO was descriptively preferable on local correctness; ANG did not surpass its matched isotropic control on that endpoint. Selection uses the same validation fold and therefore is not an independent confirmation.

## Latest crossed train/inference evaluation (2026-12-16)

119 validation images; 302 primary GT, of which 70 local-defect GT; 21-class head, 18 primary classes for mask mAP, box mAP measured on all 21. Grid 2. Seed 0.

| Training arm | Inference | Mask mAP50–95 (%) | Bottom-3 (%) | Worst (%) | Mask AP95 (%) | Box mAP (%) | Correct primary | Correct local | Unmatched predictions |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| T1_HAAR | NONE | 90.51 | 83.09 | 80.55 | 53.50 | 93.71 | 261/302 | 56/70 | 64 |
| T1_HAAR | ISO | 90.97 | 83.96 | 81.54 | 55.16 | 94.25 | 270/302 | 62/70 | 58 |
| T3_HAAR_ISO | NONE | 86.95 | 76.53 | 70.16 | 39.31 | 92.22 | 254/302 | 49/70 | 61 |
| T3_HAAR_ISO | ISO | 88.46 | 81.54 | 79.44 | 40.69 | 93.65 | 262/302 | 54/70 | 55 |

Source: [crossed metrics](evidence/auliya-experiments-2026-12-16/auliya-train-inference-crossed-v1/20261216T053631089852Z/crossed_metrics.csv), [AP contrasts](evidence/auliya-experiments-2026-12-16/auliya-train-inference-crossed-v1/20261216T053631089852Z/ap_contrasts_pp.csv), and [paired correctness contrasts](evidence/auliya-experiments-2026-12-16/auliya-train-inference-crossed-v1/20261216T053631089852Z/paired_contrasts.csv). Diagonal reproduction drift was 0 pp for all five recorded AP endpoints.

- ISO at inference on T1: +0.4595 pp mask mAP, +8.57 pp local correctness (6 rescues, 0 damages; p=0.1277, BH q=0.3831).
- ISO at inference on T3: +1.5063 pp mask mAP, +7.14 pp local correctness (7 rescues, 2 damages; p=0.1251, q=0.3831).
- ISO training conditional on identity inference: -3.5626 pp mask mAP, -10.00 pp local correctness. Conditional on ISO inference: -2.5159 pp mask mAP, -11.43 pp local correctness.
- Joint ISO train+inference versus baseline T1/NONE: -2.0564 pp mask mAP, -2.86 pp local correctness, +1 correct primary GT, -9 unmatched predictions.
- No crossed correctness contrast survives BH at 0.05 across the 12 tests. AP contrasts are descriptive, not hypothesis tests.

Interpretation: inference-only ISO is promising on this fold, while ISO during training under the implemented protocol is not supported. Do not claim a general benefit of frequency-angular preprocessing, a proven mechanism, or superior generalization. Training and inference apply the filter in different pipeline contexts (augmentation/canvas versus unpadded content); whether this explains the gap remains untested. The paired bootstrap intervals describe image sampling conditional on fixed checkpoints, not variation across training seeds. Independent held-out evaluation after freezing decisions, and multiple training seeds, are needed before confirmatory claims.

## Reproducibility and archival scope

[Evidence manifest](evidence/auliya-experiments-2026-12-16/manifest.json) covers every file listed in the 12 experiment groups, apart from contents of heavyweight weights and review-crop directories (directory references retained). The 141 original CSV/JSON files copied here are byte-preserving, with SHA-256 and Git blob SHAs. To avoid bloating the repository, large raw tables (>400,000 bytes), training logs, binary archives and partial intermediate copies are referenced in Drive rather than duplicated in Git. Dataset images and model weights remain in Drive; no Drive permissions changed. Empty directories are listed, not treated as completed results. No source code, training, test access, or branch-main update is part of this archive commit. 

