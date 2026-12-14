# Auliya B→C: What raised Haar's hole AP?

Frozen seed-42 YOLO26n-seg checkpoints from the 50-epoch RGB/AF2/Haar pilot.
Only validation group C is used. The audit does not train, select a new
threshold, open held-out group A, or alter the original result files.

## Matched-instance diagnostic

`tools/auliya_bc_paired_holes.py` checks all 129 annotated hole objects in the
79 C images containing them. It chooses the identical raw anchor across the
three models by geometry, and uses the identical annotated box to crop each
predicted mask. This matches 128 targets; a separate check uses native
end-to-end outputs matched by box geometry. It is not precision or AP:
images without hole targets were not used in this stage.

| Diagnostic | RGB | AF2 | Haar |
| --- | ---: | ---: | ---: |
| Correct when forced to choose single vs multiple (128 paired targets) | 59 | 67 | 55 |
| Mean mask IoU in the same boxes | 81.88% | 82.28% | 82.00% |
| Mean mask IoU in the same boxes, multiple-hole class only | 82.94% | 83.50% | 82.98% |
| Single-hole targets with a correct native candidate scoring ≥.25, among 68 | 6 | 2 | 5 |
| Multiple-hole targets with a correct native candidate scoring ≥.25, among 61 | 11 | 0 | 18 |

Candidate availability uses box IoU ≥.50 without one-to-one assignment or
mask correctness. It is not recall at an operating point. Haar did not
improve the forced two-way distinction; its mask change at the fixed crop
was small. More multiple-hole targets had a strong correct candidate, but
the matched-object result alone could not measure false positives.

## Full validation replay and attribution method

`tools/auliya_bc_hole_fp_audit.py` extracts only the verified C validation
inventory (all 420 images including those with no annotated hole object).
It replays the same Ultralytics 8.4.96 mask evaluation and verifies the
two per-class mask AP endpoints against the archived reports. There are 68
single-hole annotations and 61 multiple-hole annotations. A mask true/false
positive uses the validator's native class-aware match, at each of the ten
mask IoU thresholds (.50–.95); Box AP is reported separately.

For a within-class diagnostic, rank the original true/false streams by their
scores. Swap the two streams between RGB and a treatment at fixed GT counts.
Then split each stream into its count and score distribution (empirical
quantile resampling at a fixed count), averaging marginal effects across all
four-factor swap orders. This accounting adds to the measured AP change;
it is not a model intervention. TP count can reflect changes in label or in
overlap/matching; score distributions are conditional on the TP or FP
decision. The tool reports empty-distribution fallbacks and ranking-tie
drift. At .50 mask IoU, a coarse FP subtype checks whether the prediction's
box overlaps its own class, another class, or no object (box IoU ≥.50);
same-class overlaps can include duplicates or inaccurate masks.

All raw outputs are kept in `outputs/auliya-bc-paired-holes-v1/`, outside Git.

## Full C results

The CPU replay matched all six historical mask-AP values within 0.00024 pp.
The hybrid endpoint reorder drift and empty-distribution fallback count
were both zero for these comparisons.

| Class | Method | Box AP50–95 | Mask AP50–95 | Mask TP / FP at IoU .50 and score ≥.25 | Mask TP / FP at IoU .50 and score ≥.001 |
| --- | --- | ---: | ---: | ---: | ---: |
| Multiple-hole | RGB | 12.98% | 11.68% | 13 / 36 | 57 / 2,635 |
| Multiple-hole | AF2 | 8.29% | 7.59% | 0 / 66 | 58 / 2,985 |
| Multiple-hole | Haar | 16.45% | 15.03% | 17 / 44 | 58 / 2,888 |
| Single-hole | RGB | 18.28% | 16.37% | 5 / 15 | 64 / 2,143 |
| Single-hole | AF2 | 19.23% | 16.92% | 2 / 6 | 66 / 2,035 |
| Single-hole | Haar | 19.38% | 17.16% | 5 / 11 | 63 / 2,207 |

| Treatment vs RGB | Class | Δ mask AP | TP count | TP scores | FP count | FP scores |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| AF2 | Multiple-hole | −4.09 | +0.31 | −1.40 | −0.95 | −2.05 |
| Haar | Multiple-hole | +3.35 | +0.42 | +4.15 | −0.93 | −0.28 |
| AF2 | Single-hole | +0.55 | +0.51 | −3.36 | +0.60 | +2.81 |
| Haar | Single-hole | +0.78 | −0.42 | −0.67 | −0.28 | +2.15 |

All effects are percentage points; rows may not sum after rounding. Swapping
whole streams (without score resampling) agrees: for Haar, TP/FP effects are
**+4.56 / −1.22 pp** on Multiple-hole and **−1.08 / +1.86 pp** on Single-hole.

- **Multiple-hole:** Haar raises the ranking of true positives despite more
  false positives. At mask IoU .50 its TP score median rises from .042 to
  .072, and post-threshold FP count goes up, not down. AF2's median TP score
  also rises, but it produces 66 high-scoring FP and no TP at .25; looking
  only at a median would miss the overlapping TP/FP score distributions.
- **Single-hole:** Haar has more low-threshold FP, not fewer overall. The
  FP score distribution is less damaging to AP: fewer false positives
  pass .25 with the same five true positives. Both Haar and AF2 owe their
  small AP gains here to the FP side of the ranking.
- At score ≥.25, all six run/class FP cohorts overlapped an object from a
  different annotated class (box IoU ≥.50; none met the same-class box
  criterion). These are mostly class confusions by the audit rule, not
  empty-background proposals. The conclusion supports score ranking, not a
  stronger ability to count holes; it is descriptive of this validation run.

Summary JSON: `outputs/auliya-bc-paired-holes-v1/full_c_false_positive_audit.json`.

## Which classes became high-score hole false positives?

`tools/auliya_bc_hole_fp_sources.py` scans all 420-image caches for any hole
prediction at score ≥.25. It replays just those images, keeping the original
rectangular canvas. The target labels, the high-score prediction classes and
scores, and their IoU-.50 TP/FP assignments must reproduce the cache. Each
hole FP is linked to the annotation with highest box IoU ≥.50. A first-to-second
IoU gap below .05 is reported as ambiguous rather than treated as conclusive
evidence of the source class.

To screen a correction without training, keep only the highest scoring
output at each exactly identical decoded box and redo class-aware mask
matching. Also count FPs with a higher-scoring correct alternative at a
near-identical box (IoU ≥.90). The correction screen can only remove boxes,
so the skipped images cannot contribute any new hole predictions above .25.
These are thresholded counts, not an AP promotion or a rule tuned on C.

The sparse replay reproduced all high-score hole decisions (55 RGB, 54 AF2,
68 Haar images). All **178** FPs could be attributed to a different
annotated object with no ambiguity under the .05 IoU-gap rule. The most
frequent annotated source classes were:

| Predicted as | Method | Top annotated sources | Total FP |
| --- | --- | --- | ---: |
| Multiple-hole | RGB | Spotted 13, Single-hole 7, Normal 4 | 36 |
| Multiple-hole | AF2 | Parchment-covered bean 24, Spotted 20, Large parchment 5 | 66 |
| Multiple-hole | Haar | Spotted 16, Parchment-covered bean 10, Single-hole 7 | 44 |
| Single-hole | RGB | Normal 6, Spotted 3, Brown 2 and Multiple-hole 2 | 15 |
| Single-hole | AF2 | Normal 3, Immature 1, Parchment-covered bean 1 and Brown 1 | 6 |
| Single-hole | Haar | Normal 5, Immature 2, Spotted 2 | 11 |

For Haar Multiple-hole, Spotted and Parchment-covered bean account for
26/44 errors, whereas Single-hole accounts for 7/44. Only 7/44 had a stronger
correct alternative already emitted at an identical or near-identical box.
Within the two targeted rivals, only 6/26 had that stronger correct label
at the exact box (RGB 3/16, AF2 2/44). Removing extra outputs can therefore
reduce FP without necessarily exposing the correct label; class confusion
remains after deduplication.

| Method | Multiple-hole TP / FP: native → exact-box top-1 | Single-hole TP / FP: native → exact-box top-1 |
| --- | ---: | ---: |
| RGB | 13 / 36 → 12 / 16 | 5 / 15 → 0 / 8 |
| AF2 | 0 / 66 → 0 / 21 | 2 / 6 → 0 / 1 |
| Haar | 17 / 44 → 16 / 23 | 5 / 11 → 0 / 4 |

Do not apply an all-class highest-score-only rule. A post-hoc lead—not a
validated change—is to test targeted suppression of secondary **Multiple-hole**
outputs when an identical box already has a stronger Spotted or
Parchment-covered prediction. Evaluate classwise AP and TP loss before any
adoption; Single-hole should stay unchanged in this comparison. The remaining
errors motivate comparing visible holes against those two confusing classes,
not a one-vs-many counter. No test data or retraining.

Per-image traces: `outputs/auliya-bc-paired-holes-v1/high_score_fp_sources.json`.
