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
