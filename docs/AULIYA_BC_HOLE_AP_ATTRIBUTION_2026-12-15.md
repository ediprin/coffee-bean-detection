# Auliya B→C: What raised Haar's hole AP?

Frozen seed-42 YOLO26n-seg checkpoints from the 50-epoch RGB/AF2/Haar pilot.
Only validation group C is used. The audit does not train, select a new
threshold, open held-out group A, or alter the original result files.

**Final status (2026-12-15): audit complete; stop filter experiments.** See
the [final decision and thesis claim boundary](#final-decision-and-thesis-claim-boundary).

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

## Targeted exact-box rival filter

`tools/auliya_bc_hole_rival_filter.py` applies one rule to the frozen native
outputs: remove only **Multiple-hole** if a **Spotted** or **Parchment-covered
bean** prediction at identical coordinates has a **strictly higher** score.
Ties are retained. No threshold or box tolerance is fitted. The rule was
motivated by the previous descriptive C audit, so this remains post-hoc
development evidence, not a held-out confirmation.

AP uses all 420 images and every native prediction down to the validator's
minimum score. Scenes for which neither rival's score could exceed a target
score are reused unchanged from the verified C cache. All other scenes replay
in their original batch and canvas; cached prediction order, scores and labels
are checked. For modified images the original TP mask/box flags must replay
exactly; the surviving Multiple-hole predictions are then matched again.
Non-target outputs are unchanged. No training, threshold search or group A.

| Method | Mask AP50–95: native → filter (Δ pp) | Mask AP50: native → filter | Box AP50–95: native → filter | Mask TP / FP at score ≥ .25: native → filter | Mask TP / FP at score ≥ .001: native → filter |
| --- | ---: | ---: | ---: | ---: | ---: |
| RGB | 11.68% → 11.02% (−0.66) | 13.04% → 12.23% | 12.98% → 11.96% | 13 / 36 → 13 / 31 | 57 / 2,635 → 42 / 1,458 |
| AF2 | 7.59% → 7.67% (+0.08) | 8.67% → 8.76% | 8.29% → 8.32% | 0 / 66 → 0 / 60 | 58 / 2,985 → 56 / 2,199 |
| Haar | 15.03% → 16.58% (+1.55) | 16.88% → 18.58% | 16.45% → 17.92% | 17 / 44 → 17 / 32 | 58 / 2,888 → 52 / 1,725 |

All counts use IoU ≥ .50. Box TP/FP at score ≥ .25 were identical to the
mask counts shown. For Single-hole, mask AP50–95 and TP/FP at both reported
cutoffs were unchanged in all three arms. The filter removed 1,192 RGB,
788 AF2, and 1,169 Haar predictions across all scores. In Haar, 752 were
suppressed by Spotted and 417 by Parchment-covered bean (the highest-scoring
eligible rival for each removed prediction, not a ground-truth attribution).

**Interpretation:** This filter helps Haar on C by suppressing competing
Multiple-hole outputs, not by improving masks or learning to count holes.
At score ≥ .25 it eliminates 12/44 of Haar's false positives with 17/17 TPs
retained; at score ≥ .001 its TP count falls from 58 to 52. Reducing FPs is
not enough by itself: RGB loses AP and AF2 has no TP at .25 either way.
Keep the rule as a Haar-specific diagnostic finding; do not promote it as a
general filter or claim held-out gains from this C-only analysis.

Raw counts and per-image removals:
`outputs/auliya-bc-paired-holes-v1/hole_rival_filter_result.json` (local output).

### Haar: separate the two rivals

The `--haar-breakdown-reference` mode replays the same Haar checkpoint once
and evaluates Bertutul-only, Berkulit Tanduk-only, and their union against the
unfiltered stream. It checks that the union equals the combined filter per
image and that the combined AP, counts and removed candidates reproduce the
original Haar report exactly. Each filtered stream recomputes the target's
class-aware matches. Counts of removed native TP/FP predictions and net
TP/FP changes after rematching are reported separately: a survivor can take
over a ground-truth match after a TP is removed. Only the 420 C images are
used; no training, tuning, or group A access.

| Haar filter | Multiple-hole mask AP50–95 (Δ vs native) | Mask AP50 | Box AP50–95 | Mask TP / FP at score ≥ .25 | Native FP / TP removed at score ≥ .25 |
| --- | ---: | ---: | ---: | ---: | ---: |
| None | 15.03% | 16.88% | 16.45% | 17 / 44 | 0 / 0 |
| Bertutul only | 14.83% (−0.20 pp) | 16.63% | 16.05% | 17 / 42 | 2 / 0 |
| Berkulit Tanduk only | 16.66% (+1.63 pp) | 18.68% | 18.26% | 17 / 34 | 10 / 0 |
| Combined | 16.58% (+1.55 pp) | 18.58% | 17.92% | 17 / 32 | 12 / 0 |

| Haar filter | Native FP / TP removed at score ≥ .001 | Net FP / TP reduction after rematching | Remaining mask TP / FP |
| --- | ---: | ---: | ---: |
| None | 0 / 0 | 0 / 0 | 58 / 2,888 |
| Bertutul only | 805 / 11 | 812 / 4 | 54 / 2,076 |
| Berkulit Tanduk only | 476 / 4 | 478 / 2 | 56 / 2,410 |
| Combined | 1,155 / 14 | 1,163 / 6 | 52 / 1,725 |

Counts use IoU ≥ .50; AP uses the full native score range. At the .25 cutoff
the box counts agree with the mask counts. The single-rival removal sets
overlap by 127 predictions at score ≥ .001 and by zero at score ≥ .25.
Single-hole mask AP50–95 was unchanged in all conditions.

**Interpretation:** Berkulit Tanduk alone accounts for 10 of the 12
high-score false positives removed by the combined rule and has the best
observed AP on C (+0.08 pp over the combined rule). Adding Bertutul removes
two more high-score false positives, but at .001 the net TP loss grows from
two to six. Bertutul alone lowers AP. Prefer Berkulit Tanduk alone as the
simpler candidate if choosing on these C diagnostics; the small AP gap is
descriptive, not evidence of a held-out improvement. No masks or model
weights were modified.

Raw counts and per-image removals:
`outputs/auliya-bc-paired-holes-v1/haar_hole_rival_breakdown_result.json` (local output).

### Haar: audit the 34 false positives left by Berkulit Tanduk-only

`tools/auliya_bc_haar_remaining_fp.py` audits the exact surviving detections
at score ≥ .25 and mask IoU .50. It uses the immutable 420-image C inventory
and replays the original batches containing the 55 scenes with a target
score ≥ .25 before suppression. Archived scores, native TP flags and the
per-image removal traces must agree. The audit reproduces 17 TP / 44 FP
before filtering and 17 TP / 34 FP after, for both mask and box counts.
No filter or confidence/IoU cutoff was changed. Group membership comes
from the frozen manifest, not the legacy filenames. No training or group A.

All **34 FP across 30 images** correspond to an unambiguous annotation of
another class. Every FP has both box and mask IoU ≥ .50 to its source object.
There are zero same-class duplicate matches, zero box misses/background
cases, zero same-class mask misses, and zero unresolved matching conflicts.

| Annotated class | Residual FP | Correct class lower at identical box | Correct class higher at identical box | No correct class at identical box |
| --- | ---: | ---: | ---: | ---: |
| Biji Bertutul-tutul | 14 | 14 | 0 | 0 |
| Biji Berlubang Satu | 7 | 6 | 1 | 0 |
| Biji Berkulit Tanduk | 4 | 4 | 0 | 0 |
| Biji Normal | 3 | 3 | 0 | 0 |
| Biji Hitam | 2 | 0 | 0 | 2 |
| Biji Hitam Sebagian | 2 | 2 | 0 | 0 |
| Kulit Tanduk Ukuran Kecil | 1 | 1 | 0 | 0 |
| Kulit Tanduk Ukuran Besar | 1 | 0 | 0 | 1 |
| **Total** | **34** | **30** | **1** | **3** |

No scores tie. The correct class is present at the identical box for
31/34 FP, but ranked below Multiple-hole in 30/34. Of those 30 lower
correct scores, only four reach .25; the median gap behind the FP is
about .235 on the 0–1 score scale. The sole higher-scored exact-box case
is Single-hole (.317 correct vs .268 Multiple-hole). As a descriptive
cross-check using the previous near-box convention (box IoU ≥ .90 between
predictions and ≥ .50 to the GT), two Biji Hitam cases gain a lower-scored
alternative. That leaves 32 lower, one higher, and one absent. The absent
Kulit Tanduk Ukuran Besar case also has no correctly labeled candidate
with box IoU ≥ .50 to the same GT. “Absent” refers only to the emitted
native prediction stream, not to raw logits.

**Interpretation:** The main failure is wrong class ranking, not missing
geometry. This does not justify adding another higher-score same-box
filter: all 14 Bertutul cases and six of seven Single-hole cases would
still remain on the observed scores. Prioritize why Bertutul and
Single-hole lose against Multiple-hole on already well-localized objects;
these two classes explain 21/34 residual FP. This is a C-only diagnostic.

Per-candidate geometry and scores:
`outputs/auliya-bc-paired-holes-v1/haar_remaining_fp_result.json` (local output).

### Haar: can exact-box score margins separate the 21 rival FP from the 17 TP?

Use the unchanged Berkulit Tanduk-only output at score ≥ .25 and mask
IoU .50. The `--margin-reference` mode checks the entire prior residual-FP
report for exact replay before comparing the 17 TP with the 14 FP on
Bertutul and seven FP on Single-hole. For each rival the margin is the
Multiple-hole score minus the highest emitted rival score at numerically
identical box coordinates. Missing rivals are not imputed. The two-rival
margin subtracts the stronger rival and is observed only when both appear.
Concordance is the fraction of observed TP–FP pairs ranked TP first, with
half credit for ties; the raw target score is compared on the same subset.
This is a score audit, not a threshold sweep or a trained classifier. No A.

Both rivals are emitted at the exact box in all 38 audited detections. The
target score alone has near-identical medians for TP and pooled FP (0.341
vs 0.342) and 51.0% concordance. The margin comparisons below use the same
17 TP in each row. Scores and margins are on the 0–1 score scale (margins
can be negative).

| Margin against | FP cohort | TP median [min, max] | FP median [min, max] | Margin concordance | Target score alone, same cohort |
| --- | --- | ---: | ---: | ---: | ---: |
| Bertutul | 14 Bertutul FP | 0.318 [0.237, 0.423] | 0.218 [0.004, 0.378] | 79.4% | 54.2% |
| Single-hole | 7 Single-hole FP | 0.326 [0.249, 0.435] | 0.250 [−0.049, 0.525] | 64.7% | 44.5% |
| Bertutul | All 21 FP | 0.318 [0.237, 0.423] | 0.201 [−0.186, 0.494] | 74.2% | 51.0% |
| Single-hole | All 21 FP | 0.326 [0.249, 0.435] | 0.309 [−0.049, 0.525] | 62.7% | 51.0% |
| Stronger of both | All 21 FP | 0.318 [0.237, 0.423] | 0.201 [−0.186, 0.494] | 74.8% | 51.0% |

**Interpretation:** The Bertutul margin is more informative than raw target
confidence on these selected C cases, but none of the ranges is cleanly
separated. In 87 of 357 TP–FP comparisons an FP has at least as large a
margin as a TP against *both* rivals. No decision score that only rewards
larger margins against both rivals can perfectly separate even this subset.
The concordances are descriptive over 17 TP images and 19 FP images, not
out-of-sample estimates. Do not turn the observed ranges into a new cutoff.

Per-detection scores and margins:
`outputs/auliya-bc-paired-holes-v1/haar_hole_margin_result.json` (local output).

### Haar: label-blind visual review of the same 38 detections

The visual replay must reproduce the full frozen margin report exactly. It
crops the same decoded box from the original C photograph and from the
640-scale letterboxed tensor after the checkpoint's fixed Haar enhancer.
The source crop inverts both resize ratios and padding; panels only enlarge
pixels for display. They show shuffled IDs, not labels, prediction scores
or cohort. A single reviewer rates the visible morphology before joining
the labels: surface marks, one pit-like feature, multiple pit-like features,
one pit-like feature plus surface marks, or ambiguous. A pit-like feature
means an apparent localized depression/opening with a discernible edge, not
every dark pixel or ring. This is visual description, not physical defect
verification or attribution of the model's internal decision. The follow-up
focus is the top three FP per true rival by its own margin, and the top five
overall by margin against the stronger of the two rivals. No operating
cutoff change, training, or group A access.

| Annotation and outcome | Surface marks | One pit-like feature | One pit-like feature + marks | Multiple distinct pits | Ambiguous |
| --- | ---: | ---: | ---: | ---: | ---: |
| Bertutul, predicted Multiple-hole (14 FP) | 11 | 0 | 0 | 0 | 3 |
| Single-hole, predicted Multiple-hole (7 FP) | 0 | 5 | 1 | 0 | 1 |
| Multiple-hole, correctly predicted (17 TP) | 0 | 16 | 1 | 0 | 0 |

The highest own-rival margins show two recurring confusions:

| True class | Blind ID | Score Multiple-hole / true class | Margin | Visible cue |
| --- | --- | ---: | ---: | --- |
| Bertutul | V14 | .422 / .044 | +.378 | Blotchy surface and edge notch; no discrete holes resolved |
| Bertutul | V08 | .512 / .144 | +.369 | Same-looking motif of brown marks and a side indentation |
| Bertutul | V22 | .328 / .022 | +.306 | Brown surface patch cluster and darker notch on the rim |
| Single-hole | V17 | .588 / .063 | +.525 | One dark pit-like endpoint of a diagonal cleft |
| Single-hole | V16 | .570 / .053 | +.517 | One dark feature at the cleft tip; rough edges, no clearly independent second pit |
| Single-hole | V24 | .363 / .051 | +.312 | Creased greenish surface; no separate pit can be resolved confidently |

The top five after taking the stronger rival on each box are V17, V16,
V14, V08 and V24. The spots/clefts are visible in the original crops as well
as the Haar input; these panels cannot isolate the causal effect of the
Haar transform or establish what the model attended to.

**Important limit:** 16/17 TP share a strikingly similar motif: one dark
feature at the top of a long vertical cleft. Nine Bertutul FP share the
mottled side-notch motif, and five Single-hole FP share a diagonal cleft
with a dark tip. These are manually noted visual recurrences, not verified
physical bean identities, and the 38 detections should not be read as
38 independent appearances. No reviewed crop resolves multiple distinct
punctures under the conservative rubric, even among the annotated TP.
That does not prove annotation error: the photo may not resolve additional
holes, the decisive cue may be outside the visible face, or the class may
reflect the original source label. It does mean this result cannot support
a claim that Haar is counting holes. The next diagnostic should check
source-object/template recurrence and the label/visibility contract within
B/C before designing another score rule.

Blind [ratings](AULIYA_BC_HAAR_HOLE_VISUAL_RATINGS_2026-12-15.csv) were
recorded before joining scores/outcomes. Pixels, the key, and the review
report are local in `outputs/auliya-bc-paired-holes-v1/haar_blind_visual/`.

### Haar: crop recurrence and whether Multiple-hole is photo-verifiable

The Zenodo v2 `README.txt` describes C as V5 and says physical beans were
photographed repeatedly within an acquisition variation. The accompanying
manifest identifies image, series, number, class and variation, but does not
map each polygon to a physical specimen ID, the opposite side, or a counted
defect record. This audit checks the same 38 detections in C only. It does
not compare specimens across B/C or test the stated between-group separation.

The frozen margin replay recovered each matched annotation. The native JPEG
and YOLO polygon were then read only for the selected manifest-C cases.
All 38 polygons matched uniquely by class and geometry (minimum box IoU
0.999997). The 38 object crops come from 35 distinct JPEGs. For each of the
703 object pairs, `tools/auliya_bc_haar_crop_provenance.py` compares SIFT
features inside the bean contour, estimates a similarity transform from
mutual matches, then measures local texture correlation over the aligned
interior. This is image registration, not a change to any detector cutoff.

| Recurring motif | Occurrences / distinct JPEGs | Registered pairs | Median inliers | Detail correlation, median [range] |
| --- | ---: | ---: | ---: | ---: |
| Vertical cleft with one dark tip (TP) | 16 / 16 | 120 / 120 | 158.5 | .970 [.706, .984] |
| Mottled surface and side notch (Bertutul FP) | 9 / 9 | 36 / 36 | 285 | .910 [.876, .948] |
| Diagonal cleft with one dark tip (Single-hole FP) | 5 / 5 | 10 / 10 | 244 | .947 [.937, .977] |
| Same annotated class, different motif (control) | — | 0 / 82 | 0 | — |
| Different annotated class (control) | — | 0 / 455 | 0 | — |

The weakest pair in every recurring motif still has at least 72 geometrically
consistent feature matches; controls have at most three. No pair of extracted
native crops is pixel-identical. Thus 30/38 detections fall into three strongly
repeated surface/crop families, not just three similar colors or shapes.
Different JPEGs and nonidentical crops rule out literal equality of the
exported crops, but do not distinguish repeated photographs of the same bean
from differently transformed copies of a common source crop. The dataset
README is consistent with repeated physical specimens; individual identities
remain unverified. These counts describe detections, not independent beans.

**Label check:** All 17 TP have a class-0 (`biji_berlubang_lebih_satu`)
polygon in the supplied annotation files. They are from 17 native
3,000 × 4,000 JPEGs, but each bean occupies only about 178–198 by 218–277
pixels. In the native crops as in the blind panels, the repeated 16 show one
clear pit-like end and a continuous cleft; the other (V15) shows one prominent
dark feature and irregular folds with no confidently separate second hole.
Thus class membership is reproducible **from the annotation**, but more
than one separate opening is not confidently verified **from the visible
photo** in these 17 cases. The polygons outline instances and do not store
hole count or locations. This is not a finding that the labels are wrong:
additional holes could be on another face or not resolved in these captures.
Independent verification would require linked specimen images or defect
counts from the source, not another score filter on these appearances.

Native bean crops and the complete pairwise report are local in
`outputs/auliya-bc-paired-holes-v1/haar_crop_provenance/`. No model weights,
thresholds, data splits, or group A inputs were changed or opened.

## Final decision and thesis claim boundary

**Decision: close the Haar B→C filter audit.** Keep the unfiltered Haar
checkpoint as the reported experimental endpoint. Record the Berkulit
Tanduk-only filter as a post-hoc C diagnostic, not as a promoted model or a
recommended operating rule. Do not add rivals, sweep margins or thresholds,
or run further filter experiments for this audit. Held-out group A stays
closed. This closing decision does not authorize any new run.

- **What improved in C.** With the same seed-42 B→C protocol, native
  Multiple-hole mask AP50–95 was 15.03% for Haar, versus 11.68% for RGB and
  7.59% for AF2. The matched decomposition associated Haar's gain over RGB
  mostly with higher-ranked true positives, not fewer false positives.
  In matched boxes, mean mask IoU on Multiple-hole was 82.98% vs RGB's
  82.94%. The forced Single-hole vs Multiple-hole decision did not improve
  (55/128 correct for Haar, 59/128 RGB, 67/128 AF2).
- **What the filter did.** Berkulit Tanduk-only suppression raised Haar
  Multiple-hole mask AP50–95 from 15.03% to 16.66% on C. At score ≥ .25 and
  mask IoU .50 it left 17 TP unchanged and removed 10 FP (44 → 34); at
  score ≥ .001, the net TP count fell from 58 to 56 after rematching. All
  34 residual high-score FP overlapped objects of a different annotated
  class; for 30 the correct class was emitted at the identical box but
  scored lower. Margins were informative but overlapped, so they did not
  establish a clean separation of TP and FP.
- **What limits the thesis claim.** The audit is a single-seed analysis of
  validation C, not held-out confirmation or a statement about all defect
  classes. The 38 visual detections are not 38 independent appearances:
  30 share three recurring crop families, including 16/17 TP in one family.
  Exact specimen identity and between-group leakage were not established.
  All 17 TP match supplied Multiple-hole annotations, but no reviewed
  photo confidently shows two separate holes. This does not invalidate the
  labels; it limits what can be verified visually. Do not claim that Haar
  learned to count holes, improved fine-grained hole-count discrimination,
  or that the diagnostic filter generalizes beyond C.

Suggested thesis wording:

> Pada validasi C dengan satu seed, Haar meningkatkan AP mask kelas Biji
> Berlubang Lebih dari Satu dari 11,68% (RGB) menjadi 15,03%. Audit
> mengaitkan kenaikan ini terutama dengan peringkat skor deteksi yang
> benar, tanpa bukti peningkatan diskriminasi antara satu dan beberapa
> lubang. Penyaringan Berkulit Tanduk mengurangi false positive pada split
> yang sama, tetapi merupakan analisis eksploratif, bukan hasil konfirmasi
> pada data uji. Pola objek yang berulang dan keterbatasan visibilitas
> lubang membatasi kesimpulan tentang mekanisme dan generalisasi.
