# Auliya B/C: do visible-fracture cues transfer to predicted masks?

This read-only replay follows the [fixed fracture-cue probe](AULIYA_BC_FRACTURE_EDGE_CUE_PROBE_2026-12-15.md).
It compares the same three operators on two mask supports for the same
objects: the whole-bean annotation and the mask produced by the frozen
seed-42 Haar checkpoint. It is not a new detector, filter, or training run.

## Fixed comparison

- Start from the already reviewed 39 resolved families (22 visible breaks,
  17 not visible). Exclude the previously uncertain families. The pinned
  pilot bundle and manifest allow only B/C paths; A is never staged. B is
  the checkpoint's training acquisition, not independent evaluation. C is
  validation and has already motivated the exploratory work.
- Preserve the native rectangular batches, pinned Ultralytics 8.4.96 and
  frozen checkpoint. On C, verify native ordered class IDs and scores
  against the historical cache. Match all objects to existing predictions
  at score ≥ .25 and box IoU ≥ .50, one-to-one, maximizing cardinality then
  box IoU, **without using predicted classes**. The threshold is unchanged;
  proposals are neither relabeled nor removed from detector output.
- Use the largest external contour of the predicted binary mask after
  nearest-neighbor projection to original coordinates. Record missing box
  matches, empty or unsupported masks, and paired-family coverage. A family
  enters the paired statistics only if all reviewed necessary views have
  both mask supports. This conditioning is not a recall metric.
- Score both boundaries inside the same union source-image canvas so a
  predicted edge is not artificially clipped by the annotation crop. Project
  both cue peaks back to the original blinded 3×3 rubric. A peak outside
  that grid gets no credit. Use the same fixed contour, Haar, and joint
  operators without fitting a new scale, weight or cutoff. The earlier
  full oracle experiment is a separate result, not the numerical comparator;
  here the matched oracle uses the same canvas and family subset as the
  predicted mask.

## Results

All selected C images reproduced their frozen native labels and scores.
Across both groups, 28/53 reviewed views had a matched prediction with a
usable mask; the other 25 had no one-to-one box match at the inherited
operating point. Only **19/39 resolved families** had complete pairs.

| Group | Eligible families: visible / not visible | Complete pairs: visible / not visible | Families missing at least one paired view |
| --- | ---: | ---: | ---: |
| B | 13 / 9 | 9 / 6 | 7 |
| C | 9 / 8 | 2 / 2 | 13 |
| Pooled | 22 / 17 | 11 / 8 | 20 |

On the **same 19 complete families**:

| Cue | Positive zone hit: annotation → prediction | Visible vs not-visible concordance: annotation → prediction |
| --- | ---: | ---: |
| Contour bend | 31.8% → 50.0% | 98.9% → 36.9% |
| Inside-edge Haar | 50.0% → 27.3% | 89.8% → 50.0% |
| Joint | 72.7% → 22.7% | 89.8% → 37.5% |

Zone hit only uses the 11 visible-fracture families; concordance uses all
paired visible/not-visible family comparisons and is not detection accuracy.
The contour sometimes still points to a sensible zone on a known positive,
but its absolute peak no longer indicates whether a fracture is visible.
In fact, the predicted peak is almost exactly 0.5 (a right-angle turn) in
6/17 positive views and 7/11 negative views, versus zero such peaks on the
same annotation contours. This is consistent with common right-angle
artifacts on rasterized boundaries, but this replay does not causally
separate rasterization artifacts from actual predicted shape errors.

**Disposition:** do not advance the fixed cues as a module on current Haar
masks. The original oracle result did not transfer, and the C support is
too small to claim any C-wide ranking behavior (only two positive and two
negative complete families). If investigating the cause, the isolated
comparison is to pass annotation contours through the same mask grid and
extraction path, without training, rather than tuning a new score cutoff.
No such additional comparison was run here. Per-object predictions, coverage
and paired evidence are in
`outputs/auliya-bc-fracture-independent-review-v1/fracture_mask_transfer_result.json`
(local output). No training, group A access, or remote repo write.

## Follow-up: an annotation on the native mask grid

Is the contour-ranking loss due to the mask grid, or to where the model
places its boundary? Reuse the previous 19 complete families only. Before
attributing differences, reproduce the exact original two-support report
rows on that cohort. Then compare three supports on the same union canvas:

1. Continuous annotated polygon (oracle reference).
2. Binary annotated object mask from the pinned segmentation validator's
   ground-truth grid (grid oracle). It must have the same shape as the
   corresponding predicted binary mask. Send it through the same inverse
   letterbox and largest external contour extraction as the prediction.
3. Frozen native binary predicted mask.

Keep the previously marked zones, 0.25 score and 0.50 box IoU association,
and the three fixed cue operators unchanged. Compare annotation-grid minus
continuous-oracle and predicted minus annotation-grid, separately for the
peak hit rate and absolute-score concordance. Count contour peaks within
1e-6 of a right angle on each support as a numerical signature, not an
operating threshold. The first contrast isolates rasterization plus contour
extraction for a known annotation. The second isolates the remaining
predicted-mask difference under the same grid/extraction, not the causal
effect of any single layer or training change. C support remains small.

### Grid-control result

The prior mask-transfer rows reproduced exactly for all **25 views from
19 complete families** (15 B, 4 C; 11 visible-break, 8 not-visible). The
annotation and predicted binary masks were both **168 × 128** on these
rectangular batches. All families had usable contours under all three mask
supports. Values below use the *same three-way union canvas*, not the prior
two-way canvas, which explains small differences from the preceding table.

| Cue | Peak hits the marked zone: polygon → grid → prediction | Visible vs not-visible concordance: polygon → grid → prediction |
| --- | ---: | ---: |
| Contour bend | 31.8% → 22.7% → 50.0% | **98.9% → 56.8% → 36.9%** |
| Inside-edge Haar | 45.5% → 27.3% → 50.0% | 89.8% → 46.6% → 50.0% |
| Joint | 72.7% → 27.3% → 31.8% | 89.8% → 29.5% → 35.2% |

For contour-score ranking, merely rasterizing the correct annotation and
extracting it through the binary mask path costs **42.0 pp**. Using the
predicted mask on the same grid costs another **19.9 pp**. These are paired
descriptive contrasts, not an estimate of model-layer causality. An exact
right-angle peak (within the fixed numeric tolerance) occurs on 0/25
continuous-polygon views, 2/25 gridded annotations (both positive), and
10/25 predicted-mask views (four positive, six not-visible). The grid can
introduce such corners; it does not explain all of the predicted-mask
behavior. The contour's 50.0% zone hit on predicted masks is conditioned
on the break being visible; it does not rescue the poor visible/not-visible
ranking. C has just two clear-positive and two not-visible families.

**Interpretation:** the binary-grid-to-contour path itself erases much of the
useful ranking signal, even with the correct shape as input. A better mask
predictor alone, evaluated on the same binary contour representation, would
not eliminate that demonstrated loss. Do not add this hard-contour peak as
a detector feature. A distinct next diagnostic would be to extract the
continuous zero-level contour from the *existing* mask logits, using the
unchanged mask cutoff rather than fitting a threshold. Compare it against
the native binary contour on the same objects and logit maps before
proposing retraining. That diagnostic was not run here.

Raw paired three-way results are local in
`outputs/auliya-bc-fracture-independent-review-v1/fracture_grid_control_result.json`.
No training, new thresholds, group A access, or remote repo write.

## Follow-up: continuous contours from the same mask logits

Use the same 25 views / 19 complete families, frozen Haar checkpoint,
matched boxes, known visible cues and pinned validator. Rebuild the native
mask from the prototype tensors and per-detection coefficients; `(logit > 0)`
inside the unchanged decoded-box support must reproduce the native binary
mask exactly. On C, also require the full selected per-image score and class
streams to match the prior cache. Compare, on a common native crop canvas:

1. **Native binary:** nearest projection of the native binary grid and its
   external contour, as in the transfer replay.
2. **Binary midpoint control:** marching squares over signed ±1 values for
   the same foreground; zero crosses halfway between adjacent samples. This
   isolates the effect of replacing the staircase extractor, with no logit
   confidence information.
3. **True-logit contour:** marching squares over the actual logit amplitudes
   at zero, so an interior crossing can move within a cell. Both continuous
   arms use the same largest connected grid component and half-cell closure
   at the fixed box crop, with no threshold fit or contour smoothing.

Report the continuous-minus-native and true-logit-minus-midpoint contrasts
for zone hit and peak concordance, plus the right-angle signature. A gain
over the hard contour is not evidence for the logits specifically unless it
also improves over the midpoint control. A gain on these selected matched
families would still not demonstrate improvement in detector AP or missing
proposal coverage. No training, new mask cutoff, or group A access.

### Subpixel result

The reconstructed logits reproduced the native predicted binary support at
zero exactly, and the previous prediction-audit rows reproduced exactly.
All **25 views / 19 families** were usable for the three-way contour test
(11 visible, 8 not-visible; 15 B, 4 C). Native and prototype-grid component
counts agreed on all 25 views. The interpolation used scikit-image 0.26.0.

| Boundary | Contour zone hit | Contour peak concordance | Inside-edge Haar zone hit | Haar peak concordance |
| --- | ---: | ---: | ---: | ---: |
| Native binary | 50.0% | 36.9% | 40.9% | 50.0% |
| Binary midpoint | 36.4% | **70.5%** | 40.9% | **77.3%** |
| True-logit zero level | 40.9% | 35.2% | 40.9% | 72.7% |

These are family-weighted hit and pairwise ranking scores, not AP. The three
support types share a union canvas in this comparison; the native row is
not intended to reproduce the preceding grid-control canvas numerically.
Both continuous readings remove the exact right-angle peak signature
(10/25 native views → 0/25 each). Only the midpoint arm improves contour
ranking; true logit amplitudes reverse the improvement (−35.2 pp versus
midpoint). The midpoint contour also gives up 13.6 pp of marked-zone hit
relative to the native contour. Local Haar ranking improves in both
continuous arms but no Haar zone-hit gain is observed, and the logit contour
does not outperform midpoint. The joint zone-hit/ranking results are
27.3%/35.2% native, 36.4%/47.7% midpoint, and 18.2%/37.5% true logit.

**Disposition:** keep midpoint extraction as a representation diagnostic
only. It shows that removing stair-step edges can help an absolute contour
score without improving localization. Do not promote the true-logit
contour or the joint score as a fracture module on these results. The
small C subset and missing families from the earlier matching audit remain
limitations; no detector change, training, threshold selection or group A
access. Raw evidence is local in
`outputs/auliya-bc-fracture-independent-review-v1/fracture_subpixel_result.json`.
