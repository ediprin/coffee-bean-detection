# Auliya B/C: native fracture patches versus same-bean confusers

Exploratory question: does the texture of a visible fracture differ from
an intact edge, natural crease or shadow **on the same bean and photo**?
This is not an AP run or a new scoring filter. It follows the negative
[predicted-mask contour transfer](AULIYA_BC_FRACTURE_MASK_TRANSFER_2026-12-15.md).

## Fixed comparison

- Use one native-resolution view from each of the 22 previously reviewed
  provisional families with a clearly marked fracture (13 B, 9 C).
  Deterministic hash order selects the view before any patch scoring.
  Only hash-verified B/C images and polygons from the existing inventory
  are used. Class, split, and other views are hidden during patch marking.
- Mark a fracture-face center; where identifiable, mark one intact edge,
  one natural crease, and one shadow **on the bean**. A 10×10 display grid
  records centers; each patch has the same native square size on the same
  bean (20% of the long crop side). No substitution of an unclear control.
  A pair is not eligible if its boxes overlap or either patch lacks enough
  pixels for a complete inside-polygon feature footprint (at least 32
  pixels and a quarter of the intended patch area). These are sampling
  controls, not detection cutoffs.
- Use the annotation mask only to keep the local feature footprint inside
  the bean. Original pixels are not passed through Haar-enhanced detector
  preprocessing or resized to the full-frame YOLO input. Use three fixed
  scores: 75th-percentile two-scale Haar luminance detail, Sobel gradient
  direction dispersion (larger means less one-directional), and Lab chroma
  spread (Euclidean length of the a/b interquartile ranges). For each cue,
  test the directional hypothesis that a fracture ranks higher than the
  control. No learned classifier, feature selection or tuning.
- Report signed wins/ties/losses by control type, and a pooled comparison
  of the median within-family control difference so no repeatedly marked
  family dominates. This is single-reviewer patch selection on previously
  reviewed positive families, not independent validation of the cue,
  specimen identity, or class labels. No training or group A access.

## Result

All 22 families contributed an intact-edge pair; eight also had a separately
marked seam and nine a shadow on the bean. All marked pairs passed the fixed
support and non-overlap checks. The following counts are comparisons where
the **known fracture patch** had the larger feature value. They are not
accuracy on unseen patches. No tie occurred.

| Control on same bean | Paired families | Larger Haar detail at fracture | Greater direction dispersion at fracture | Greater Lab chroma spread at fracture |
| --- | ---: | ---: | ---: | ---: |
| Intact edge | 22 | 17/22 | 15/22 | 17/22 |
| Natural seam | 8 | 4/8 | 7/8 | 6/8 |
| Shadow | 9 | 1/9 | 3/9 | 7/9 |
| Median among available controls, one contrast per family | 22 | 13/22 | 14/22 | 17/22 |

The family-weighted Lab contrast is positive in **9/13 B** and **8/9 C**;
the comparable Haar counts are 10/13 B and 3/9 C. Haar often responds more
strongly to shadow than to the actual fracture. Direction dispersion is
promising only versus the annotated seams; it does not hold versus shadow.
Here Lab chroma spread is variation in the a/b channels, not mean brightness
or a camera-calibrated material measurement.

The 22 selected photos contain 15 Biji Pecah and seven Biji Hitam Pecah
families (only one Biji Hitam Pecah family in C). They were selected because
a fracture was already visible; all controls are on those same beans. The
patch comparison neither identifies unseen fractures nor measures false
alarms across intact beans. Reviewer-chosen centers, unequal available
within-mask support, acquisition and lighting are relevant limitations.
For instance, median valid pixel fractions for fracture/control are
91%/78% in the intact-edge pairs and 98%/100% in the shadow pairs.

**Disposition:** local chroma variation is the strongest candidate here,
not stronger Haar or a contour change. It is worth checking whether a
label-blind scan can localize it and whether it also peaks on intact beans,
before proposing a classifier or combining cues. Manual patch comparisons
alone do not authorize a model change or demonstrate transfer. The marked
centers and family evidence are local in
`outputs/auliya-bc-fracture-independent-review-v1/native_patch_probe/` as
`blind_patch_marks.csv` and `native_patch_probe_result.json`. No training,
new detector threshold, group A access, or remote repo write.

## Follow-up: scan for the cue without using the marked location

Use the same 22 positive families and all 17 resolved families from the
earlier audit where no fracture was visible. Pick a single native view for
each negative family by the same fixed hash order; uncertain families are
not negatives. At every eligible 10×10 center, score the same equal-size
patch and the same fixed inside-polygon support. Compute the scan operator
without looking at the manual marks, then compare its maximum and the
original marked patch. Require exact replay of the previously marked
positive feature values. No proposal threshold or detector is involved.

Localization is fractional top-peak hits in the original marked square
(ties share credit), compared to uniform selection over eligible windows.
Also report the median rank percentile of the manually marked center.
Against intact-looking families, compare the blinded absolute maximum on
both, and the known positive patch versus the negative maximum. These
concordances give half credit for ties; they estimate neither false-positive
rate at an operating point nor independent classification accuracy. Lab
chroma spread is the primary cue; Haar and orientation dispersion use the
same search space as controls. No fitting, stage-C tuning, or access to A.

### Blind-scan result

The scan exactly reproduced all 22 previously marked fracture-patch feature
vectors. The comparison uses **39 families: 22 visible fracture and 17 not
visible**, one native view each. All uncertain families stay out. Median
eligible windows: 70.5 (visible) and 72 (not visible). Uniform peak-location
selection would hit the marked patch in 7.3% of positive families.

| Cue | Max inside marked patch (B / C) | Pooled hit | Higher full-image max for visible family (pooled) | Higher known fracture patch than not-visible max (pooled) |
| --- | ---: | ---: | ---: | ---: |
| Lab chroma spread | 2/13 / 3/9 | 5/22 (22.7%) | 78.6% | 39.0% |
| Haar detail | 3/13 / 0/9 | 3/22 (13.6%) | 80.5% | 21.7% |
| Direction dispersion | 1/13 / 1/9 | 2/22 (9.1%) | 58.8% | 8.0% |

Lab's marked center lies at the median 73rd percentile of within-bean
eligible scores. This is some enrichment, not sufficient specificity:
the blind Lab peak still lands outside the marked patch in 17/22 families.

**Post-hoc spatial exclusion check.** C full-image maxima order all 72
visible/not-visible pairs correctly for both Lab and Haar. This alone
would be misleading. After disallowing *every window on a positive bean
that overlaps its marked fracture patch*, against the same unchanged
negative maxima, C ordering remains **70/72 for Lab (97.2%)** and
**69/72 for Haar (95.8%)**; pooled ordering remains 73.0% and 75.9%.
No source pixels were modified. This shows that the high family ranking
does not require windows at the marked fracture itself; it does not prove
which color, texture, class or acquisition cue caused the remaining
separation, nor exclude other real fracture evidence outside the mark.
Class mix is a major limitation: eight of nine C positives are Biji Pecah,
whereas the C negatives are four Biji Hitam and four Biji Hitam Pecah.

**Disposition:** do not promote max-Lab or max-Haar as a fracture-localizing
module. The manually marked patch comparisons do not transfer into a
reliable location readout. If pursuing the local-cue question, require
same-class or similarly patterned hard controls plus explicit fracture
regions, so a classifier has to distinguish the defect, not just the
appearance of the entire specimen. No detector run, training, threshold
change, group A access or remote repo write. Full scan scores and windows
are local in `native_patch_probe/native_patch_scan_result.json` under the
same output root.
