# Auliya B/C: local fracture-cue feasibility probe

Exploratory question: can a local contour bend and nearby *inside-bean*
Haar detail point to a visibly broken edge better than either cue alone?
This is a fixed image-operator comparison, not a postprocessing rule for
YOLO or a claim that class labels encode visible fractures.

## Fixed comparison

- Use only native B/C crops with previously recorded blind fracture ratings.
  Pool the first review with the 24 new families in the same-reviewer re-read.
  The eight shared families and hidden repeat views are not added again. Use
  one family weight; average views within a family. Exclude uncertain or
  conflicting families rather than treating them as intact.
- Recover each crop from the verified archive, polygon and pixel digest.
  Normalize its long side to 192 only for the diagnostic. Sample 256 points
  uniformly along the annotated outline. The whole-bean polygon is oracle
  geometry: it neither labels the break nor represents a predicted mask.
- **Contour:** average the angle of turn over arc offsets 8 and 16 samples.
  **Haar:** average two fixed horizontal/vertical luminance-detail scales
  (2 and 4 pixels). Read the highest supported detail at fixed small inward
  depths from the corresponding edge point, with the complete filter
  footprint inside the bean. **Joint:** geometric mean of the two scores,
  fixed in advance. Use the same eligible edge points for all three.
- **Localization:** on clear positive families, report whether the maximum
  points to any previously marked 3×3 zone (split credit across tied maxima).
  Compare against the edge-zone coverage under uniform eligible-point
  selection. A zone is not a fracture contour or precise localization label.
- **Separability:** compare per-family absolute maximum response on visible
  versus not-visible families. Report pairwise concordance, split by B/C
  and pooled, without fitting a decision threshold. The negative rating is
  no visible fracture in these photographs, not proof of physical integrity.

There is no learned component and no rescue, suppression, or change to
detection scores. No sample labels or report from group A are opened.

## Result and disposition

The probe reproduced the original crop pixel digests for 71 reviewed views
from 54 provisional families. There were **22 visibly broken** and **17
not visibly broken** families; 15 uncertain families were not counted as
negatives. All 22 positive families had an eligible edge point in the marked
zone. A uniformly sampled eligible point hit the marked zone 27.3% of the
time (family weighted).

| Cue | Peak in marked zone, B (13 families) | Peak in marked zone, C (9 families) | Pooled zone hit | Pooled visible vs not-visible concordance |
| --- | ---: | ---: | ---: | ---: |
| Contour bend | 34.6% | 55.6% | 43.2% | 94.4% |
| Inside-edge Haar | 46.2% | 66.7% | 54.5% | 86.6% |
| Joint score | 57.7% | 44.4% | 52.3% | 86.6% |

Zone hit is a mean of family-level view hits, not a count or a pixel IoU.
Concordance is the fraction of visible/not-visible family pairs where the
visible crop has the higher absolute peak (half credit for ties). The joint
score moved the peak into the marked zone for three families relative to
Haar, tied in 15, and moved it out for four. In C specifically, it improved
none and worsened two relative to Haar. The apparent gain in B therefore
does not carry to C in this sample.

**Decision:** do not advance the fixed contour–Haar fusion as a module. The
two cues answer different questions here: contour bend is more informative
for *whether* a fracture is visible; Haar detail is more informative for
*where* its annotated coarse zone lies. The pooled contour concordance is
not a classification result and may partly reflect class mix (15 of the 22
positives were Biji Pecah; 12 of 17 negatives were Biji Hitam). Within Biji
Hitam Pecah, post-hoc comparison is based on only seven positive and four
negative families, and C contributes just one positive. Neither the oracle
contour nor this sample justifies a detector claim or a new score cutoff.
If this direction remains of interest, keep **contour for detection of a
visible break** and **Haar for localization** as separate hypotheses rather
than tuning their mixture on the same photographs.

Per-view and per-family evidence:
`outputs/auliya-bc-fracture-independent-review-v1/fracture_edge_probe_result.json`
(local output). No training, detector inference, Git publication, or group A
access was performed as part of this probe.
