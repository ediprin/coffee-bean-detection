# Auliya B/C: transfer to new families without fracture marks at inference

Question: does an existing fixed contour/Haar readout, given the archived
whole-bean polygon and native photo but no fracture mark, point to a real
break on other B/C crop families?

- Draw four provisional families per group and class (B/C crossed with
  Biji Pecah/Biji Hitam Pecah), one native crop per family, in fixed hash
  order. Exclude all families in the prior contour, same-class, and two
  regional annotation reviews. Use the existing strict registration rule
  on selected candidates versus previously reviewed views and each other
  within class/group. Reject exact repeats even across strata; replace
  registered repeats with the next hash-ordered candidate. Image linkage
  is a proxy, not documented physical identity.
- Show anonymous clean crops and coordinate grids. Before exposing any
  scores, assign visible break, no visible break, or uncertain. Mark one
  center on the dominant visible fracture lip only. Do not treat ambiguity
  as a negative. This is a single-reviewer visibility check, not physical
  SNI verification.
- Then replay the **unchanged** 256-point whole-contour operators (contour
  turn, nearby inside-bean Haar, and the earlier geometric-mean joint
  comparator). The sole inputs to the operator are the photo and original
  polygon. A selected peak hits when it falls within 10% of the native
  crop long side of the manual point; give equal credit to tied maxima.
  Keep positives without an eligible point near the target in the
  denominator. Report uniform eligible-point hit rate and target
  reachability separately, plus a same-group/class/acquisition-variation
  peak-ranking comparison of visible versus not-visible crops when
  available. No score cutoff is introduced, so ranking is not a false
  positive rate or evidence of automatic abstention.

Do not retune features, windows, sample size, or hit radius from outcomes.
No detector inference, learned model, training, or access to group A.

## Result and decision

Sixteen provisional families were newly reviewed (eight B, eight C),
with 103 previously reviewed views used as the exclusion reference.
No replacement was needed under the frozen image-linkage rule. Two
visually similar views, E01 and E13, were both labeled uncertain before
scoring; they did not contribute to localization or ranking. The review
returned **5 visible breaks, 6 not visible, and 5 uncertain**. Four of
the five marked breaks had an eligible contour point inside the fixed
radius. The unreachable case (E09) remains a miss.

| Annotation-free peak selection | Hit B | Hit C | Hit overall | Peak ordering within stratum |
| --- | ---: | ---: | ---: | ---: |
| Contour turn | 0/4 | 1/1 | 1/5 | 4/5 |
| Inside-edge Haar | 1/4 | 0/1 | 1/5 | 5/5 |
| Contour × Haar (geometric mean) | 2/4 | 0/1 | 2/5 | 3/5 |

Uniform selection among the eligible points would hit the marked
neighborhood **5.6%** on average. It is a coverage reference only, not
a significance test. The five same-stratum comparisons reuse some of
the same four positive and four negative families, so 5/5 is not five
independent trials and does not give a false-positive rate. The contours
are from annotated masks, not YOLO-predicted masks.

**Do not promote the fixed peak rule into a detector module.** Haar
peak strength ranks the visible family ahead of the available
not-visible controls in this small set, but the location is wrong for
four of the five visible fractures. The joint rule finds one
additional B case, still misses three of five overall, and has only one
C positive. The prior marked-patch finding remains usable as local cue
evidence, not a reliable automatic fracture localizer or a gain in
SNI class discrimination. Do not tune the rule on these 16 photos or
run further marked-window checks to claim improvement.

Local frozen review and per-crop report:
`outputs/auliya-bc-fracture-independent-review-v1/unmarked_transfer/`
(`blind_visibility.json`, `fracture_unmarked_transfer_result.json`).
Frozen review SHA-256:
`5baf71161f75af25baae5afb54a88154654ea88cb89bf2b65b9b86c17247710b`.
