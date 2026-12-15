# Auliya B/C: visible fracture versus similar-looking beans of the same class

Question: does the Lab or Haar peak still track a visible broken edge when
the comparison is no longer predominantly between Broken and Black beans?
This is a follow-up to the [native patch scan](AULIYA_BC_NATIVE_FRACTURE_PATCH_PROBE_2026-12-15.md),
not a fit, new score threshold, or detector evaluation.

## Fixed design

- Review eight previously unread families per group/class (32 total):
  Biji Pecah and Biji Hitam Pecah in B and C. The previous two-cue and
  re-read ratings did not yield a clear visible-fracture case among Biji
  Hitam, so do not use Biji Hitam as an easier cross-class negative. One
  native view per new family is selected by fixed hash order. The reviewer
  sees crop and coordinate grid but no class, group, or descriptor scores.
- Use the same rubric: visible interrupted contour or exposed fracture
  face is `yes`; a clearly observed contour without a fracture is `no`;
  don't treat `uncertain` as no. Mark a fracture patch center only for yes.
  Include resolved old families of the same two classes, with their
  existing ratings. Each family can enter one pair only.
- Before unblinding or comparing scores, visual similarity between some
  nominally new and old samples prompted a full same-class/group recurrence
  recheck on selected views. Use the same strict SIFT/geometry/texture link
  rule from the earlier family audit, now without its neighbor shortlist.
  Merge linked components; count one deterministic representative only
  when all ratings in a component agree and are resolved. This prevents a
  potentially repeated bean from serving twice or as both case and control.
- Match one visible with one not-visible family on **the same annotated
  class, group and acquisition variation**, maximizing pair count first and
  minimizing appearance distance second. Distance is RMS of six scaled
  differences: median interior L/a/b (scales 15/8/8), log aspect (.35),
  whole silhouette occupancy (.15), and log crop long side (.5). The
  predeclared distance cap is .75 in these units. This cap is for cohort
  matching, not a detector cutoff. It uses neither Haar detail nor local Lab
  spread. Do not relax it after seeing the results.
- On each matched family pair compare fixed native-pixel blind maxima for
  Lab chroma spread and Haar detail. Separately compare the visible marked
  patch versus the not-visible maximum, then exclude overlapping windows
  from the marked side to see whether a ranking depends on the marked
  region. Record missed pairs and ambiguous views. Report B and C
  separately. Small samples and one reviewer limit any inference.

No training, detector inference, pixel alteration, detection threshold
change, or group A access. Only pinned, allowlisted B/C native photographs.

## Result

The 32 nominally new views yielded 18 visible, six not visible and eight
uncertain ratings. Across 59 selected old/new family representatives of
the two classes, the stricter recurrence recheck merged two additional
same-state pairs. After excluding uncertain ratings, 49 distinct resolved
families remained (38 visible and 11 not visible). Only **five independent
appearance-matched pairs** were available under the frozen design.

| Stratum | Visible | Not visible | Matched pairs |
| --- | ---: | ---: | ---: |
| B, Biji Hitam Pecah, V3 | 1 | 0 | 0 |
| B, Biji Hitam Pecah, V4 | 10 | 0 | 0 |
| B, Biji Pecah, V4 | 12 | 1 | 1 |
| C, Biji Hitam Pecah, V5 | 3 | 9 | 3 |
| C, Biji Pecah, V5 | 12 | 1 | 1 |

Distances of the five pairs range 0.121–0.689 (cap 0.75). The comparison
counts pairs where the visible-fracture family's score exceeds that of
its matched not-visible family. There were no ties. One positive marked
patch had insufficient interior support; it stays in the blind-peak
comparison but not the marked/disjoint comparison.

| Score used on the visible bean (vs maximum on the matched not-visible bean) | Lab wins (B / C) | Haar wins (B / C) |
| --- | ---: | ---: |
| Maximum over the whole crop | **4/5** (1/1 / 3/4) | **5/5** (1/1 / 4/4) |
| Score at the marked fracture | **0/4** (0/1 / 0/3) | **1/4** (1/1 / 0/3) |
| Maximum after disallowing all windows overlapping the marked patch | **3/4** (1/1 / 2/3) | **4/4** (1/1 / 3/3) |

**Disposition:** maxima still tend to be higher on the visibly fractured
bean even after same-class appearance matching, particularly for Haar.
But the same ranking persists outside the marked fracture, and the
marked region itself seldom beats a similar-looking control's maximum.
The evidence therefore favors a whole-crop association, not a reliable
fracture-specific localizer. Excluding the mark does not exclude all
possible fracture-related pixels, and matching on coarse appearance does
not remove all view, lighting or shape differences. With one pair in B
and four in C, this neither establishes robust class discrimination nor
rules out all learned local cues. Do not advance Lab/Haar maxima as a
fracture module on this evidence. No class changes or group A access.

The local `same_class_probe/blind_visibility.csv` and
`same_class_probe/matched_native_cues.json` preserve the blinds, family
links, matching and feature contrasts. Source photographs are not
committed. No training, detector inference, or remote repo write.
