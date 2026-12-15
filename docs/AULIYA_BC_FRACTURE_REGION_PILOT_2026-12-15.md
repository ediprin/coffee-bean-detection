# Auliya B/C: pilot annotations of visible fracture regions

Use only the exact ten native photos in the previously matched five
same-class B/C pairs. Hide class, group, old rating and scores in the
coordinate panels. A single reviewer outlines a visible fracture surface
when discernible (`exposed_face`), marks a clearly visible edge as a
polyline if the face is not delineable (`edge_only`), and records
`not_visible` or `uncertain` otherwise. Do not draw the full bean, infer
occluded geometry, or mark the dark groove by default. Coordinates are
normalized against the verified source crop. These are pilot reviewer
marks, not SNI grading, independent expert truth, or training labels.

After the marks are frozen, check the existing blind Lab and Haar peaks
against annotated *faces only*: is the selected window center in the
polygon, and what fraction of the face does the window cover? Ties share
credit. Use the same patch and native-pixel feature implementation, with
no changes to region selection, model scores or thresholds. A case with
only an edge annotation is not a failed face-localization case. Report
coverage by rating and do not interpret absence in one view as absence
on the bean. No detector inference, training, or group A access.

## Result

For the five previously visible cases, the blind re-review produced **two
exposed-face polygons** and **three edge-only traces**. All five reference
negatives still have no resolved visible break in these views. The two
face polygons are wholly inside the verified whole-bean masks and occupy
13.1% and 8.6% of their respective visible bean areas. Both cases are in C:
T03 (F050, Biji Pecah) and T06 (F216, Biji Hitam Pecah).

| Cue | Maximum patch center in marked face | Mean fraction of marked face covered by that window |
| --- | ---: | ---: |
| Lab chroma spread | 2/2 | 34.7% |
| Haar detail | 0/2 | 2.4% |

This is a concrete illustration that Lab can land on a *delineable local
face* when it is plainly visible. It does not overturn the poor blind-scan
result on the broader positive group: only two, easier-to-delineate cases
enter this face metric, and one reviewer made the labels. Do not use the
whole bean class or the remainder of the crop as dense evidence labels
(unmarked surfaces are unknown). No joint head, training, or threshold
change is supported yet. A larger annotation study would keep polygons,
edge traces and unresolvable cases distinct and count one observation per
family. No group A access or remote repository write.

Local `region_label_pilot/` contains `blind_region_marks.json`, the
annotation key, the photo-only panels, and `fracture_region_result.json`
under `outputs/auliya-bc-fracture-independent-review-v1/`.

## Extension to the reviewed visible-fracture cohort

Start with the 22 positive families from the native patch probe. Do not
recount families represented in the five-pair pilot, including aliases
linked in the stricter registration audit. That leaves 19 families and
one archived native view per family. Show anonymous crops without labels,
old coordinates or feature scores. Apply the same four annotation states
and fixed Lab/Haar scan on the same pixels. Report feasibility (face, line
only, not-visible, uncertain) separately from window-center/coverage stats
on the face subset. This is still a single-reviewer study, selected for
previous fracture visibility, not new independent validation or a new
class training target. No inference, training, tuning, or group A data.

### Extension result

The stricter review of 19 additional families produced **4 exposed faces,
11 edge-only traces, and 4 unresolved views**. Group B contributed 1 face,
8 edges and 3 unresolved views; group C contributed 3 faces, 3 edges and
1 unresolved view. All four delineable faces were from **Biji Pecah**.

| Fixed cue | Maximum-window center in marked face | Mean fraction of marked face covered |
| --- | ---: | ---: |
| Lab chroma spread | 3/4 | 25.9% |
| Haar detail | 0/4 | 0.4% |

Lab hit all three marked faces in C and missed the one in B. There are
too few faces to compare groups. The extension agrees with the pilot
on the direction of the **exposed-face** result, but also shows that
only 4 of 19 preselected views offer such a face. Do not count the
edge-only or uncertain views as face misses. This check does not measure
edge detection, distinguish Biji Pecah from Biji Hitam Pecah, or show
better detector AP. In particular, a Haar miss on a face polygon is not
evidence against Haar as a cue for a separately annotated edge. Lab is
worth retaining as an exploratory *local face cue*, not a whole-crop
fracture detector or a proposed model change on this evidence alone.

The extended photo panels, frozen `blind_region_marks.json` and
`fracture_region_result.json` are in
`outputs/auliya-bc-fracture-independent-review-v1/region_label_extension/`.
Frozen review marks SHA-256:
`b9e09ce25169eaaa50aef009daf9f183809712a4aef6d2f5ad9d9895bf1be511`.
