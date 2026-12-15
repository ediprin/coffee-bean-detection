# Auliya B/C: can dark tissue and broken contours be marked from native photos?

Question: can a reviewer point to visible local evidence for **Biji Hitam**,
**Biji Pecah**, and **Biji Hitam Pecah**, independently of the class label?
This is an annotation-feasibility audit, not a new definition of the SNI
classes, not a classifier experiment, and not a claim of specimen identity.

## Scope and review rubric

`tools/auliya_bc_defect_visibility.py` verifies the Zenodo metadata and
pilot bundle hashes and reads only the authorized B (V3/V4, 375 frames)
and C (V5, 420 frames) development archive paths. The 355 target annotations
are extracted from their native photographs using the supplied whole-bean
polygons. Inside-bean texture proposes neighboring crops across both groups
and all three classes. Mutual SIFT matches, a similarity registration and
registered interior texture are then checked against fixed crop-matching
criteria (not detector thresholds). An exact native pixel match or a verified
registration links two crops; connected neighbors form a *provisional* family.
Approximate retrieval can miss recurrent crops; a linked family is evidence
of recurring appearance, not an individual bean ID or proof of leakage.

An anonymized panel shows the native crop with no annotation class, split, or
family ID. Review up to five families per class/group: up to three repeated
families and two singleton families first, then fill from the remainder in
stable ID order. Review a second frame where one is available in the chosen
family. Both frames count as **one** family for conclusions. A mixed or
ambiguous family does not qualify as positive evidence. Coarse 3×3 locations
on the boxed crop are recorded for positive cues; they are not contours or
pixelwise expert labels.

- **Broken edge:** `yes` only for a discernible interrupted outline or
  exposed fracture face. A natural notch, central cleft, or occlusion alone
  is not a confirmed fracture.
- **Dark area:** `yes` when a coherent dark body region can be pointed to,
  including a broadly dark bean; `no` for a shaded cleft or cast shadow alone.
  Use `uncertain` when color, shading, or boundaries cannot be distinguished.
- Check cue agreement across views and whether two positive views share marked
  zones. This is single-reviewer, image-based repeatability at a coarse scale,
  not inter-rater agreement or biological verification. No fitting, training,
  inference, threshold change, or group A data access.

## Family-weighted observations

The retrieval proposed 4,490 crop pairs. There were 629 geometric/texture
links and no exact native pixel links. The resulting 219 provisional families
were single-class and single-group; **not finding a cross-group link does
not establish specimen disjointness**. Counts before the review sample:

| Group | Class | Annotated crops | Provisional families | Repeated families | Largest family |
| --- | --- | ---: | ---: | ---: | ---: |
| B | Biji Hitam | 58 | 50 | 8 | 2 |
| B | Biji Hitam Pecah | 60 | 48 | 9 | 3 |
| B | Biji Pecah | 57 | 52 | 4 | 3 |
| C | Biji Hitam | 60 | 24 | 3 | 20 |
| C | Biji Hitam Pecah | 60 | 22 | 2 | 20 |
| C | Biji Pecah | 60 | 23 | 3 | 20 |

The [blinded review](AULIYA_BC_DARK_BROKEN_CUE_RATINGS_2026-12-15.csv)
covered **47 native views from 30 families**, five families per class/group.
The two cues were judged independently. Counts below are **families**, not
photos. For each cue: yes / no / uncertain. The final column requires both
expected cues to agree with the simple descriptive pattern (Hitam: dark
without a visible break; Pecah: break without a dark region; Hitam Pecah:
both visible), across all reviewed views. It is not a check of the formal
SNI grading rule or the correctness of every supplied class annotation.

| Group | Class | Broken edge (Y / N / ?) | Dark area (Y / N / ?) | Both expected cues supported |
| --- | --- | ---: | ---: | ---: |
| B | Biji Hitam | 0 / 4 / 1 | 0 / 1 / 4 | 0 / 5 |
| B | Biji Hitam Pecah | 4 / 0 / 1 | 2 / 1 / 2 | 2 / 5 |
| B | Biji Pecah | 5 / 0 / 0 | 0 / 5 / 0 | 5 / 5 |
| C | Biji Hitam | 0 / 1 / 4 | 1 / 0 / 4 | 0 / 5 |
| C | Biji Hitam Pecah | 1 / 4 / 0 | 4 / 0 / 1 | 1 / 5 |
| C | Biji Pecah | 4 / 0 / 1 | 0 / 4 / 1 | 4 / 5 |

In the 17 families with two distinct reviewed frames, the reviewer gave the
same cue state in both views for both cues, **including repeated no/uncertain**.
When both views had a visible fracture (9 families) or a visible dark area
(3 families), the marked coarse zones overlapped in all such families. This
shows stability for a few closely recurring appearances, not independent
repeatability across specimens, angles, or raters. The purposefully balanced
sample of recurring families and singletons does not estimate population
prevalence or classifier accuracy.

Two recurring C **Biji Hitam Pecah** families (F027: D10/D16; F028: D09/D11)
contain 20 annotated instances each, **40/60 raw instances combined**. In the
two inspected frames per family, both show broadly dark tissue but neither
has a clear exposed fracture edge. They contribute two family observations,
not 40. Conversely, the exposed edge of C **Biji Pecah** is clear in F036
(D01/D07) and F037 (D06/D08), without counting crease shadows as dark tissue.
For B **Biji Hitam**, five families provide no affirmative dark-region
rating; four remain uncertain due to brown texture, shading, or creases.
Uncertain/absent visible evidence is not proof of a wrong source label: the
appearance could depend on view, specimen, lighting, or grading information
outside the available image.

## Disposition

**Do not train a joint dark-region/broken-edge head from these class labels.**
Broken-edge marking is promising for Biji Pecah (9/10 families), but the
dual-cue pattern is only confirmed in 3/10 reviewed Biji Hitam Pecah families,
and the dark cue is not consistently markable as positive for Biji Hitam.
The class labels alone would force the head to learn a visible target even
where none can be identified. A narrow broken-edge annotation study remains
reasonable if an independent reviewer can mark actual exposed fractures on
different specimens/views, record unknowns explicitly, and verify that the
comparison class shows or lacks the cue. No new detector or filter run is
authorized by this record. Group A remained closed.

The [ratings](AULIYA_BC_DARK_BROKEN_CUE_RATINGS_2026-12-15.csv) were written
before joining the class and family key. The key, panels and full review
summary are in `outputs/auliya-bc-defect-visibility-v1/` (local; no images
committed).
