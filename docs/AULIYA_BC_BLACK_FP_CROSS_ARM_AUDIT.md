# Auliya B→C: what replaces the 26 RGB Biji Hitam false positives?

Freeze the exact 26 RGB false-positive detections associated with
Biji Hitam Pecah in the preceding audit. These represent 13 group-C
photos and 18 photo annotations, not 26 independent beans. Reproduce
the original RGB FP row and scores, and replay AF2 and Haar only on
the corresponding rectangular batches. Check native classes, scores,
and mask TP flags against the archived C outputs.

Compare two class-blind correspondence rules: (1) the identical
feature-grid anchor index and (2) the decoded box with highest IoU
to the original fixed RGB FP box, regardless of class or score.
Break equal-IoU ties in favor of the same anchor when possible.
Do not conflate the same anchor with identical decoded coordinates.
Report IoU and summarize best-box results above the pre-existing
geometric IoU .90 diagnostic separately. Neither match changes any
detector output or threshold. If the same-anchor result differs from
the geometry match, report both, not the more favorable one alone.

Compare original Biji Hitam and Biji Hitam Pecah scores, the winner
among all 21 classes, and native emitted labels at the aligned
anchor. Count retained Biji Hitam winners with lower Biji Hitam scores
separately from new Biji Hitam Pecah winners and other winners.
Separate the 25 originally top-ranked Biji Hitam anchors from the one
original exception. At the existing score .25 diagnostic, also
report whether a Biji Hitam detection remains at the aligned anchor.
Use native one-to-one mask IoU .50 matches to distinguish an emitted
rival from a credited TP for the same annotation.

No fitting, training, recalibration, threshold change, labels altered,
or access to group A. This selected cohort is a mechanism check, not
an independent model comparison or AP estimate.

## Result

All 26 native RGB FP rows and their anchor scores reproduced exactly.
The original raw winner was Biji Hitam at 25 anchors. The other one
already preferred Biji Hitam Pecah and is excluded from the switch
denominator. For these 25 originally Biji Hitam anchors:

| Same-grid anchor outcome | AF2 | Haar |
| --- | ---: | ---: |
| Changes to Biji Hitam Pecah, and is emitted and credited as the same annotation's mask TP | **7** | **1** |
| Still Biji Hitam, but its score falls | **17** | **12** |
| Still Biji Hitam, and its score does not fall | 1 | 12 |
| Changes to another class | 0 | 0 |

Across all 26 original rows, the median Biji Hitam score at the same
grid anchor was .34843 (RGB), .08520 (AF2), .37111 (Haar).
The corresponding median Biji Hitam Pecah score was .00079, .00308,
and .00301. Native Biji Hitam emission at score ≥ .25 on these
anchors fell from 26 (RGB) to **1** (AF2) or **19** (Haar).
These are counts at the aligned anchors, not the number of all
remaining false positives in C.

Every same-anchor box overlapped its original RGB box by IoU ≥ .90
(medians .955 for AF2 and .959 for Haar). Matching by closest decoded
box independently gave IoU ≥ .945 for all 26 cases in both arms.
For the 25 originally Biji Hitam rows, the closest AF2 anchor was
raw top-1 Biji Hitam Pecah in 11 (10 emitted, 4 credited there),
another class in 12, and still Biji Hitam in 2 with lower scores.
For Haar those counts were 5 (4 emitted, 2 credited there), 7,
and 13 (10 with lower scores). The exact spatial correspondence
therefore changes the apparent switch count; the same-grid
alignment keeps the original anchor identity fixed.

**Interpretation:** AF2 does both, but primarily lowers the false
Biji Hitam score on these original anchors. A smaller subset
actually switches to the target class with TP credit. Haar rarely
switches the original wrong anchor and does not lower the median
Biji Hitam score there. All 18 associated C annotations already
receive a native mask TP in **each** arm, so the seven AF2 switches
are not seven newly recovered beans. This is complementary to the
[full-C score attribution](AULIYA_BC_BLACK_PAIR_AF2_ATTRIBUTION.md),
not an estimate of its AP gain or a test of a new postprocessing rule.

Local result: `outputs/auliya-bc-local-lab-haar-v1/black_fp_cross_arm_C.json`,
SHA-256 `f03f1c789e72ae1cd935dacb19f5e4739da5cf95d6d83f31c8f5e633cfa22894`.
