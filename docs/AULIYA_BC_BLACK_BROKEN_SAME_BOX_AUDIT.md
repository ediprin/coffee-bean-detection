# Auliya B→C: Biji Hitam versus Biji Hitam Pecah at the same anchor

Use exactly the 26 native Biji Hitam false positives at score ≥ .25
that overlapped an annotation of Biji Hitam Pecah in the frozen full-C
score audit. Verify the cache, checkpoint and cohort hashes and replay
only C rectangular batches needed for these cases. Keep native top-k
and thresholds unchanged.

For each original false-positive row, map the native row back to its
exact dense one-to-one anchor. Read the two original sigmoid scores
and their signed margin (Hitam Pecah minus Hitam); use no new margin
cutoff. Count which class leads and whether Biji Hitam is the top
scoring of all 21 classes at that anchor. Separately count a Biji
Hitam Pecah row already emitted at the same anchor or another anchor
with identical decoded box coordinates. The primary comparison is
always the original anchor, not the best nearby rival. Also record
whether the same-anchor Hitam Pecah row already received native
one-to-one mask TP credit for the associated marked object.

This is targeted validation evidence and does not estimate the risk
of a suppression rule to true Biji Hitam detections. Do not relabel,
suppress, train, change any threshold, or open group A.

## Result

All 26 FP detections reproduced on the native RGB checkpoint, across
13 group-C photos and 18 distinct photo annotations (not verified
physical bean identities). The class comparison at the exact FP
anchor was:

| Quantity | Median | Interquartile range |
| --- | ---: | ---: |
| Biji Hitam score | .34843 | .30370–.43990 |
| Biji Hitam Pecah score | .00079 | .00009–.00575 |
| Biji Hitam Pecah minus Biji Hitam | −.32632 | −.43989 to −.30060 |

Biji Hitam ranked first among all classes on **25/26** FP anchors.
Even the closest of those losses for Biji Hitam Pecah was **.146 vs
.306** (−.160). In the one exception, Biji Hitam Pecah led **.488 vs
.303**, was emitted on the same anchor and received native mask TP
credit. There were no ties.

Biji Hitam Pecah was emitted at the exact FP box for **11/26**
detections, all from the same anchor, and received native one-to-one
mask TP credit there in **9/26**. Across the entire native output every
associated annotation (18/18) already received a Biji Hitam Pecah mask
TP at IoU .50, whether at that anchor or elsewhere. So the image-level
problem is an additional wrong-class detection, while on most original
FP anchors the rival genuinely scores much lower, not merely a little
lower. A same-anchor rule requiring Biji Hitam Pecah to outrank Biji
Hitam would only flag **1/26** of these FPs; it was not applied, and
the effect on true Biji Hitam detections or AP has not been evaluated.

Raw local report:
`outputs/auliya-bc-local-lab-haar-v1/black_broken_same_box_26.json`
(SHA-256 `76d1840dc8b535f6e5d335ab635f4c251de1e8415f5ba8531dbcbbe5201b3789`).
No threshold or score changes, training, or group A access.
