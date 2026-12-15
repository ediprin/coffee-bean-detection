# Auliya B→C: do the emitted alternatives receive TP credit?

Use the frozen 113 C cases and their cached native RGB predictions,
without another detector pass. Recover each target index by the
assigned box's exact cached IoU and class, and fail if ambiguous.
Keep every native proposal and every annotation in each selected image,
not just the target case. This allows other objects of the same class
to compete for a candidate just as they do in validation.

Reconstruct the Ultralytics 8.4.96 class-aware IoU matcher, preserving
its prediction-then-GT uniqueness and tie behavior. Verify the credited
prediction mask exactly against the installed validator at all ten IoU
thresholds. Report GT-level box and mask TP credit independently at .50
and .75. At confidence .05 and .25, count already-credited native TPs
whose score reaches the diagnostic cutoff; do **not** prune and rematch.

For mask IoU .50 distinguish (a) no eligible correct-class mask,
(b) eligible correct-class mask but no native assignment, and
(c) credited but low-confidence or scored at/above the diagnostics.
Compare with per-object availability jointly meeting box and mask IoU
.50. These counts are not AP, do not assume physical independence of
crop families, and do not test competing classifiers. Wrong-class
detections cannot claim a true-class TP in this class-aware matcher.
No training, inference, policy changes, thresholds changed, or group A.

## Result — 2026-12-16

Native per-prediction TP credit matched Ultralytics exactly at every
audited IoU threshold on all 81 scenes (113 cases, 46 provisional crop
families). The **same 104 detections** received one-to-one TP credit for
both box and mask at both IoU .50 and .75.

| True class | Cases | Credited mask TPs at IoU .50 | Credited score ≥ .05 | Credited score ≥ .25 |
| --- | ---: | ---: | ---: | ---: |
| Biji Hitam | 31 | 29 | 4 | 0 |
| Biji Hitam Pecah | 27 | 24 | 7 | 2 |
| Biji Pecah | 55 | 51 | 28 | 6 |
| **Total** | **113** | **104** | **39** | **8** |

No case with an eligible correct-class mask lost its TP due to
one-to-one competition. The other nine had no eligible correct-class
mask. Of the 104 credited matches, 65 score below .05, 31 between .05
and .25 (excluding .25), and eight at or above .25. The median credited
score is .01526 overall and .00614 for Biji Hitam.

Together with the linked [pre-top-k audit](AULIYA_BC_LOCAL_FUSION_PRETOPK_AUDIT.md),
this rules out top-k filtering and one-to-one matching contention as the
observed causes on these cases. The correct class usually already has a
well-localized detection, but its score is low. The original 113
geometry-first, wrong-class matches are **not 113 recall failures**.
This supports auditing the classwise TP/FP score overlap on the full C
split, not raising top-k, changing matching, or globally lowering the
confidence threshold. The current selected cohort cannot support a new
operating point or AP claim.

Local evidence:
`outputs/auliya-bc-local-lab-haar-v1/one_to_one_113_result.json`
(SHA-256 `441be1952ac7899b7852d8d8ed7b92a8bdb347e177c86306651f04fc0cdeed88`).
