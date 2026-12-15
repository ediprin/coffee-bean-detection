# Auliya B→C: where did the correct class go before top-k?

Freeze the cohort to the 113 geometry-matched C targets from the local
Lab–Haar screen whose native primary prediction was outside Biji Hitam,
Biji Hitam Pecah and Biji Pecah. Pin that screen, its exact C cache, the
original RGB checkpoint, the metadata and development bundle.

Replay only full native rectangular batches containing those targets,
using Ultralytics 8.4.96. Extract only C. Verify that the checkpoint's
dense one-to-one head reproduces the native top-k output exactly and
that emitted class IDs, confidence and target-to-box IoU matrices
reproduce the frozen per-image cache. No training or score changes.

For each target, inspect the true-class sigmoid score and class rank on
its original matched anchor. Separately inspect the strongest true-class
score on **any** dense anchor with box IoU ≥ 0.50, and repeat at IoU ≥
0.75 for spatial sensitivity. Recover the first top-k stage (best score
per anchor), the second stage (anchor–class pairs), and the native
confidence floor. Assign mutually exclusive outcomes in this order:

1. True class already emitted at the same decoded box.
2. True class already emitted on another overlapping box.
3. Not emitted; no spatially eligible raw true-class score above 0.001.
4. A true-class score above 0.001 existed but all those anchors failed
   the first top-k stage.
5. A true-class score above 0.001 survived anchor selection but no
   corresponding true-class pair survived the second top-k stage.

Report raw versus emitted availability above the existing 0.001 floor
and at the already used diagnostic scores 0.05 and 0.25. These points
describe the scores; they are not deployment thresholds. A box-based
candidate is not a mask TP, and multiple targets can share proposals
or crop families. Report native-mask IoU for emitted alternatives as a
separate diagnostic, without claiming AP or a top-k intervention.

## Result — 2026-12-16

The frozen 113 cases span 81 C photos and 46 provisional crop families.
The dense head, both native top-k stages (300 anchors and 300 class
pairs), surviving IDs/confidences, and cached per-target box IoUs all
replayed exactly. At box IoU ≥ 0.50:

| True class | Wrong matched cases | Correct class emitted at same box | Correct class emitted only at another overlapping box | No above-floor raw correct score |
| --- | ---: | ---: | ---: | ---: |
| Biji Hitam | 31 | 3 | 26 | 2 |
| Biji Hitam Pecah | 27 | 6 | 18 | 3 |
| Biji Pecah | 55 | 26 | 25 | 4 |
| **Total** | **113** | **35** | **69** | **9** |

All 35 same-box alternatives came from the same native anchor. Zero
cases lost their only above-floor correct alternative at either top-k
stage. For all 104 cases with an emitted correct alternative, at least
one such candidate had both box IoU and mask IoU ≥ 0.50. This is
per-object availability, not one-to-one TP credit.

| True-class confidence | Before top-k | After anchor top-k | Native emitted |
| --- | ---: | ---: | ---: |
| > 0.001 | 104 | 104 | 104 |
| ≥ 0.05 | 39 | 39 | 39 |
| ≥ 0.25 | 8 | 8 | 8 |

The availability counts above also held at box IoU ≥ 0.75. The median
true-class score at the geometry-assigned wrong anchor was **0.000192**,
versus **0.01513** for that anchor's wrong label, and the median rank
of the correct class there was **7 of 21**. Allowing other spatially
eligible anchors raised the median best raw true-class score to
**0.01220**. In 60 cases, a correctly labeled emitted alternative
actually scored higher than the wrong label at the geometry-assigned
anchor. That assignment optimizes overlap, not confidence, so the 113
cases must not be interpreted as 113 objects with no correct detection,
or as 113 cases where the wrong class globally outranked the correct one.

**Top-k is not the observed bottleneck for this cohort.** Most correct
alternatives already survive; many have low absolute scores, and the
class tends to rank poorly on the original matched anchor. A change to
the top-k budget is not supported by this audit. A later analysis could
measure whether correct alternatives beat actual competing detections
under one-to-one matching, rather than increasing the proposal budget.

Local evidence:
`outputs/auliya-bc-local-lab-haar-v1/pretopk_113_result.json`
(SHA-256 `6a52cbac0897c2e29a55f531a141588e62636bfd49bd27727612fcc56d47fc89`).
No training, threshold changes, group A access or remote repository
write.
