# Auliya B→C: score overlap on the full C split

The earlier 113-case cohort established that most emitted true-class
alternatives receive one-to-one TP credit but score low. This audit
uses **all 420 C validation images**, the same pinned B-trained RGB
checkpoint cache and all predictions returned at the native floor.
No model inference or training is needed.

- Recover the native class-aware mask matches at all ten IoU thresholds
  and verify exact per-prediction TP parity with Ultralytics 8.4.96.
  Recompute mask AP50–95 and compare it to the frozen C endpoint.
- For Biji Hitam, Biji Hitam Pecah and Biji Pecah, compare TP and FP
  scores at mask IoU .50. Report the descriptive pairwise ranking
  statistic P(TP > FP) with half credit for ties and TP/FP counts at
  the native floor (> .001) and existing diagnostic points (≥ .05
  and ≥ .25). Count fixed native assignments, without rematching or
  selecting an operating point. Recall uses all C ground-truth objects
  of that class; precision uses retained predictions.
- To explain high-score FP, split them by same-class mask eligibility
  (duplicate or matching conflict), same-class box overlap but low
  mask IoU, other-class box overlap, and no box IoU ≥ .50. For
  other-class overlaps, record the highest-IoU annotated class, or mark
  the class attribution ambiguous when a different class is within
  .05 IoU of the highest. This is diagnostic association, not proof
  of physical defects or a proposal to change the detector.

Group A stays closed. No score, candidate, threshold, or matched
label is changed. The classwise distributions are descriptive for
this checkpoint and validation split; repeated views are not
independent physical specimens.

## Result — 2026-12-16

All 420 C images were included, with 60 annotations for each target
class (180 total). Native mask TP flags and mask AP were reproduced
exactly; no detector was run.

| Class | Native mask AP50–95 | TP / FP > .001 | TP / FP ≥ .05 | TP / FP ≥ .25 |
| --- | ---: | ---: | ---: | ---: |
| Biji Hitam | 8.11% | 56 / 1,382 | 14 / 113 | 2 / 27 |
| Biji Hitam Pecah | 14.73% | 57 / 1,286 | 21 / 80 | 10 / 23 |
| Biji Pecah | 6.00% | 55 / 2,974 | 32 / 421 | 9 / 87 |
| **Pooled counts** | — | **168 / 5,642** | **67 / 614** | **21 / 137** |

The .25 → .05 diagnostic comparison adds **46 TP and 477 FP** (10.37
additional FP per additional TP). Pooled recall rises from 11.67% to
37.22%, while precision falls from 13.29% to 9.84%. This argues against
globally lowering the threshold as a fix; the numbers are from counting
the same outputs, not from deploying a new threshold.

| Class | Median TP score | Median FP score | Pairwise TP ranks above FP | FPs at or above median TP |
| --- | ---: | ---: | ---: | ---: |
| Biji Hitam | .01080 | .00283 | 72.75% | 292 |
| Biji Hitam Pecah | .01541 | .00231 | 80.99% | 166 |
| Biji Pecah | .07268 | .00418 | 79.53% | 332 |

At ≥ .25, **136/137** FP overlapped another annotated class by box IoU
≥ .50; the remaining one was a same-class mask duplicate/conflict.
None was in the no-box-overlap or same-class weak-mask categories.
Directional associations differ by class:

- **Biji Hitam:** 26/27 high-score FP overlap **Biji Hitam Pecah**,
  and one overlaps Biji Coklat. At ≥ .05, 68 of the 113 FP still
  overlap Biji Hitam Pecah.
- **Biji Hitam Pecah:** the most frequent high-score FP source is
  **Kulit Kopi Ukuran Kecil** (10/23), then Biji Hitam (6) and
  Biji Hitam Sebagian (5); one overlaps Biji Coklat and one is a
  same-class mask duplicate/conflict.
- **Biji Pecah:** 87 high-score FP span many classes. The largest
  sources are Biji Berlubang Satu (16) and Kulit Kopi Ukuran Besar
  (13), rather than any single rival.

**Disposition:** the full C result shows class-score overlap, not a
simple global underconfidence offset. A narrow next question is
whether the directional error (annotated Biji Hitam Pecah predicted as
Biji Hitam) reflects a viable geometry-matched rival decision rather
than a separate low-scoring duplicate. Do not infer that this audit
has validated such a correction, or generalize it to Biji Pecah's
diffuse false positives. No new scoring rule or operating point.

Local evidence:
`outputs/auliya-bc-local-lab-haar-v1/full_C_score_overlap.json`
(SHA-256 `975c940e08331c6494558f83ab913d608caa9a947b286648062c027f38353ddb`).
