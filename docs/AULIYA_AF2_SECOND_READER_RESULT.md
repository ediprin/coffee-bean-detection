# Auliya: AF2 second-reader result

**Disposition: keep HAAR_MASK2 + ISO unchanged.** The frozen label-only rule yielded one extra correctly labeled geometry-matched object, with no mask AP gain and essentially no box AP gain. That is insufficient to justify a second detector pass for this pair.

Scope: 119 official development validation images, 376 annotations, grid 2, seed-0 frozen checkpoints. No detector or reader training and no acquisition-group-A data opened. SHA-256s matched; the raw letterbox input and GT box/mask fingerprints agreed. The CPU run (PyTorch 2.13.0, Ultralytics 8.4.210) reproduced all five archived AP endpoints for each input model exactly. The `source/test` name seen in logs is an original Roboflow export path for images in the verified development validation list, not physical group A or a held-out test run.

| Metric | HAAR_MASK2 + ISO | With AF2 second reader | Change |
|---|---:|---:|---:|
| Correct matched label, Hitam + Hitam Pecah | 31/33 | 32/33 | +1 object |
| Mask mAP50–95, primary 18 | 90.9729% | 90.9729% | 0 pp |
| Mask AP50–95, Biji Hitam | 93.5333% | 93.5333% | 0 pp |
| Mask AP50–95, Biji Hitam Pecah | 84.5094% | 84.5094% | 0 pp |
| Bottom-3 mask AP50–95 | 83.9577% | 83.9577% | 0 pp |
| Worst mask AP50–95 | 81.5351% | 81.5351% | 0 pp |
| Box mAP50–95, all 21 | 94.2517% | 94.2534% | +0.0018 pp |

The rule changed four prediction rows: three Hitam→Hitam Pecah and one in reverse. Two changes rescued a Biji Hitam Pecah GT under the fixed geometry-only matching, the reverse change damaged one Biji Hitam Pecah GT, and one changed row was unassigned. Neither the 17 Biji Hitam GT decisions nor other-class GT correctness changed. Boxes, masks, confidence scores, and row order were kept fixed. The semantic count is conditional on the diagnostic box assignment/rule and is not mask TP credit; full mask AP was independently rematched over all native predictions and did not improve. The audit does not rule out every possible AF2 fusion, but it does not support this fixed second-reader rule, and no thresholds were retuned.

[Protocol](AULIYA_AF2_SECOND_READER_PROTOCOL.md) · [Raw summary](evidence/auliya-af2-second-reader-v1/summary.json) · [Four revised prediction rows](evidence/auliya-af2-second-reader-v1/relabeled_predictions.csv)
