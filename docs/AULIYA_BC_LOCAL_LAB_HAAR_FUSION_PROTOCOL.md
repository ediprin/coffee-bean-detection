# Auliya B→C: local Lab–Haar class fusion

Question: do local color and wavelet statistics add information beyond a
capacity-matched local RGB reader for Biji Hitam (5), Biji Hitam Pecah
(6), and Biji Pecah (11)? This is an exploratory screen on already
examined group C, not independent confirmation.

- Pin the original B-trained YOLO26n-seg RGB checkpoint, archive hashes,
  and Ultralytics 8.4.96. No detector, box, mask, confidence or candidate
  budget changes. Use only B (375 train images) and C (420 validation
  images); group A stays closed. Replay the native endpoint before a
  comparison is interpretable.
- For each exact decoded box, consider its highest scoring emitted row.
  Only rows natively classified into the three target classes can move.
  Read from the native photograph with its unchanged **predicted** mask,
  never from annotated mask support. Subdivide the predicted crop into
  quadrants, each split into the mask's interior and inner rim. Read
  several regions, not the strongest Haar response. If support is missing,
  retain the native class. This is a label-only experiment, not a new
  candidate generator; misses outside the route cannot be recovered.
- Common input: native scores, mask support and RGB summaries in the
  same regions. Compare two zero-initialized bounded multinomial residuals
  of exactly equal dimension. The control adds RGB IQR and a luminance
  gradient; the treatment substitutes relative Lab luminance, a/b IQR
  and two-scale luminance Haar detail. The residual can swap the primary
  label with an already-emitted rival in the same exact box; it cannot
  alter any row's score. Do not infer dark pigmentation from chroma IQR.
- Fit only the two small readers on B geometry-matched, labeled candidates,
  weighting repeated observations from the same provisional image family
  together. The detector trained on B already, so B fit statistics are
  not evidence of generalization. Neither a cutoff nor a regularizer is
  tuned on C. Evaluate on all C images, including those without target
  annotations. Count per-family matched-instance rescue/regression,
  classwise box and mask AP50–95, and TP/FP at the existing .25 confidence
  and .50 IoU diagnostic point. The original predictions and both readers
  are evaluated from the same immutable candidate cache. Also report how
  many wrong matched decisions are unreachable because the native class
  is outside the usable route or the allowed residual cannot reverse
  its logit margin.

Decision: advance only if the treatment improves target mean mask AP
over both native RGB and the equally sized RGB reader, has more correct
matched family decisions than the RGB reader, does not lose 18-class
mask mAP relative to the stronger control, and does not increase pooled
target mask FP at the fixed diagnostic point relative to that reader.
Treat fail or weak evidence as exploratory; do not sweep transforms,
thresholds or regions on C. Run only a bounded capture smoke test before
the full screen. Cache generation is inference, not detector training.

## Execution

`tools/auliya_bc_local_lab_haar.py` has separate `preflight` (small B
smoke check), `capture --role B` and `capture --role C` commands. Supply
`--metadata`, `--bundle`, `--checkpoint`, `--families` (the frozen
`auliya-bc-defect-visibility-v1/unblind_key.json`), and `--output`.
Each invocation exposes exactly its given group to the validator.
It verifies the native raw-output reconstruction and exact offline AP
replay with no label corrections. The preflight wrote an incomplete
artifact, deliberately unusable for scoring. It covered nine B scenes
with 265 usable route candidates and exact native AP replay; no reader
was fit.

Once full captures are available and the two small readers are
authorized, use:

```text
python tools/auliya_bc_local_lab_haar.py screen --B cache_B.json --C cache_C.json --output result.json --authorize-head-fit
```

The screen rejects matched B/C family overlap and calibrates the C
endpoint against the frozen original before fitting. Repeated-view
weights reflect the verified crop-family proxy, not confirmed physical
bean identities. Keep candidate caches and score output out of Git.

## Development result

Both full captures ran on CPU and exactly replayed the native validator
AP (maximum absolute cache difference zero). The C native endpoint also
passed historical calibration. The two 267-parameter readers were fit
on 105 matched B candidates from 89 provisional families (35 Hitam,
44 Hitam Pecah, 26 Pecah). The detector remained frozen.

| C endpoint | Target mask AP50–95 mean | 18-class mask mAP50–95 | Matched family accuracy | Target mask TP / FP at .25, IoU .50 |
| --- | ---: | ---: | ---: | ---: |
| Native RGB | 9.61472% | 21.27432% | 20.21% | 21 / 137 |
| Local RGB reader | 9.62360% | 21.27580% | 20.21% | 21 / 137 |
| Local Lab–Haar reader | 9.62433% | 21.27592% | 20.05% | 21 / 137 |

Relative to the RGB reader, fusion gained **0.00073 percentage point**
in target mask AP, rescued no matched object and regressed one
(178 unchanged; 67 families unchanged and one regressed). Biji Pecah
mask AP was unchanged (6.00093%). The family-accuracy criterion failed;
**STOP_LOCAL_FUSION**. The numerical AP gain is negligible and not
evidence of stronger discrimination.

The follow-up opportunity census explains why this was a narrow test:
179 of 180 target objects had a geometry-only match at the .001 cache
floor and box IoU ≥.50. Of the 144 wrong matched native predictions,
113 were already labeled outside the three target classes, 19 more
were inside the route but beyond the maximum logit correction, and
only 12 were reachable within the fixed route and bound. These counts
do not imply that the boxes are precise at higher IoU or that the
12 correct labels are identifiable. They motivate measuring
class-candidate recall before top-k for the actual confusion partners,
not automatically widening the route, increasing the residual, or
retraining this head on C.

Raw local report: `outputs/auliya-bc-local-lab-haar-v1/result.json`
(SHA-256 `33cecda5d5cc4a429539fafe3695feb843954b3b7ba4f55e9be21deaca7cfaac`).
Group A stayed closed.
