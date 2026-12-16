# Auliya B→C: what raised AF2 AP on Biji Hitam and Hitam Pecah?

Compare the native seed-42 RGB, AF2 and Haar YOLO26n-seg checkpoints over
all 420 images in validation C. Use the exact frozen prediction caches,
same 60 annotations for each class, native class-aware matching and
mask AP50–95. Obtain geometry for attribution from the frozen RGB
cache and from read-only AF2/Haar checkpoint replay on C. Require
replay class, TP mask flags and image census to agree with the
caches; tolerate only small score rounding, and use archived scores
for all comparisons. Do not change the native confidence floor,
top-k, weights or matching. Group A stays closed.

For each target class, partition native predictions into three streams
at each mask IoU: TP, FP overlapping the other class in the pair,
and all other FP. Freeze the overlap association at mask IoU .50 and
box IoU ≥ .50 using the previous full-C rule: first exclude same-class
eligible masks and same-class box overlaps, then identify the strongest
other-class overlap, treating different-class rivals within .05 IoU
as ambiguous. Thus a paired-rival FP cannot be a TP at a stricter IoU.
On unchanged outputs, report TP, total FP and paired-rival FP at the
existing diagnostic cutoffs and the median TP score at mask IoU .50.

For AP attribution, independently swap counts and empirical score
distributions for the three streams (six factors) between RGB and
each frequency variant. Use deterministic quantile resampling and
average marginal effects across all swap orders at all ten IoUs.
Verify baseline AP at both mixed-stream endpoints, report any score
tie drift or empty-distribution fallback, and check the result against
swapping the three entire streams. Attribution is score/count
accounting on frozen predictions, not a detector intervention or
proof that preprocessing makes the detector count physical defects.
No training, threshold tuning, or new postprocessing rule.

## Result

Native AP reproduced exactly. On all 420 C images, the comparison
at mask IoU .50 and the **existing** score ≥ .25 diagnostic was:

| Predicted class | Model | Mask AP50–95 | Median TP score at native floor | TP / FP ≥ .25 | FP on paired rival ≥ .25 |
| --- | --- | ---: | ---: | ---: | ---: |
| Biji Hitam | RGB | 8.11% | .01080 | 2 / 27 | 26 |
|  | AF2 | 22.89% | .04419 | 12 / 8 | 2 |
|  | Haar | 8.41% | .01781 | 2 / 27 | 26 |
| Biji Hitam Pecah | RGB | 14.73% | .01541 | 10 / 23 | 6 |
|  | AF2 | 33.84% | .32471 | 35 / 39 | 6 |
|  | Haar | 25.03% | .06674 | 17 / 27 | 8 |

The six-factor accounting versus RGB, in percentage points:

| Class | Variant | TP count | TP scores | Rival FP count | Rival FP scores | Other FP count | Other FP scores | Net AP change |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Biji Hitam | AF2 | −0.56 | **+13.23** | +0.31 | **+6.13** | −1.79 | −2.54 | **+14.78** |
|  | Haar | −0.27 | +1.74 | −0.30 | −0.67 | −0.74 | +0.55 | +0.30 |
| Biji Hitam Pecah | AF2 | +2.11 | **+25.59** | −0.99 | +0.64 | −5.44 | −2.79 | **+19.11** |
|  | Haar | +1.09 | **+11.65** | −0.52 | −0.57 | −1.55 | +0.20 | **+10.30** |

There was no endpoint tie drift or empty-distribution fallback. The
whole-stream swaps agree with the direction: AF2 Biji Hitam gains
+12.54 pp from the TP stream and +6.39 pp from the paired-rival FP
stream, offset by −4.15 pp from all other FP. AF2 Biji Hitam Pecah
gains +27.55 pp from TP and loses .36 pp from paired-rival FP and
8.08 pp from other FP.

**Biji Hitam: both effects occur, but improved TP ranking dominates.**
The high-score error Biji Hitam predicted on Biji Hitam Pecah fell
from 26 to 2. At the native floor, the paired-rival FP count only fell
from 255 to 233, and total FP actually increased from 1,382 to 1,908.
The paired-rival benefit therefore mostly reflects a less damaging
score distribution, not elimination of all such predictions.

**Biji Hitam Pecah: AF2 and Haar mainly improve TP scores.** AF2's
high-score paired-rival FP count stays at six, and total high-score
FP rises from 23 to 39. Hence the evidence does not support a
general claim that AF2 reduces errors in both directions. These
findings describe one seed on C and do not authorize changing
thresholds or opening group A.

Local reports under `outputs/auliya-bc-local-lab-haar-v1/`:

- `black_pair_sources_C.json` — SHA-256
  `68d84b65db6a11e388422c0fd94654b2f2f0405b0744ca1f4472216e017031ea`.
- `black_pair_attribution_C.json` — SHA-256
  `c805c19b74d96cf009fb522e8ac7150146ea3d12eac6a840cff6134db7ba4790`.
