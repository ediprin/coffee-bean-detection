# Auliya B/C: fracture traces versus ordinary edges

Use the 11 edge-only families in the 19-family region extension, one
native B/C crop per family. Keep their fracture traces unchanged. On the
same anonymous photo panels, mark one visually continuous outer rim
and (only where distinguishable from the damage) one plausible natural
groove. Freeze the controls before computing responses; ambiguous
grooves are missing controls, not negative observations. A continuous
rim means the marked section looks intact in the photo, not that the
bean itself is intact.

For each line, use five equally spaced bin centers along native-pixel
arc length. Compute the existing fixed Lab chroma-spread and Haar
detail scores in equal square windows (the previous 20%-of-long-side
scale). The original inside-mask support gate applies; external pixels
cannot enter either feature. For each comparison, exclude a window if
it intersects a sampled window on the other line; require at least
three supported, nonoverlapping windows per line, then take the median
per line and count one win/tie/loss per family. Summarize fracture
versus intact rim and versus the groove separately, reporting missing
controls, exclusions and coverage per B/C group.

This is a targeted same-photo assay of a visible trace, not automatic
localization, and the mask is the archived whole-bean annotation, not
a model prediction. Matching within a photo controls bean appearance
and exposure globally, not local lighting, geometry or pigmentation.
No training, detector calls, thresholds fitted to model predictions,
or access to group A.

## Result

| Control on the same bean | Scored / reviewed families | Lab: fracture higher | Haar: fracture higher |
| --- | ---: | ---: | ---: |
| Intact-looking rim, B | 6/8 | 5/6 | 5/6 |
| Intact-looking rim, C | 3/3 | 3/3 | 3/3 |
| **Intact-looking rim, pooled** | **9/11** | **8/9** | **8/9** |
| **Plausible natural groove, pooled** | **3/11** | **2/3** | **3/3** |

The two rim exclusions were in B and lacked enough supported pixels after
applying the frozen mask rule. There were no ties. Both cues beat the rim
in seven of the nine usable families; their single losses were on different
families. Both went 5/5 for Biji Pecah and 3/4 for Biji Hitam Pecah versus
the rim. All three assessable grooves were Biji Pecah (two B, one C),
so the groove result says nothing about groove separation in Biji Hitam
Pecah. The eight remaining views had no control groove marked.

Inside-mask support differed between fracture and rim: pooled median
45.0% vs 33.7%; in C, 98.0% vs 32.4%. Thus stronger response at a
manually labeled break does not yet establish fracture specificity under
matched geometry. The comparison also cannot be used to rank raw Lab and
Haar delta magnitudes, which have different units. Combined with the
earlier face-polygon audit, the supported use of Haar is **as a local
edge cue once a location is given**; it did not locate the annotated
exposed faces. The present assay provides no AP gain, automatic edge
selection, or new model decision. Do not combine channels, set a model
threshold, or enable training based only on these manually marked pairs.

Local evidence:
`outputs/auliya-bc-fracture-independent-review-v1/region_label_extension/fracture_line_control_result.json`.
Frozen control marks (`edge_control_marks.json`) SHA-256:
`de27dfb577ffc57ba1b5e8de419c6d51aaf9c3efe6ecb5496a00d3675da5b602`.

## Depth- and count-matched sensitivity check

Reuse only the scored pairs and their previously retained windows; no
new control annotations or groups. Pool the unique valid in-bean pixels
in each line's retained windows to avoid counting a pixel twice. For
each pixel, use the whole-bean mask's Euclidean distance to the nearest
non-bean pixel (the crop exterior is also non-bean). Floor the distance
to a native-pixel depth bin. Within each bin, sample without replacement
from each line the same number of pixels, the smaller of the two counts.
Bins absent from either line do not contribute. At least 32 common
pixels per line are required, matching the previous absolute support
floor. Repeat this sampling with 64 fixed, reproducible draws and take
the median paired difference for each family; the fraction of positive
draws is a sensitivity diagnostic, not a confidence level. Use Haar
75th-percentile detail and Lab chromatic IQR norm unchanged. Show the
raw pooled and balanced results on the same assessable families so that
changes in aggregation can be separated from the effect of balancing.
This matches support area and marginal depth distribution, not local
edge orientation, illumination or foreground material. No threshold
tuning, training, detector inference or group A access.

### Sensitivity result

The same nine rim and three groove pairs were assessable after balancing.
The median shared support for the rim comparison was 1,723 native pixels
per line. Counts below represent families with a positive fracture-minus-
control difference, not pixels or draws.

| Control | Lab wins, raw → matched | Haar wins, raw → matched |
| --- | ---: | ---: |
| Intact-looking rim, B | 5/6 → 5/6 | 5/6 → 5/6 |
| Intact-looking rim, C | 3/3 → 3/3 | 3/3 → 3/3 |
| Intact-looking rim, pooled | 8/9 → 8/9 | 8/9 → 8/9 |
| Plausible natural groove, pooled | 2/3 → 2/3 | 3/3 → 3/3 |

The pooled median Haar difference versus the rim dropped from 0.0923
to 0.0809 in feature units, but the win count did not drop in either
group. Both cues remained positive in 5/5 Biji Pecah and 3/4 Biji Hitam
Pecah against the rim. The losses differed by cue. The C groove
comparison was nearly flat for Haar after balancing (+0.00064 in
feature units; 39/64 positive draws). The other two groove comparisons
were positive in all draws. All groove controls were Biji Pecah.

Differences in the number of supported pixels and their marginal
distance to the whole-bean outline therefore do not by themselves
explain the observed rim contrast on these photos. This does not rule
out orientation or appearance differences, or establish automatic
discrimination of SNI classes. If this line is pursued, the remaining
question is whether a fixed, annotation-free proposal rule can locate
these features on new families while rejecting intact rim and groove
responses. Repeating another marked-window comparison cannot answer
that question.

Local balanced report: `region_label_extension/fracture_depth_match_result.json`
under the same output directory. No experiment on group A or remote
repository write.
