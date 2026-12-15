# Frequency–Angular Response Surface v1

## Objective
Exploratory candidate selection on the same official fold-A validation data, not independent confirmation. V2 showed one BH-adjusted attenuation-versus-amplification result (HAAR_MASK2, q=.048) but not angular superiority over isotropic attenuation. Prioritize local defect correctness rather than aggregate AP alone. RGB_MASK2 and HAAR_MASK2 share a comparable mask head, but independently trained checkpoints do not isolate frontend causality.

## Frozen input contract
Exact checkpoint SHA-256, pinned source/pilot/Zenodo metadata, six-arm historical audit, v2 run 20261215T134641216796Z. Validate 119 images, match all 376 GT, analyze 302 primary18 GT, including 70 local-defect GT (classes 0–2). Grid 2, imgsz 640, batch 4, diagnostic confidence .25 and box IoU .5, inference confidence .001. No training or physical Group A test access. Verify historical identity and v2 GT fingerprints. Report exact replication drift for three HAAR_MASK2 anchor conditions.

## Response surface
Four radial scales sigma (.06,.12,.18,.24 cycles/model-input pixel), four relative doses (.25,.5,.75,1), angular mixture m (0,.5,1). Filter multiplier on luminance Fourier field: [1-exp(-r²/(2 sigma²))] [(1-m)+m(cos^8(theta-pi/4)+cos^8(theta-3pi/4))]. Hermitian symmetrization and reflected border. m=0 isotropic, m=.5 blended, m=1 diagonal-selective. Smooth high-pass scales, not disjoint frequency bands. Achromatic perturbation after preprocessing and before the frontend. V2 symmetric gamut limiter plus DC balancing; no clipping for new grid. Shared per-image RMS budget across ALL 12 scale/mixture fields, min(.005,.8 times weakest bounded RMS), multiplied by dose. This may yield very small perturbations. Log actual RMS, alignment and mean shift; bounded operations can alter ideal spectral selectivity. New grid is not identical to v2 since dose reference family changed.

48 grid conditions per checkpoint plus identity and 3 exact v2 reference anchors (legacy diagonal .5, high isotropic 1, high diagonal 1), 52 per checkpoint, 104 passes total. Legacy anchor intentionally retains v1 clipping. Anchors are not eligible for shortlist; they serve as reference only. Same input-content hash across grid conditions and arms. Exact v2 GT fingerprints.

## Frozen candidate selection
For each arm, grid candidate eligible only if:
- local net correctness gain >=2 objects (of 70);
- aggregate net correctness gain >=0;
- no local class loses >1 correct object;
- mask mAP delta >=-.25 pp, Bottom-3 and Worst delta >=-.5 pp each, box mAP delta >=-.5 pp;
- total unmatched predictions increase <=3 (class-agnostic GT matching; not COCO false-positive count).
These are pragmatic predeclared tolerances, not equivalence/noninferiority tests. Rank eligible candidates by descending local net, Worst delta, Bottom-3 delta, mask mAP delta, then ascending dose, sigma and mixture. Select at most one isotropic and one angular HAAR_MASK2 candidate; report the matched isotropic sigma/dose for angular even if ineligible. Empty shortlist is valid. No test set optimization or claim of independent confirmation. Candidate selected on same validation fold; train and confirm later under frozen independent protocol.

## Reports
Per-class and paired correctness, rescue/damage, common-matched IoU, AP, unmatched predictions, distortion, candidate ranking and shortlist. Two-sided image-cluster sign-flip tests and BH correction separately for grid-vs-identity (192 tests) and angular-vs-matched-isotropic (128 tests), all/local scopes and two arms. Pointwise cluster bootstrap CIs, not simultaneous; exchangeability and cluster independence assumptions apply. No significance-based shortlist or evidence of angular superiority simply from rank. No class logits/margin extraction.

## Run
Colab GPU T4, mount existing Drive, Run all. Notebook embeds source and pinned compatibility modules. Outputs experiments/auliya-frequency-angular-response-surface-v1/<timestamp>; final ZIP only on completion. Synthetic tests before GPU inference. Authoring status: code and notebook stored; real-data execution not verified.
