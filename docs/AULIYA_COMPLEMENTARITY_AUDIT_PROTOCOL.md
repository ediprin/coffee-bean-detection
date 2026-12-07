# Auliya fold A — complementarity audit v1 (2026-12-07)

Status: exploratory inference-only protocol; GPU run pending. Base commit 9791f4c47fdec58428a5b0d59baa82575a4806dc. No modification to original frequency or FReCSA training branches. No training, tuning gates, or opening held-out physical Group A.

## Design
Six frozen checkpoints RGB, HAAR, AF2, RGB_MASK2, HAAR_MASK2, RGBMARGIN1. Exact checkpoint and data hashes in notebook. Official fold A validation only (119 images, 302 primary18 objects); all 21 classes participate in matching before primary18 filtering. CommonMaskGridValidator, direct polygon rasterization, grids 4 and 2, batch 16 and 4 respectively; stride 2 is diagnostic. Confidence .10/.25/.50, box IoU .50/.75, mask IoU .50/.75/.90/.95. Class-blind one-to-one matching maximizes valid pair cardinality then summed box IoU. Unmatched GT counts as failure in full-GT analysis; common-matched pairs reported separately. All model subsets evaluated. No threshold optimization. Historical endpoint drift and actual runtime recorded. FReCSA excluded until completed.

## Interpretation
Semantic oracle: at least one matched correct class. Geometric oracle: maximum matched mask IoU. Joint oracle: same model meets class and mask criteria. Hybrid oracle: separate semantic and geometric donors, GT-dependent. These are diagnostic quantities, not deployable ensemble AP. Boundary band overlap is exploratory (2% raster diagonal), not standard boundary AP. Postprocessed labels/scores only, not raw logits or true-class ranks. GT indices local to grid; don't join grids blindly. Reused validation findings are hypothesis-generating only; no causal claim about modules or independent generalization.

## Run
Import notebooks/Auliya_Complementarity_Audit_Kaggle.ipynb into separate Kaggle session, GPU T4 and internet enabled. Setup checks hashes of existing private inputs/cache or downloads via existing Drive link permissions. No sharing changes. Exact compatibility module source from base commit. If Drive blocks downloads attach original inputs privately. Save complete notebook outputs under /kaggle/working/auliya-complementarity-v1. Review audit_report.json for endpoint drift before interpretation.

## Output
instance_predictions.csv, pairwise_rescue_damage.csv, subset_oracles.csv, per_class_oracles.csv, instance_oracle_routes.csv, unmatched_predictions.csv (per-image counts), arm_summary.csv, audit_report.json. Partial CSV and endpoint JSON are not complete results.

## Verification
Runner embedded in notebook and mirrored at tools/auliya_complementarity_audit.py. CPU tests cover matching priority, confidence, empty predictions and mask overlap. Full Kaggle GPU execution not yet verified.
