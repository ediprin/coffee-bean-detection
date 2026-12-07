# Auliya official fold A: HAAR_MASK2_FRECSA (Kaggle)

Status: implementation prepared; no GPU execution or performance result yet.
Separate branch from 55e68dc7c8be4a03105f548cd26250804c62b81a. No changes to the original branch.

## Question and one treatment
Does a FReCSA-style residual recalibration on the fused mask prototype feature improve the completed HAAR_MASK2 baseline? Use the full channel then spatial attention from the Coffee17 C2 implementation (blob 352f35d9b5d574bda96bc530fd3a49935bb7dd38), kernel 7, bias .5. Insert after Proto26.feat_fuse and before native Proto.forward; mix via a zero-initialized tanh scalar. Semantic auxiliary branch, box/class/mask-coefficient architecture, HAAR, 32 prototypes and MASK2 are unchanged. Training updates shared parameters. This is a new placement/adaptation, not literal paper reproduction. Citation: Zhuang et al. ESWA 2025, DOI 10.1016/j.eswa.2024.125463. C2 failed Coffee17 internal OOF; no new classification claim.

Historical control is HAAR_MASK2 best.pt SHA 454670887bb0ee7a941d43af92cda3f31279aa384bbbd682a4c71b6de2be1dcb. Use its original validation_result.json and factorial_validation.json (SHA c85ae8945c07bc3bc71ccbe19b316ee23ccf1981968f535f4216448f6d1d644e). No control retraining by default. Candidate starts from official pretrained YOLO26s-seg, not a trained coffee checkpoint.

## Contract and gate
Official fold A development 676/119, all 21 output classes, 18-class primary mask metrics; seed 0, 80 epochs, patience 25, imgsz 640, batch 16, workers 4, all original optimizer/augmentation settings, stride-2 training targets and stride-4 checkpoint selection. Exact Ultralytics 8.4.210, historical GPU and Torch version required; if Kaggle differs, STOP and register a separate matched control rather than silently relaxing the contract. Group A test remains closed. One arm only. Common-grid stride 4 batch 16 and stride 2 batch 4; reproduce historical control endpoints within 0.1 pp.

Exploratory proposed screen gate (frozen before training): stride-2 Macro18 +0.5 pp or more AND AP95 +1 pp or more AND Bottom-3 nonnegative AND Worst no worse than -1 pp; stride-4 Macro18 and box AP21 no worse than -0.5 pp, Bottom-3 and Worst no worse than -1 pp. These are researcher-chosen screen thresholds, not statistical significance. Pass retains candidate for review; failure stops without tuning or further seeds. No held-out test or publication superiority claim.

## Kaggle
Notebook: notebooks/Auliya_Official_Fold_A_HAAR_MASK2_FRECSA_Kaggle.ipynb.
Attach private input(s) containing the original pilot ZIP auliya-robusta-sni-frequency-colab-v1.zip, original source ZIP auliya-official-fold-a-haar-mask2-source-v1.zip, HAAR_MASK2/weights/best.pt and HAAR_MASK2/validation_result.json, and factorial_validation.json. Keep filenames and folder structure. Notebook embeds two new Python modules; it checks hashes of existing bundle/weights/metadata, does not need GitHub authentication. Use GPU T4 and internet for official assets and pinned dependencies. Audit only by default. Save entire /kaggle/working/auliya-official-fold-a-haar-mask2-frecsa-v1/ as Notebook Output including last.pt, best.pt, run contract, progress and logs. No checkpoint deletion. Set PREVIOUS_OUTPUT to exact saved run folder for resume; never run two sessions for same candidate. GPU preflight, actual Kaggle availability and runtime compatibility not yet verified. A failed preflight is a blocker, not a negative scientific result.
