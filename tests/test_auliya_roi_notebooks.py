"""The Colab entry points must run the same corrected evaluator revision."""
import ast
import json
from pathlib import Path
import re

from coffee_detector.auliya_roi_classifier import ROI_EVAL_DIR, ROI_MASK_MAPPING


def test_aligned_roi_notebook_contracts():
    notebooks = Path(__file__).resolve().parents[1] / "notebooks"
    pins = set()
    for label in ("Two_Stage_ROI_V2", "Fold_C_Stage2", "Group_A_OneShot_Eval", "Group_C_OneShot_Eval"):
        path = notebooks / f"Auliya_{label}_Colab.ipynb"
        cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
        sources = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
        for source in sources:
            compile(source, str(path), "exec")
        settings = {
            stmt.targets[0].id: ast.literal_eval(stmt.value)
            for stmt in ast.parse(sources[0]).body
            if isinstance(stmt, ast.Assign) and isinstance(stmt.targets[0], ast.Name)
            and isinstance(stmt.value, ast.Constant)
        }
        assert re.fullmatch("[a-f0-9]{40}", settings["CODE_SHA"])
        pins.add(settings["CODE_SHA"])
        if label.startswith("Group_"):
            assert settings[f"AUTHORIZE_GROUP_{label[6]}_TEST"] is False
            assert "aligned_v1" in sources[0]
        else:
            assert ROI_EVAL_DIR in sources[-1] and ROI_MASK_MAPPING in sources[-1]
            if label == "Two_Stage_ROI_V2":
                assert settings["EVAL_ONLY"] is True
    assert len(pins) == 1
