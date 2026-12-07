"""CPU-only tests of frozen audit helpers; no model or dataset access."""
import ast
from pathlib import Path
import math
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.ndimage import binary_erosion

SOURCE = Path(__file__).resolve().parents[1] / "tools/auliya_complementarity_audit.py"
tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
env = dict(np=np, linear_sum_assignment=linear_sum_assignment, binary_erosion=binary_erosion, math=math)
for node in tree.body:
    if isinstance(node, ast.FunctionDef) and node.name in {"match", "iou", "boundary_band"}:
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(SOURCE), "exec"), env)
match, iou, boundary_band = (env[k] for k in ("match", "iou", "boundary_band"))

def test_match_prioritizes_cardinality_over_overlap():
    assert match(np.array([[.99, .51], [.50, .49]]), np.array([.9, .9])) == {0: 1, 1: 0}

def test_confidence_and_empty_predictions():
    assert match(np.array([[.99, .70]]), np.array([.1, .9])) == {0: 1}
    assert match(np.empty((2, 0)), np.empty(0)) == {}

def test_iou_and_boundary():
    m = np.zeros((20, 20), dtype=bool)
    m[3:15, 3:15] = True
    assert iou(m, m) == 1.
    assert iou(m, ~m) == 0.
    band = boundary_band(m)
    assert 0 < band.sum() < m.sum()
    assert np.all(~band | m)
