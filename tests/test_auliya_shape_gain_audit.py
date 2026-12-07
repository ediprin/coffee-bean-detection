import importlib.util
from pathlib import Path

import pytest
import torch

from coffee_detector.auliya_shape_coeff import FOCUS, ShapeCoeffModel


spec = importlib.util.spec_from_file_location(
    'gain_audit', Path(__file__).resolve().parents[1] / 'tools/auliya_shape_gain_audit_cell.py')
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def test_intervention_changes_only_shape_gains_and_target_logits():
    model = ShapeCoeffModel('yolo26n-seg.yaml', nc=21, verbose=False).eval()
    x = torch.rand((1, 3, 96, 128), generator=torch.Generator().manual_seed(19))
    with torch.inference_mode():
        for project in (model.model[-1].shape_one2one, model.model[-1].shape_one2many):
            project.gain.fill_(.4)
            project.projection.bias.fill_(.3)
        before = {k: v.clone() for k, v in model.state_dict().items()}
        active = model(x)[1]['one2one']
        audit.zero_gains(model)
        zero = model(x)[1]['one2one']
    changes = [k for k, v in model.state_dict().items() if not torch.equal(before[k], v)]
    assert len(changes) == 2 and all(k.endswith(('shape_one2one.gain', 'shape_one2many.gain')) for k in changes)
    assert all(torch.equal(active[k], zero[k]) for k in ('boxes', 'mask_coefficient', 'proto'))
    assert not torch.equal(active['scores'][:, FOCUS], zero['scores'][:, FOCUS])
    other = [i for i in range(21) if i != FOCUS]
    assert torch.equal(active['scores'][:, other], zero['scores'][:, other])


def test_checkpoint_resolution_ignores_wrong_digest(tmp_path, monkeypatch):
    inputs, output = tmp_path / 'input', tmp_path / 'output'
    path = inputs / 'saved' / audit.RUN_DIR / 'SHAPECOEF1/weights/last.pt'
    path.parent.mkdir(parents=True)
    path.write_bytes(b'checkpoint')
    with pytest.raises(FileNotFoundError, match='Notebook Output'):
        audit.find_checkpoint(inputs, output)
    monkeypatch.setattr(audit, 'CHECKPOINT_SHA', audit.sha(path))
    assert audit.find_checkpoint(inputs, output) == path


def test_paired_transitions_preserve_validation_object_inventory():
    active = {1: 'wrong', 2: 'miss', 3: 'correct'}
    zero = {1: 'correct', 2: 'miss', 3: 'wrong'}
    assert audit.transitions(active, zero) == {'wrong_to_correct': 1, 'miss_to_miss': 1, 'correct_to_wrong': 1}
    with pytest.raises(RuntimeError, match='ground truth'):
        audit.transitions(active, {1: 'wrong'})
