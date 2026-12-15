import importlib
from pathlib import Path

import pytest


def _module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'tools'))
    return importlib.import_module('auliya_bc_defect_visibility')


def test_family_counts_once_and_separate_view_must_be_a_different_frame(monkeypatch):
    m=_module(monkeypatch)
    records=[dict(object_id=f'bean{i}',group='B',cls=5,source='first' if i<2 else 'second') for i in range(3)]
    grouped=m.family_components(records,[(0,1),(1,2)])
    assert len(grouped)==1
    selected=m.review_sample(grouped)
    assert len(selected)==2 and len({r['source'] for r in selected})==2
    assert len({r['family'] for r in selected})==1


def test_blind_rating_is_family_weighted_and_disagreement_not_hidden(monkeypatch):
    m=_module(monkeypatch)
    rows=[dict(id=f'D{i}',family='F1' if i<3 else 'F2',group='C',cls=6) for i in (1,2,3)]
    marks=[dict(id=r['id'],broken='yes',broken_zone='TL',dark='yes',dark_zone='whole',notes='Visible.') for r in rows]
    marks[1].update(dark='uncertain',dark_zone='-')
    per, cohort=m.review(rows,marks)
    g=per['C:Biji Hitam Pecah']
    assert g['families']==2 and g['views']==3 and g['two_view_families']==1
    assert g['dark']['family_states']=={'discordant':1,'yes':1}
    assert g['broken']['repeat_positive_zone_overlap']==1
    assert g['both_expected_all_reviewed_views']==1 and cohort['reviewed_unique_families']==2
    with pytest.raises(RuntimeError,match='cover exact'):
        m.review(rows,marks[:-1])


def test_manifest_only_accepts_expected_b_c_variations(monkeypatch):
    m=_module(monkeypatch)
    monkeypatch.setattr(m,'EXPECTED_COUNTS',{'B':1,'C':1})

    class Manifest:
        def read(self,path):
            assert path=='metadata/split_manifest_v4.csv'
            return b'split,file,var,kelompok\ntrain,b.txt,V4,B\ntest,c.txt,V5,C\nvalid,locked.txt,V1,A\n'

    assert m.inventory(Manifest())==[('test/images/c.jpg','C'),('train/images/b.jpg','B')]
