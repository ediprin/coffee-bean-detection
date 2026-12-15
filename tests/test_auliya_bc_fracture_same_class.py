import importlib
from pathlib import Path

import numpy as np


def _module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'tools'))
    return importlib.import_module('auliya_bc_fracture_same_class')


def test_matching_maximizes_coverage_before_distance(monkeypatch):
    m=_module(monkeypatch)
    monkeypatch.setattr(m,'SCALES',np.ones(6))
    monkeypatch.setattr(m,'MATCH_RADIUS',.23)
    def case(f,x):
        return dict(family=f,appearance=[x,0,0,0,0,0])
    result=m.match_pairs([case('f1',.2),case('f2',-.2)],[case('f3',0.),case('f4',.5)])
    assert {(p['family'],n['family']) for p,n,_ in result}=={('f1','f4'),('f2','f3')}


def test_pairing_cannot_cross_class_or_acquisition_cells(monkeypatch):
    m=_module(monkeypatch)
    rows=[dict(group='B',cls=c,variation=v,family=k,state=s,appearance=[0]*6)
          for k,c,v,s in [('p',6,'V3','yes'),('n',6,'V4','no'),('n2',11,'V3','no')]]
    pairs,groups=m.compare(rows)
    assert not pairs and sum(x['visible'] for x in groups.values())==1


def test_missing_fracture_point_does_not_count_as_lost_local_pair(monkeypatch):
    m=_module(monkeypatch)
    entry=dict(group='C',appearance_distance=.1,contrasts={c:{'peak_minus_peak':.2,'marked_value':None,
           'peak_nonoverlapping_marked_patch':None} for c in m.CUES})
    z=m.summarize([entry])['C']['metrics']['haar_detail']
    assert z['peak_minus_peak']['wins']==1 and z['marked_value']['n']==0


def test_duplicate_family_never_becomes_both_case_and_control(monkeypatch):
    m=_module(monkeypatch)
    def r(key, state):
        return dict(family=key,object_id=key,group='B',cls=6,state=state,crop_sha256='same-crop')
    merged,diag=m.consolidate([r('old','yes'),r('new','no')],[None,None])
    assert not merged
    assert diag['excluded']==[{'families':['new','old'],'states':['no','yes']}]
    merged,_=m.consolidate([r('old','yes'),r('new','yes')],[None,None])
    assert len(merged)==1 and merged[0]['consolidated_families']==['new','old']
