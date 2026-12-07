import json, sys, itertools, math, hashlib, gc
from pathlib import Path
from collections import Counter
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
import torch
import ultralytics
from scipy.optimize import linear_sum_assignment
from scipy.ndimage import binary_erosion
from ultralytics import YOLO
from ultralytics.utils.metrics import box_iou
from coffee_detector.auliya_mask2 import CommonMaskGridValidator
from coffee_detector.experiments.compare_auliya_mask2 import _metrics
from coffee_detector.experiments.prepare_auliya_official_fold import validate_official_fold
from coffee_detector.analysis.auliya_robusta_preflight import REUSED_OBJECT_CLASSES, _sha256

CONF=(.10,.25,.50)
BOX=(.50,.75)
MASK=(.50,.75,.90,.95)
FRECSA='HAAR_MASK2_FRECSA'
GATE_OFF='FRECSA_GATE_OFF'

def match(ious, scores, conf=.25, threshold=.5):
    # Maximize valid pair cardinality first, then sum IoU. No class in matching.
    keep=np.flatnonzero(scores>=conf)
    overlap=ious[:,keep]
    if not overlap.size: return {}
    valid=overlap>=threshold
    r,c=linear_sum_assignment(np.where(valid,len(overlap)+1+overlap,0),maximize=True)
    return {int(i):int(keep[j]) for i,j in zip(r,c) if valid[i,j]}

def iou(a,b):
    u=np.count_nonzero(a|b)
    return float(np.count_nonzero(a&b)/u) if u else 0.

def boundary_band(m):
    # Fixed 2% raster diagonal; exploratory band overlap, not COCO boundary AP.
    n=max(1,round(.02*math.hypot(*m.shape)))
    return m & ~binary_erosion(m,structure=np.ones((3,3),bool),iterations=n,border_value=0)

def run(cfg):
    assert ultralytics.__version__=='8.4.210'
    assert torch.cuda.is_available(), 'GPU required'
    assert len(set(cfg['arms']))==len(cfg['arms']) and 'RGB' in cfg['arms']
    assert set(cfg['grids'])<= {2,4}
    data=validate_official_fold(Path(cfg['data']).resolve())
    assert _sha256(data.parent/'official_fold_contract.json')=='a1bcb6e1c7d2be1266cb29cf18a1a47b4b9d5fd3e92ea52956f60a70639d5c05'
    names=json.loads((data.parent/'official_fold_contract.json').read_text())['names']
    paths={str((data.parent/l).resolve()) for l in (data.parent/'val.txt').read_text().splitlines() if l.strip()}
    assert len(paths)==119
    for arm in cfg['arms']: assert _sha256(Path(cfg['weights'][arm]))==cfg['sha'][arm]
    out=Path(cfg['output']); rows=[]; fps=[]; metrics={}; truth={}
    assert FRECSA in cfg['arms'] and GATE_OFF not in cfg['arms']
    eval_arms=[*cfg['arms'],GATE_OFF]
    gate_diagnostics={}
    runtime={'torch':str(torch.__version__),'ultralytics':ultralytics.__version__,'gpu':torch.cuda.get_device_name(0)}
    for grid in cfg['grids']:
        metrics[str(grid)]={}; truth_grid={}; detection_signatures={}
        gate_diagnostics[str(grid)]={}
        for arm in eval_arms:
            seen=set(); local=[]; local_fp=[]; detection_signature={}
            class Capture(CommonMaskGridValidator):
                def update_metrics(self,preds,batch):
                    for si,p in enumerate(preds):
                        path=str(Path(batch['im_file'][si]).resolve())
                        if path not in paths or path in seen: raise RuntimeError('Unexpected validation image')
                        seen.add(path)
                        image=str(Path(path).relative_to(data.parent))
                        g=self._prepare_batch(si,batch)
                        gt=g['cls'].detach().cpu().numpy().reshape(-1).astype(int)
                        gb=g['bboxes'].detach().cpu().numpy()
                        gm=g['masks'].detach().cpu().numpy().astype(bool)
                        sig=hashlib.sha256(gt.tobytes()+gb.tobytes()+gm.tobytes()).hexdigest()
                        if arm==cfg['arms'][0]: truth_grid[image]=sig
                        else: assert truth_grid[image]==sig, 'GT changed between arms'
                        pred=p['cls'].detach().cpu().numpy().reshape(-1).astype(int)
                        scores=p['conf'].detach().cpu().numpy().reshape(-1)
                        pb=p['bboxes'].detach().cpu().numpy()
                        if arm in (FRECSA,GATE_OFF):
                            detection_signature[image]=hashlib.sha256(pred.tobytes()+scores.tobytes()+pb.tobytes()).hexdigest()
                        overlaps=box_iou(g['bboxes'],p['bboxes']).detach().cpu().numpy()
                        # Only copy masks for selected pairs, not entire validation tensor collection.
                        cache={}
                        for conf,threshold in itertools.product(CONF,BOX):
                            pairs=match(overlaps,scores,conf,threshold)
                            used=set(pairs.values())
                            local_fp.append({'grid':grid,'arm':arm,'image':image,'conf_threshold':conf,'box_threshold':threshold,'unmatched_predictions':int(sum(scores>=conf)-len(used)),'predictions':int(sum(scores>=conf))})
                            for i,c in enumerate(gt):
                                j=pairs.get(i)
                                row={'grid':grid,'arm':arm,'image':image,'gt_index':i,'class_id':int(c),'class_name':names[c],'primary18':int(c) not in REUSED_OBJECT_CLASSES,'conf_threshold':conf,'box_threshold':threshold,'matched':j is not None,'pred_class':None,'pred_conf':None,'box_iou':0.,'mask_iou':0.,'boundary_band_iou':0.,'correct_class':False}
                                if j is not None:
                                    if (i,j) not in cache:
                                        pm=p['masks'][j].detach().cpu().numpy().astype(bool)
                                        assert pm.shape==gm[i].shape, 'Not a common mask raster'
                                        cache[i,j]=(iou(gm[i],pm),iou(boundary_band(gm[i]),boundary_band(pm)))
                                    mi,bi=cache[i,j]
                                    row.update(pred_class=int(pred[j]),pred_conf=float(scores[j]),box_iou=float(overlaps[i,j]),mask_iou=mi,boundary_band_iou=bi,correct_class=bool(c==pred[j]))
                                local.append(row)
                    return super().update_metrics(preds,batch)
            print('INFERENCE ONLY',grid,arm,flush=True)
            physical_arm=FRECSA if arm==GATE_OFF else arm
            model=YOLO(cfg['weights'][physical_arm],task='segment')
            assert getattr(model.model,'frequency_arm','RGB')==physical_arm
            if physical_arm==FRECSA:
                gate=model.model.model[-1].proto.mix
                assert gate.numel()==1 and torch.isfinite(gate).all()
                alpha=float(gate.detach().float().cpu().item())
                gate_diagnostics[str(grid)][arm]={'trained_alpha':alpha,'trained_tanh_alpha':math.tanh(alpha),'effective_alpha':0. if arm==GATE_OFF else alpha}
                if arm==GATE_OFF:
                    with torch.no_grad(): gate.zero_()
                    assert float(gate.detach().cpu())==0.
            with TemporaryDirectory(prefix='auliya-complementarity-') as tmp:
                v=model.val(validator=Capture,data=str(data),split='val',imgsz=640,batch=16 if grid==4 else 4,workers=0,device='0',mask_ratio=grid,conf=.001,iou=.7,max_det=300,plots=False,save_json=False,save_txt=False,project=tmp,name=arm)
                metric=_metrics(v)
            assert seen==paths
            if arm in (FRECSA,GATE_OFF): detection_signatures[arm]=detection_signature
            expected=cfg['historical'].get(str(grid),{}).get(arm,{})
            drift={k:100*(metric[k]-val) for k,val in expected.items()}
            metrics[str(grid)][arm]={'metrics':metric,'historical_drift_pp':drift,'reproduced_within_0_1pp':all(abs(x)<=.1 for x in drift.values()) if drift else None}
            rows.extend(local);fps.extend(local_fp)
            pd.DataFrame(rows).to_csv(out/'instance_predictions_partial.csv',index=False)
            (out/'endpoints_partial.json').write_text(json.dumps(metrics,indent=2))
            del model,v;gc.collect();torch.cuda.empty_cache()
        gd=gate_diagnostics[str(grid)]
        gd['postprocessed_box_class_conf_exact_images']=sum(detection_signatures[FRECSA][p]==detection_signatures[GATE_OFF][p] for p in detection_signatures[FRECSA])
        gd['images']=len(paths)
        active=metrics[str(grid)][FRECSA]['metrics']; off=metrics[str(grid)][GATE_OFF]['metrics']
        gd['active_minus_off_pp']={k:100*(v-off[k]) for k,v in active.items() if isinstance(v,(float,int))}
        gd['active_minus_off_mask_ap_per_class_pp']={k:100*(v-off['mask_ap_per_class'][k]) for k,v in active['mask_ap_per_class'].items()}
    df=pd.DataFrame(rows)
    df.to_csv(out/'instance_predictions.csv',index=False)
    pd.DataFrame(fps).to_csv(out/'unmatched_predictions.csv',index=False)
    # All 302 eligible GTs, unmatched are failures; matched-only results are separate.
    summaries=[]; pairs=[]; subsets=[]; per_class=[]; routes=[]; gate_instances=[]
    for (grid,conf,box),d in df[df.primary18].groupby(['grid','conf_threshold','box_threshold']):
        keys=['image','gt_index','class_id','class_name']
        assert not d.duplicated(keys+['arm']).any()
        y=d.pivot(index=keys,columns='arm',values='correct_class').reindex(columns=eval_arms)
        assert len(y)==302 and not y.isna().any().any()
        y=y.astype(bool)
        matched=d.pivot(index=keys,columns='arm',values='matched').reindex(columns=y.columns).astype(bool)
        mi=d.pivot(index=keys,columns='arm',values='mask_iou').reindex(columns=y.columns)
        boundary=d.pivot(index=keys,columns='arm',values='boundary_band_iou').reindex(columns=y.columns)
        for arm in y:
            summaries.append({'grid':int(grid),'conf':conf,'box':box,'arm':arm,'eligible':len(y),'matched':int(matched[arm].sum()),'semantic_correct':int(y[arm].sum()),'class_correct_given_match':float(y[arm].sum()/max(1,matched[arm].sum())),'mean_mask_iou_all_gt':float(mi[arm].mean()),'mean_boundary_band_iou_all_gt':float(boundary[arm].mean())})
        for a,b in itertools.combinations(y.columns,2):
            common=matched[a]&matched[b]
            for scope,k in [('all_gt',np.ones(len(y),bool)),('common_matched',common)]:
                A=y.loc[k,a]; B=y.loc[k,b]
                pairs.append({'grid':int(grid),'conf':conf,'box':box,'scope':scope,'a':a,'b':b,'n':len(A),'both_correct':int((A&B).sum()),'rescue_b':int((~A&B).sum()),'damage_b':int((A&~B).sum()),'both_wrong':int((~A&~B).sum()),'semantic_oracle_correct':int((A|B).sum())})
        for idx in y.index:
            gate_instances.append({'grid':int(grid),'conf':conf,'box':box,'image':idx[0],'gt_index':idx[1],'class_name':idx[3],'active_correct':bool(y.loc[idx,FRECSA]),'off_correct':bool(y.loc[idx,GATE_OFF]),'active_matched':bool(matched.loc[idx,FRECSA]),'off_matched':bool(matched.loc[idx,GATE_OFF]),'active_mask_iou':float(mi.loc[idx,FRECSA]),'off_mask_iou':float(mi.loc[idx,GATE_OFF]),'active_minus_off_mask_iou':float(mi.loc[idx,FRECSA]-mi.loc[idx,GATE_OFF]),'active_minus_off_boundary_band_iou':float(boundary.loc[idx,FRECSA]-boundary.loc[idx,GATE_OFF])})
        # Gate-off is a within-checkpoint diagnostic, never an eighth oracle donor.
        y=y[cfg['arms']]; matched=matched[cfg['arms']]; mi=mi[cfg['arms']]; boundary=boundary[cfg['arms']]
        for k in range(1,len(y.columns)+1):
            for ss in itertools.combinations(y.columns,k):
                sem=y[list(ss)].any(axis=1); geom=mi[list(ss)].max(axis=1)
                rec={'grid':int(grid),'conf':conf,'box':box,'models':'+'.join(ss),'n_models':k,'n':len(y),'semantic_oracle_correct':int(sem.sum()),'macro_semantic_oracle':float(sem.groupby(level='class_name').mean().mean()),'mean_geometric_oracle_iou':float(geom.mean()),'mean_boundary_band_oracle_iou':float(boundary[list(ss)].max(axis=1).mean())}
                for t in MASK:
                    rec[f'joint_oracle_{t}']=int((y[list(ss)] & (mi[list(ss)]>=t)).any(axis=1).sum())
                    rec[f'hybrid_oracle_{t}']=int((sem&(geom>=t)).sum())
                subsets.append(rec)
                if conf==.25 and box==.50:
                    for c, s in sem.groupby(level='class_name'):
                        per_class.append({'grid':int(grid),'models':'+'.join(ss),'class':c,'n':len(s),'semantic_oracle_correct':int(s.sum()),'rgb_correct':int(y.loc[s.index,'RGB'].sum()),'mean_geometric_oracle_iou':float(geom.loc[s.index].mean())})
        for idx in y.index:
            routes.append({'grid':int(grid),'conf':conf,'box':box,'image':idx[0],'gt_index':idx[1],'class_name':idx[3],'semantic_correct_arms':'+'.join(y.columns[y.loc[idx]].tolist()),'matched_arms':'+'.join(matched.columns[matched.loc[idx]].tolist()),'best_mask_arm':mi.loc[idx].idxmax() if matched.loc[idx].any() else '', 'best_mask_iou':float(mi.loc[idx].max())})
    for name,records in [('arm_summary',summaries),('pairwise_rescue_damage',pairs),('subset_oracles',subsets),('per_class_oracles',per_class),('instance_oracle_routes',routes),('frecsa_gate_instances',gate_instances)]:
        pd.DataFrame(records).to_csv(out/(name+'.csv'),index=False)
    report={'protocol':'auliya-fold-a-complementarity-inference-v2','runtime':runtime,'training_executed':False,'test_images_accessed':False,'evaluation_split':'val','images':len(paths),'checkpoint_sha256':{a:cfg['sha'][a] for a in cfg['arms']},'endpoints':metrics,'gate_diagnostics':gate_diagnostics,'oracle_model_count':len(cfg['arms']),'oracle_subsets_per_grid_threshold':2**len(cfg['arms'])-1,'note':'GT-dependent oracles are diagnostic, not deployable AP. Boundary band IoU is exploratory. Historical drift recorded, not silently ignored.'}
    (out/'frecsa_gate_diagnostics.json').write_text(json.dumps(gate_diagnostics,indent=2))
    (out/'audit_report.json').write_text(json.dumps(report,indent=2))
    print(pd.DataFrame(summaries).query('conf == .25 and box == .50').to_string(index=False))
    print('COMPLETE:',out)

if __name__=='__main__':
    run(json.loads(Path(sys.argv[1]).read_text()))
