"""Frozen response surface for matched MASK2 heads; selection on validation only."""
from directional_selectivity_v2 import (rms, bounded, content_crop, bootstrap, paired_test,
    attenuate as v2_attenuate)
import gc, hashlib, json, sys, math
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import ultralytics
from scipy.stats import false_discovery_control
from ultralytics import YOLO
from ultralytics.utils.metrics import box_iou
from coffee_detector.auliya_mask2 import CommonMaskGridValidator
from coffee_detector.experiments.prepare_auliya_official_fold import validate_official_fold
from coffee_detector.analysis.auliya_robusta_preflight import REUSED_OBJECT_CLASSES, _sha256
from coffee_detector.experiments.compare_auliya_mask2 import _metrics
from complementarity_audit import match, iou
ARMS=['HAAR_MASK2','RGB_MASK2']
SCALES=(.06,.12,.18,.24)
MIXES=(0.,.5,1.)
DOSES=(.25,.5,.75,1.)
KEY=['image','gt_index','class_id']
EPS=1e-10
LOCAL=[0,1,2]
ANCHORS={'anchor_legacy':('legacy_diag',.5),'anchor_iso':('high_iso',1.),'anchor_diag':('high_diag',1.)}
def label(s,m):return f's{s:.2f}_m{m:.1f}'
GRID={label(s,m):(s,m) for s in SCALES for m in MIXES}
CONDITIONS=[('identity',0.)]+[(k,d) for k,(_,d) in ANCHORS.items()]+[(k,d) for k in GRID for d in DOSES]
# Per-image shared budget cached across all 48 grid conditions and both checkpoints.
BUDGET={}
IMAGE_HASH={}

def spectrum(x):
    y=(x*x.new_tensor([.299,.587,.114])[:,None,None]).sum(0)
    h,w=y.shape; pad=min(48,h-1,w-1)
    assert pad>0
    ext=F.pad(y[None,None],(pad,pad,pad,pad),mode='reflect')[0,0]
    a,b=ext.shape
    f=torch.fft.fft2(ext)
    fy=torch.fft.fftfreq(a,device=x.device)[:,None]
    fx=torch.fft.fftfreq(b,device=x.device)[None,:]
    r=(fx.square()+fy.square()).sqrt()
    theta=torch.atan2(fy,fx)
    diagonal=torch.cos(theta-math.pi/4).pow(8)+torch.cos(theta-3*math.pi/4).pow(8)
    iy=(-torch.arange(a,device=x.device))%a
    ix=(-torch.arange(b,device=x.device))%b
    return f,r,diagonal,iy,ix,pad,h,w

def raw_field(spec,s,m):
    f,r,diagonal,iy,ix,pad,h,w=spec
    # Angular convex blend; m=0 isotropic, m=1 two diagonal lobes.
    mask=(1-torch.exp(-.5*(r/s).square()))*((1-m)+m*diagonal)
    mask=.5*(mask+mask[iy][:,ix])
    return torch.fft.ifft2(f*mask).real[pad:pad+h,pad:pad+w]

def image_key(x,key):
    # Same normalized content tensor, not just same path.
    sig=hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
    assert IMAGE_HASH.setdefault(key,sig)==sig, 'Input content changed across conditions'
    return key,sig

def attenuate(x,cue,dose,key):
    if cue=='identity':
        return x,dict(target_rms=0.,actual_rms=0.,alpha=0.,clipped_fraction=0.,alignment=1.,delta_mean=0.,raw_rms=0.,bounded_rms=0.)
    if cue in ANCHORS:
        c,d=ANCHORS[cue];assert dose==d
        return v2_attenuate(x,c,d,key)
    s,m=GRID[cue]
    spec=spectrum(x)
    headroom=torch.minimum(x,1-x).amin(0).clamp_min(0)*.999
    k=image_key(x,key)
    if k not in BUDGET:
        energies=[rms(bounded(raw_field(spec,a,b),headroom)) for a,b in GRID.values()]
        BUDGET[k]=min(.005,.8*min(energies))
    target=BUDGET[k]*dose
    raw=raw_field(spec,s,m)
    v=bounded(raw,headroom);energy=rms(v)
    alpha=target/energy if energy>EPS else 0.
    assert 0<=alpha<=.8001
    delta=-alpha*v;z=x+delta[None]
    clip=float(((z<0)|(z>1)).float().mean())
    assert clip==0.
    r=raw-raw.mean()
    alignment=float((r*v).mean())/max(EPS,rms(r)*energy)
    return z,dict(target_rms=target,actual_rms=rms(z-x),alpha=alpha,clipped_fraction=clip,alignment=alignment,delta_mean=float((z-x).mean()),raw_rms=rms(r),bounded_rms=energy)

def self_test():
    torch.manual_seed(15)
    x=.15+.7*torch.rand(3,48,64)
    vals={c:attenuate(x,c,1.,'synthetic') for c in GRID}
    targets=[r['target_rms'] for z,r in vals.values()]
    assert min(targets)>0 and max(targets)-min(targets)<1e-9
    for c,(z,r) in vals.items():
        assert z.min()>=0 and z.max()<=1 and abs(r['actual_rms']-r['target_rms'])<2e-6
        assert abs(r['delta_mean'])<1e-6
        assert torch.max(torch.abs((z[0]-z[1])-(x[0]-x[1])))<2e-7
        half,_=attenuate(x,c,.5,'synthetic')
        assert torch.max(torch.abs(half-(x+z)/2))<2e-7
    spec=spectrum(x)
    for s in SCALES:
        assert torch.max(torch.abs(raw_field(spec,s,.5)-(raw_field(spec,s,0.)+raw_field(spec,s,1.))/2))<2e-6
    assert torch.equal(attenuate(x,'identity',0.,'synthetic')[0],x)
    sat=torch.zeros(3,32,32);sat[:,8:24,8:24]=1
    assert torch.equal(attenuate(sat,label(.18,1.),1.,'sat')[0],sat)
    BUDGET.clear(); IMAGE_HASH.clear()
    print('Synthetic response surface checks passed',flush=True)

def summarize(df,out):
    records=[];contrasts=[];per=[]
    met=pd.read_csv(out/'metrics.csv')
    fp=pd.read_csv(out/'unmatched_predictions.csv').groupby(['arm','cue','dose']).unmatched_predictions.sum()
    for arm,g in df[df.primary18].groupby('arm'):
        def condition(c,d):return g[(g.cue==c)&(g.dose==d)]
        base=condition('identity',0.)
        assert len(base)==302
        scopes={'all':lambda s:s,'local_defect':lambda s:s[s.class_id.isin(LOCAL)],
                'husk_size':lambda s:s[s.class_id.isin([12,13,14,15,16,17])],
                'unique_class_in_image':lambda s:s[~s.same_class_in_image]}
        def contrast(c,d,ctrl,cd,family):
            p=condition(c,d).merge(condition(ctrl,cd)[KEY+['correct_class']],on=KEY,validate='one_to_one',suffixes=('','_control'))
            for scope in ('all','local_defect'):
                v=scopes[scope](p).copy();v['delta']=v.correct_class.astype(int)-v.correct_class_control.astype(int)
                lo,hi=bootstrap(v)
                contrasts.append(dict(arm=arm,cue=c,dose=d,control=ctrl,control_dose=cd,family=family,scope=scope,n=len(v),delta=float(v.delta.mean()),ci_lo=lo,ci_hi=hi,p=paired_test(v)))
        for cue,dose in CONDITIONS:
            p=condition(cue,dose).merge(base[KEY+['correct_class','matched','mask_iou','box_iou']],on=KEY,validate='one_to_one',suffixes=('','_base'))
            assert len(p)==302
            for cls,v in p.groupby('class_id'):
                per.append(dict(arm=arm,cue=cue,dose=dose,class_id=int(cls),class_name=v.class_name.iloc[0],n=len(v),correct=int(v.correct_class.sum()),base_correct=int(v.correct_class_base.sum())))
            for scope,fn in scopes.items():
                v=fn(p).copy();v['delta']=v.correct_class.astype(int)-v.correct_class_base.astype(int)
                common=v.matched&v.matched_base;lo,hi=bootstrap(v)
                records.append(dict(arm=arm,cue=cue,dose=dose,scope=scope,n=len(v),correct=int(v.correct_class.sum()),baseline_correct=int(v.correct_class_base.sum()),rescue=int((v.delta==1).sum()),damage=int((v.delta==-1).sum()),delta_correct=float(v.delta.mean()),ci_lo=lo,ci_hi=hi,unmatched=int((~v.matched).sum()),wrong_class=int((v.matched&~v.correct_class).sum()),delta_mask_iou_common=float((v.loc[common,'mask_iou']-v.loc[common,'mask_iou_base']).mean()),delta_box_iou_common=float((v.loc[common,'box_iou']-v.loc[common,'box_iou_base']).mean())))
            if cue in GRID:
                contrast(cue,dose,'identity',0.,'grid_vs_baseline')
                sigma,mix=GRID[cue]
                if mix>0:contrast(cue,dose,label(sigma,0.),dose,'angular_vs_isotropic')
    t=pd.DataFrame(records);t.to_csv(out/'intervention_summary.csv',index=False)
    pc=pd.DataFrame(per);pc.to_csv(out/'per_class_correctness.csv',index=False)
    ct=pd.DataFrame(contrasts)
    for family,g in ct.groupby('family'):
        ct.loc[g.index,'q_bh']=false_discovery_control(g.p.to_numpy(),method='bh')
    ct.to_csv(out/'surface_contrasts.csv',index=False)
    # Frozen descriptive candidate gate: no baseline degradation beyond margins,
    # at least two additional local objects, no local class loses more than one.
    # Only grid candidates enter selection; anchor results reported separately.
    ranking=[]
    for arm in ARMS:
        b=met[(met.arm==arm)&(met.cue=='identity')].iloc[0]
        for cue,dose in CONDITIONS:
            if cue not in GRID:continue
            v=met[(met.arm==arm)&(met.cue==cue)&(met.dose==dose)].iloc[0]
            r=t[(t.arm==arm)&(t.cue==cue)&(t.dose==dose)].set_index('scope')
            local=r.loc['local_defect'];all_=r.loc['all']
            cls=pc[(pc.arm==arm)&(pc.cue==cue)&(pc.dose==dose)&pc.class_id.isin(LOCAL)]
            dm=100*(v.mask_map50_95_18-b.mask_map50_95_18)
            db=100*(v.bottom3_mask_ap50_95_18-b.bottom3_mask_ap50_95_18)
            dw=100*(v.worst_mask_ap50_95_18-b.worst_mask_ap50_95_18)
            dbox=100*(v.box_map50_95_21-b.box_map50_95_21)
            net=int(local.correct-local.baseline_correct);netall=int(all_.correct-all_.baseline_correct)
            minclass=int((cls.correct-cls.base_correct).min())
            deltafp=int(fp.loc[(arm,cue,dose)]-fp.loc[(arm,'identity',0.)])
            sigma,mix=GRID[cue]
            eligible=net>=2 and netall>=0 and minclass>=-1 and dm>=-.25 and db>=-.5 and dw>=-.5 and dbox>=-.5 and deltafp<=3
            ranking.append(dict(arm=arm,cue=cue,dose=dose,sigma=sigma,mix=mix,local_correct=int(local.correct),local_net=net,all_net=netall,min_local_class_net=minclass,delta_mask_pp=dm,delta_bottom3_pp=db,delta_worst_pp=dw,delta_box_pp=dbox,delta_unmatched_predictions=deltafp,eligible=bool(eligible)))
    rank=pd.DataFrame(ranking).sort_values(['arm','eligible','local_net','delta_worst_pp','delta_bottom3_pp','delta_mask_pp','dose','sigma','mix'],ascending=[True,False,False,False,False,False,True,True,True])
    rank.to_csv(out/'candidate_ranking.csv',index=False)
    primary=rank[(rank.arm=='HAAR_MASK2')&rank.eligible]
    shortlist={}
    for typ,sub in [('isotropic',primary[primary.mix==0]),('angular',primary[primary.mix>0])]:
        shortlist[typ]=None if sub.empty else sub.iloc[0].to_dict()
    # Matched angular contrast: same sigma/dose isotropic for selected angular.
    if shortlist['angular']:
        a=shortlist['angular']
        iso=rank[(rank.arm=='HAAR_MASK2')&(rank.sigma==a['sigma'])&(rank.dose==a['dose'])&(rank.mix==0)]
        shortlist['matched_isotropic_for_angular']=iso.iloc[0].to_dict()
    (out/'shortlist.json').write_text(json.dumps(shortlist,indent=2))
    print(json.dumps(shortlist,indent=2),flush=True)

def run(cfg,old):
    assert ultralytics.__version__=='8.4.210' and torch.cuda.is_available()
    assert cfg['arms']==ARMS and cfg['grids']==[2]
    data=validate_official_fold(Path(cfg['data']).resolve())
    assert _sha256(data.parent/'official_fold_contract.json')=='a1bcb6e1c7d2be1266cb29cf18a1a47b4b9d5fd3e92ea52956f60a70639d5c05'
    names=json.loads((data.parent/'official_fold_contract.json').read_text())['names']
    paths={str((data.parent/l).resolve()) for l in (data.parent/'val.txt').read_text().splitlines() if l.strip()}
    assert len(paths)==119
    assert _sha256(old)=='e4384bc433f7a7af11a5175c7d068d9bfd6099933b6c67c91345ed5ea2eda0cf'
    hist=pd.read_csv(old).query('grid == 2 and conf_threshold == .25 and box_threshold == .5')
    out=Path(cfg['output']); rows=[]; stats=[]; fps=[]; metrics=[]; signatures={}
    prior=json.loads(Path(cfg['v2_gt']).read_text())
    prior_rows=pd.read_csv(cfg['v2_instances'])
    replications=[]
    for arm in cfg['arms']:
        assert _sha256(Path(cfg['weights'][arm]))==cfg['sha'][arm]
        model=YOLO(cfg['weights'][arm],task='segment')
        assert getattr(model.model,'frequency_arm','RGB')==arm
        for cue,dose in CONDITIONS:
            seen=set(); local=[]; st=[]; fp=[]
            class Capture(CommonMaskGridValidator):
                def preprocess(self,batch):
                    batch=super().preprocess(batch)
                    for i,path in enumerate(batch['im_file']):
                        path=str(Path(path).resolve()); assert path in paths
                        sy,sx=content_crop(batch,i)
                        original=batch['img'][i,:,sy,sx]
                        x=original.float().clone()
                        # baseline is exactly unchanged; pad outside content never edited.
                        z,record=attenuate(x,cue,dose,str(Path(path).relative_to(data.parent)))
                        if cue!='identity':
                            batch['img'][i,:,sy,sx]=z.to(original.dtype)
                        record['actual_rms_after_cast']=rms(batch['img'][i,:,sy,sx].float()-x)
                        record['delta_mean_after_cast']=float((batch['img'][i,:,sy,sx].float()-x).mean())
                        st.append(dict(arm=arm,cue=cue,dose=dose,image=str(Path(path).relative_to(data.parent)),**record))
                    return batch
                def update_metrics(self,preds,batch):
                    for si,p in enumerate(preds):
                        path=str(Path(batch['im_file'][si]).resolve()); assert path in paths and path not in seen
                        seen.add(path); image=str(Path(path).relative_to(data.parent))
                        g=self._prepare_batch(si,batch)
                        gt=g['cls'].detach().cpu().numpy().reshape(-1).astype(int)
                        gb=g['bboxes'].detach().cpu().numpy(); gm=g['masks'].detach().cpu().numpy().astype(bool)
                        sig=hashlib.sha256(gt.tobytes()+gb.tobytes()+gm.tobytes()).hexdigest()
                        assert prior[image]==sig, 'GT fingerprint differs from v2'
                        if image in signatures: assert signatures[image]==sig
                        else: signatures[image]=sig
                        pred=p['cls'].detach().cpu().numpy().reshape(-1).astype(int)
                        scores=p['conf'].detach().cpu().numpy().reshape(-1)
                        overlaps=box_iou(g['bboxes'],p['bboxes']).detach().cpu().numpy()
                        pairs=match(overlaps,scores,.25,.5)
                        fp.append(dict(arm=arm,cue=cue,dose=dose,image=image,unmatched_predictions=int(sum(scores>=.25)-len(pairs))))
                        for i,c in enumerate(gt):
                            j=pairs.get(i)
                            row=dict(arm=arm,cue=cue,dose=dose,image=image,gt_index=i,class_id=int(c),class_name=names[c],primary18=int(c) not in REUSED_OBJECT_CLASSES,same_class_in_image=int((gt==c).sum())>1,matched=j is not None,correct_class=False,pred_class=None,pred_conf=None,box_iou=0.,mask_iou=0.)
                            if j is not None:
                                pm=p['masks'][j].detach().cpu().numpy().astype(bool); assert pm.shape==gm[i].shape
                                row.update(correct_class=bool(c==pred[j]),pred_class=int(pred[j]),pred_conf=float(scores[j]),box_iou=float(overlaps[i,j]),mask_iou=iou(gm[i],pm))
                            local.append(row)
                    return super().update_metrics(preds,batch)
            print('INFERENCE',arm,cue,dose,flush=True)
            with TemporaryDirectory(prefix='cue-intervention-') as tmp:
                v=model.val(validator=Capture,data=str(data),split='val',imgsz=640,batch=4,workers=0,device='0',mask_ratio=2,conf=.001,iou=.7,max_det=300,plots=False,save_json=False,save_txt=False,project=tmp,name=arm)
                metric=_metrics(v)
            assert seen==paths and len(local)==376 and sum(r['primary18'] for r in local)==302 and len(st)==119
            if cue=='identity':
                z=pd.DataFrame(local).merge(hist[hist.arm==arm][KEY+['correct_class','matched','pred_class']],on=KEY,validate='one_to_one',suffixes=('','_old'))
                assert len(z)==376
                drift=int((z.correct_class!=z.correct_class_old).sum())
                pred_drift=int((z.pred_class.fillna(-1)!=z.pred_class_old.fillna(-1)).sum())
                expected=cfg['historical']['2'][arm]
                metric_drift={k:100*(metric[k]-val) for k,val in expected.items()}
                (out/f'identity_{arm}.json').write_text(json.dumps(dict(correctness_drift=drift,pred_class_drift=pred_drift,metric_drift_pp=metric_drift),indent=2))
                assert drift<=3 and pred_drift<=3 and all(abs(x)<=.1 for x in metric_drift.values()), 'Identity reproduction failed; inspect baseline drift before proceeding.'
            if cue in ANCHORS and arm=='HAAR_MASK2':
                prev_c,prev_d=ANCHORS[cue]
                prev=prior_rows[(prior_rows.arm==arm)&(prior_rows.cue==prev_c)&(prior_rows.dose==prev_d)]
                check=pd.DataFrame(local).merge(prev[KEY+['correct_class','pred_class','matched']],on=KEY,validate='one_to_one',suffixes=('','_v2'))
                assert len(check)==376
                replications.append(dict(arm=arm,cue=cue,dose=dose,correctness_drift=int((check.correct_class!=check.correct_class_v2).sum()),pred_class_drift=int((check.pred_class.fillna(-1)!=check.pred_class_v2.fillna(-1)).sum()),matched_drift=int((check.matched!=check.matched_v2).sum())))
                pd.DataFrame(replications).to_csv(out/'anchor_replication.csv',index=False)
            rows.extend(local);stats.extend(st);fps.extend(fp);metrics.append(dict(arm=arm,cue=cue,dose=dose,**metric))
            pd.DataFrame(rows).to_csv(out/'instance_interventions_partial.csv',index=False)
            pd.DataFrame(stats).to_csv(out/'image_distortion_partial.csv',index=False)
            pd.DataFrame(metrics).to_csv(out/'metrics_partial.csv',index=False)
            del v; gc.collect(); torch.cuda.empty_cache()
        del model;gc.collect();torch.cuda.empty_cache()
    df=pd.DataFrame(rows)
    assert len(df)==len(ARMS)*len(CONDITIONS)*376
    df.to_csv(out/'instance_interventions.csv',index=False)
    pd.DataFrame(stats).to_csv(out/'image_distortion.csv',index=False)
    pd.DataFrame(fps).to_csv(out/'unmatched_predictions.csv',index=False)
    pd.DataFrame(metrics).to_csv(out/'metrics.csv',index=False)
    (out/'gt_fingerprints.json').write_text(json.dumps(signatures,indent=2))
    summarize(df,out)
    (out/'intervention_report.json').write_text(json.dumps(dict(protocol='auliya-frequency-angular-response-surface-v1',arms=cfg['arms'],conditions=CONDITIONS,images=119,gt18=302,grid=2,conf=.25,box=.5,checkpoint_sha256={a:cfg['sha'][a] for a in cfg['arms']},training_executed=False,test_images_accessed=False,torch=str(torch.__version__),ultralytics=ultralytics.__version__,gpu=torch.cuda.get_device_name(0),note='Exploratory input sensitivity, not causal attribution of naturally occurring error; no class margin from postprocessed top-1 scores; no GT-driven transform. Pointwise image-cluster bootstrap CIs; cluster sign-flip p and BH by frozen contrast family; same validation fold; descriptive candidate selection only, no independent confirmation.'),indent=2))
    print('COMPLETE',out)

if __name__=='__main__':
    if sys.argv[1:]==['--self-test']: self_test()
    else: run(json.loads(Path(sys.argv[1]).read_text()),Path(sys.argv[2]))
