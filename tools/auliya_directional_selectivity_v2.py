"""Directional frequency selectivity v2. Frozen validation-only; no GT-driven transforms."""
import gc, hashlib, json, sys
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
import torch
import ultralytics
from ultralytics import YOLO
from ultralytics.utils.metrics import box_iou
from coffee_detector.auliya_mask2 import CommonMaskGridValidator
from coffee_detector.experiments.prepare_auliya_official_fold import validate_official_fold
from coffee_detector.analysis.auliya_robusta_preflight import REUSED_OBJECT_CLASSES, _sha256
from coffee_detector.experiments.compare_auliya_mask2 import _metrics
from complementarity_audit import match, iou

from controlled_cue_v1 import attenuate as legacy_attenuate
import math
import torch.nn.functional as F
from scipy.stats import false_discovery_control

ARMS = ['RGB','HAAR','AF2','HAAR_MASK2']
BANDS = ('mid','high')
DIRECTIONS = ('deg0','deg45','deg90','deg135')
KINDS = DIRECTIONS+('diag','diag_amp','iso','phase')
# Legacy exact replication, then one frozen common RMS dose per radial family.
CONDITIONS=[('identity',0.)]+[(c,d) for d in (.5,1.) for c in ('legacy_diag','legacy_noise')]+[(b+'_'+c,1.) for b in BANDS for c in KINDS]
KEY=['image','gt_index','class_id']
EPS=1e-10

def rms(x):
    return float(x.square().mean().sqrt())

def fields(x,band,key):
    y=(x*x.new_tensor([.299,.587,.114])[:,None,None]).sum(0)
    h,w=y.shape
    # Pad only a border rather than reflecting the entire image: preserve axial distinction.
    pad=min(48,h-1,w-1)
    assert pad>0
    ext=F.pad(y[None,None],(pad,pad,pad,pad),mode='reflect')[0,0]
    a,b=ext.shape
    f=torch.fft.fft2(ext)
    fy=torch.fft.fftfreq(a,device=x.device)[:,None]
    fx=torch.fft.fftfreq(b,device=x.device)[None,:]
    r=(fx.square()+fy.square()).sqrt()
    theta=torch.atan2(fy,fx)
    lp1=torch.exp(-.5*(r/.06).square())
    lp2=torch.exp(-.5*(r/.18).square())
    radial=lp2-lp1 if band=='mid' else 1-lp2
    iy=(-torch.arange(a,device=x.device))%a
    ix=(-torch.arange(b,device=x.device))%b
    def even(m):
        return .5*(m+m[iy][:,ix])
    def crop(spec):
        return torch.fft.ifft2(spec).real[pad:pad+h,pad:pad+w]
    masks={k:even(radial*torch.cos(theta-math.radians(t)).pow(8)) for k,t in zip(DIRECTIONS,(0,45,90,135))}
    masks['diag']=masks['deg45']+masks['deg135']
    masks['iso']=even(radial)
    out={k:crop(f*m) for k,m in masks.items()}
    # Phase-randomized control: same padded spectral amplitude as diagonal field before gamut limiting.
    g=torch.Generator(device='cpu')
    g.manual_seed(int(hashlib.sha256((key+'|'+band).encode()).hexdigest()[:15],16))
    noise=torch.randn((a,b),generator=g,dtype=torch.float32).to(x.device)
    nf=torch.fft.fft2(noise)
    phase=nf/nf.abs().clamp_min(EPS)
    out['phase']=crop((f*masks['diag']).abs()*phase)
    return out

def bounded(raw,headroom):
    # Symmetric RGB headroom: same achromatic perturbation for +/-; no clipping.
    raw=raw-raw.mean()
    scale=rms(raw)
    if scale<EPS:return torch.zeros_like(raw)
    r=raw*(.02/scale)
    v=headroom*torch.tanh(r/headroom.clamp_min(EPS))
    # Balance positive and negative sums, preserving support and bound; remove DC.
    pos=v.clamp_min(0); neg=(-v).clamp_min(0)
    p=pos.sum(); n=neg.sum()
    if min(float(p),float(n))<EPS:return torch.zeros_like(v)
    return pos*torch.minimum(p,n)/p-neg*torch.minimum(p,n)/n

def attenuate(x,cue,dose,key):
    if cue=='identity':
        return x,dict(target_rms=0.,actual_rms=0.,alpha=0.,clipped_fraction=0.,alignment=1.,delta_mean=0.,raw_rms=0.,bounded_rms=0.)
    if cue.startswith('legacy_'):
        z,rec=legacy_attenuate(x,{'legacy_diag':'diagonal_freq','legacy_noise':'noise'}[cue],dose,key)
        return z,dict(**rec,alignment=None,delta_mean=float((z-x).mean()),raw_rms=None,bounded_rms=None)
    band,kind=cue.split('_',1)
    raw=fields(x,band,key)
    headroom=torch.minimum(x,1-x).amin(0).clamp_min(0)*.999
    bank={k:bounded(v,headroom) for k,v in raw.items()}
    target=min(.005,.8*min(rms(v) for v in bank.values()))*dose
    name='diag' if kind=='diag_amp' else kind
    v=bank[name]; energy=rms(v); r=raw[name]-raw[name].mean()
    alpha=target/energy if energy>EPS else 0.
    assert 0<=alpha<=.80001
    delta=v*alpha*(1 if kind in ('diag_amp','phase') else -1)
    z=x+delta[None]
    clip=float(((z<0)|(z>1)).float().mean())
    assert clip==0., (cue,clip)
    alignment=float((r*v).mean())/max(EPS,rms(r)*energy)
    return z,dict(target_rms=target,actual_rms=rms(z-x),alpha=alpha,clipped_fraction=clip,
                  alignment=alignment,delta_mean=float((z-x).mean()),raw_rms=rms(r),bounded_rms=energy)

def content_crop(batch,i):
    h,w=batch['img'].shape[-2:]
    (rh,rw),(px,py)=batch['ratio_pad'][i]
    oh,ow=batch['ori_shape'][i]
    x,y=int(px),int(py); ch,cw=round(oh*rh),round(ow*rw)
    assert x>=0 and y>=0 and ch>0 and cw>0
    assert x+cw<=w and y+ch<=h and abs(w-cw-2*x)<=1 and abs(h-ch-2*y)<=1, (h,w,ch,cw,x,y)
    return slice(y,y+ch),slice(x,x+cw)

def self_test():
    torch.manual_seed(5)
    x=.15+.7*torch.rand(3,64,80)
    for band in BANDS:
        vals={k:attenuate(x,band+'_'+k,1.,'synthetic') for k in KINDS}
        targets=[v[1]['target_rms'] for v in vals.values()]
        assert max(targets)-min(targets)<1e-8 and min(targets)>0
        for z,rec in vals.values():
            assert rec['clipped_fraction']==0 and abs(rec['actual_rms']-rec['target_rms'])<2e-6
            assert abs(rec['delta_mean'])<1e-6 and z.min()>=0 and z.max()<=1
            assert torch.max(torch.abs((z[0]-z[1])-(x[0]-x[1])))<2e-7
        assert torch.max(torch.abs(vals['diag'][0]+vals['diag_amp'][0]-2*x))<2e-7
        assert torch.equal(vals['phase'][0],attenuate(x,band+'_phase',1.,'synthetic')[0])
    yy,xx=torch.meshgrid(torch.arange(96),torch.arange(96),indexing='ij')
    stripe=(.5+.2*torch.cos((xx+yy)*math.pi/3))[None].expand(3,-1,-1)
    r=fields(stripe,'high','stripes')
    assert rms(r['deg45'])>2*rms(r['deg135'])
    sat=torch.zeros(3,32,32);sat[:,8:24,8:24]=1
    z,rec=attenuate(sat,'high_diag',1.,'sat')
    assert torch.equal(z,sat) and rec['clipped_fraction']==0
    assert torch.equal(attenuate(x,'identity',0.,'x')[0],x)
    print('Synthetic directional, polarity, gamut, RMS and determinism checks passed',flush=True)

def bootstrap(d, seed=20261215):
    a=d.groupby('image').delta.agg(['sum','count']).to_numpy(float)
    rng=np.random.default_rng(seed); k=len(a)
    if k<2:return [None,None]
    sample=a[rng.integers(0,k,(2000,k))].sum(1)
    return np.quantile(sample[:,0]/sample[:,1],[.025,.975]).tolist()

def paired_test(p,seed=20261215):
    # Monte Carlo paired cluster sign flip, conditional on exchangeability of the two conditions.
    a=p.groupby('image').delta.sum().to_numpy(float)
    if not len(a):return 1.
    observed=abs(a.sum())
    rng=np.random.default_rng(seed)
    perm=np.abs((rng.integers(0,2,(9999,len(a)),dtype=np.int8)*2-1)@a)
    return float((1+np.count_nonzero(perm>=observed-1e-12))/10000)

def summarize(df,out):
    records=[]; contrasts=[]
    for arm,g in df[df.primary18].groupby('arm'):
        def condition(c,d):
            return g[(g.cue==c)&(g.dose==d)]
        base=condition('identity',0.)
        assert len(base)==302
        scopes={'all':lambda s:s,'local_defect':lambda s:s[s.class_id.isin([0,1,2])],
                'husk_size':lambda s:s[s.class_id.isin([12,13,14,15,16,17])],
                'unique_class_in_image':lambda s:s[~s.same_class_in_image]}
        for cue,dose in CONDITIONS:
            p=condition(cue,dose).merge(base[KEY+['correct_class','matched','mask_iou','box_iou']],on=KEY,validate='one_to_one',suffixes=('','_base'))
            assert len(p)==302
            for scope,fn in scopes.items():
                s=fn(p).copy();s['delta']=s.correct_class.astype(int)-s.correct_class_base.astype(int)
                common=s.matched&s.matched_base
                lo,hi=bootstrap(s)
                records.append(dict(arm=arm,cue=cue,dose=dose,scope=scope,n=len(s),images=s.image.nunique(),baseline_correct=int(s.correct_class_base.sum()),correct=int(s.correct_class.sum()),rescue=int((s.delta==1).sum()),damage=int((s.delta==-1).sum()),delta_correct=float(s.delta.mean()),ci_lo=lo,ci_hi=hi,wrong_class=int((s.matched&~s.correct_class).sum()),unmatched=int((~s.matched).sum()),common_matched=int(common.sum()),delta_mask_iou_common=float((s.loc[common,'mask_iou']-s.loc[common,'mask_iou_base']).mean()),delta_box_iou_common=float((s.loc[common,'box_iou']-s.loc[common,'box_iou_base']).mean())))
        def contrast(c,d,control,cd,family):
            p=condition(c,d).merge(condition(control,cd)[KEY+['correct_class']],on=KEY,validate='one_to_one',suffixes=('','_control'))
            assert len(p)==302
            for scope in ('all','local_defect'):
                v=scopes[scope](p).copy()
                v['delta']=v.correct_class.astype(int)-v.correct_class_control.astype(int)
                lo,hi=bootstrap(v)
                contrasts.append(dict(arm=arm,cue=c,dose=d,control=control,control_dose=cd,family=family,scope=scope,n=len(v),images=v.image.nunique(),delta=float(v.delta.mean()),ci_lo=lo,ci_hi=hi,p=paired_test(v),rescue=int((v.delta==1).sum()),damage=int((v.delta==-1).sum())))
        for d in (.5,1.):
            contrast('legacy_diag',d,'legacy_noise',d,'legacy')
        for band in BANDS:
            b=band+'_'
            for ctrl in ('iso','phase','diag_amp'):
                contrast(b+'diag',1.,b+ctrl,1.,'primary')
            for k in DIRECTIONS:
                contrast(b+k,1.,b+'iso',1.,'secondary')
            for k in KINDS:
                contrast(b+k,1.,'identity',0.,'secondary')
    pd.DataFrame(records).to_csv(out/'intervention_summary.csv',index=False)
    t=pd.DataFrame(contrasts)
    for family,g in t.groupby('family'):
        t.loc[g.index,'q_bh']=false_discovery_control(g.p.to_numpy(),method='bh')
    t.sort_values(['family','q_bh','p']).to_csv(out/'directional_contrasts.csv',index=False)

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
    prior=json.loads(Path(cfg['v1_gt']).read_text())
    prior_rows=pd.read_csv(cfg['v1_instances'])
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
                        assert prior[image]==sig, 'GT fingerprint differs from v1'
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
            if cue.startswith('legacy_') and arm in ('RGB','HAAR'):
                prev=prior_rows[(prior_rows.arm==arm)&(prior_rows.cue=={'legacy_diag':'diagonal_freq','legacy_noise':'noise'}[cue])&(prior_rows.dose==dose)]
                check=pd.DataFrame(local).merge(prev[KEY+['correct_class','pred_class','matched']],on=KEY,validate='one_to_one',suffixes=('','_v1'))
                assert len(check)==376
                replications.append(dict(arm=arm,cue=cue,dose=dose,correctness_drift=int((check.correct_class!=check.correct_class_v1).sum()),pred_class_drift=int((check.pred_class.fillna(-1)!=check.pred_class_v1.fillna(-1)).sum()),matched_drift=int((check.matched!=check.matched_v1).sum())))
                pd.DataFrame(replications).to_csv(out/'legacy_replication.csv',index=False)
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
    (out/'intervention_report.json').write_text(json.dumps(dict(protocol='auliya-directional-selectivity-v2',arms=cfg['arms'],conditions=CONDITIONS,images=119,gt18=302,grid=2,conf=.25,box=.5,checkpoint_sha256={a:cfg['sha'][a] for a in cfg['arms']},training_executed=False,test_images_accessed=False,torch=str(torch.__version__),ultralytics=ultralytics.__version__,gpu=torch.cuda.get_device_name(0),note='Exploratory input sensitivity, not causal attribution of naturally occurring error; no class margin from postprocessed top-1 scores; no GT-driven transform. Pointwise image-cluster bootstrap CIs; cluster sign-flip p and BH by frozen contrast family; same validation fold, no independent confirmation.'),indent=2))
    print('COMPLETE',out)

if __name__=='__main__':
    if sys.argv[1:]==['--self-test']: self_test()
    else: run(json.loads(Path(sys.argv[1]).read_text()),Path(sys.argv[2]))
