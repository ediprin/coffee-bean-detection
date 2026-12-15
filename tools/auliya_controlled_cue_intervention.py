"""Frozen validation-only RGB/HAAR cue attenuation, v1. No training or GT-driven transforms."""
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

CUES = ('chroma','low','high','horizontal_freq','vertical_freq','diagonal_freq','noise')
DOSES = (0.5,1.0)
CONDITIONS = [('identity',0.)]+[(c,d) for d in DOSES for c in CUES]
KEY=['image','gt_index','class_id']
EPS=1e-10

def rms(x):
    return float(x.square().mean().sqrt())

def components(x):
    # RGB in [0,1], shape CHW. Reflect by mirroring to reduce periodic edge discontinuity.
    y=(x*x.new_tensor([.299,.587,.114])[:,None,None]).sum(0)
    h,w=y.shape
    ext=torch.cat((y,y.flip((0,))),0)
    ext=torch.cat((ext,ext.flip((1,))),1)
    f=torch.fft.rfft2(ext)
    fy=torch.fft.fftfreq(2*h,device=x.device)[:,None]
    fx=torch.fft.rfftfreq(2*w,device=x.device)[None,:]
    r=(fx.square()+fy.square()).sqrt()
    # Smooth complementary bands with transition centred at 1/8 cycles/pixel, DC preserved.
    high=1-torch.exp(-0.5*(r/.125).square())
    low=1-high
    low[0,0]=0
    ang=torch.atan2(fy,fx)
    horizontal=ang.cos().square().square()
    vertical=ang.sin().square().square()
    diagonal=ang.mul(2).sin().square()
    def field(mask):
        v=torch.fft.irfft2(f*mask,s=ext.shape)[:h,:w]
        return v[None].expand_as(x)
    return dict(chroma=x-y[None],low=field(low),high=field(high),
                horizontal_freq=field(high*horizontal),vertical_freq=field(high*vertical),
                diagonal_freq=field(high*diagonal))

def attenuate(x,cue,dose,key):
    if cue=='identity':
        return x,dict(target_rms=0.,actual_rms=0.,alpha=0.,clipped_fraction=0.)
    comp=components(x)
    # Per-image common dose limited by weakest fully attenuated cue after clipping.
    # Every cue, including matched-noise control, uses the same target RMS.
    attainable=min(rms(x-(x-v).clamp(0,1)) for v in comp.values())
    target=min(0.03,0.8*attainable)*dose
    if target<EPS:
        return x,dict(target_rms=target,actual_rms=0.,alpha=0.,clipped_fraction=0.)
    if cue=='noise':
        g=torch.Generator(device='cpu')
        g.manual_seed(int(hashlib.sha256(key.encode()).hexdigest()[:15],16))
        v=torch.randn((1,*x.shape[-2:]),generator=g,dtype=torch.float32).to(x.device).expand_as(x)
        # Achromatic noise, no label or model dependence.
        upper=1.
    else:
        v=comp[cue]; upper=1.
    lo,hi=0.,upper
    assert rms(x-(x-hi*v).clamp(0,1))+1e-7>=target
    for _ in range(17):
        a=(lo+hi)/2
        if rms(x-(x-a*v).clamp(0,1))<target: lo=a
        else: hi=a
    a=(lo+hi)/2; raw=x-a*v; z=raw.clamp(0,1)
    return z,dict(target_rms=target,actual_rms=rms(z-x),alpha=a,
                  clipped_fraction=float(((raw<0)|(raw>1)).float().mean()))

def content_crop(batch,i):
    h,w=batch['img'].shape[-2:]
    (rh,rw),(px,py)=batch['ratio_pad'][i]
    oh,ow=batch['ori_shape'][i]
    x,y=int(px),int(py); ch,cw=round(oh*rh),round(ow*rw)
    assert x>=0 and y>=0 and ch>0 and cw>0
    assert x+cw<=w and y+ch<=h and abs(w-cw-2*x)<=1 and abs(h-ch-2*y)<=1, (h,w,ch,cw,x,y)
    return slice(y,y+ch),slice(x,x+cw)

def self_test():
    torch.manual_seed(3)
    x=torch.rand(3,64,96)
    cs=components(x)
    assert set(cs)==set(CUES)-{'noise'}
    for d in DOSES:
        z=[attenuate(x,c,d,'synthetic') for c in CUES]
        assert all(t[0].shape==x.shape and t[0].min()>=0 and t[0].max()<=1 for t in z)
        assert max(abs(t[1]['actual_rms']-t[1]['target_rms']) for t in z)<2e-5
        assert max(t[1]['target_rms'] for t in z)-min(t[1]['target_rms'] for t in z)<1e-8
    assert torch.equal(attenuate(x,'identity',0,'x')[0],x)
    const=torch.ones(3,32,32)*.5
    assert max(rms(v) for v in components(const).values())<1e-6
    # horizontal frequency: variation along x (vertical spatial stripes)
    stripes=(.5+.2*torch.cos(torch.arange(64)*torch.pi/2))[None,None,:].expand(3,64,64)
    c=components(stripes)
    assert rms(c['horizontal_freq'])>10*rms(c['vertical_freq'])
    print('Synthetic checks passed')

def bootstrap(d, seed=20261215):
    a=d.groupby('image').delta.agg(['sum','count']).to_numpy(float)
    rng=np.random.default_rng(seed); k=len(a)
    if k<2:return [None,None]
    sample=a[rng.integers(0,k,(2000,k))].sum(1)
    return np.quantile(sample[:,0]/sample[:,1],[.025,.975]).tolist()

def summarize(df,out):
    records=[]
    for arm,g in df[df.primary18].groupby('arm'):
        base=g[g.cue=='identity'][KEY+['correct_class','matched','mask_iou','box_iou']].rename(columns={c:'base_'+c for c in ['correct_class','matched','mask_iou','box_iou']})
        for (cue,dose),v in g.groupby(['cue','dose']):
            p=v.merge(base,on=KEY,validate='one_to_one')
            assert len(p)==302
            for scope,s in [('all',p),('local_defect',p[p.class_id.isin([0,1,2])]),('husk_size',p[p.class_id.isin([12,13,14,15,16,17])]),('unique_class_in_image',p[~p.same_class_in_image])]:
                s=s.copy(); s['delta']=s.correct_class.astype(int)-s.base_correct_class.astype(int)
                common=s.matched&s.base_matched
                records.append(dict(arm=arm,cue=cue,dose=dose,scope=scope,n=len(s),images=s.image.nunique(),
                    baseline_correct=int(s.base_correct_class.sum()),correct=int(s.correct_class.sum()),
                    rescue=int((s.delta==1).sum()),damage=int((s.delta==-1).sum()),delta_correct=float(s.delta.mean()),
                    ci_lo=bootstrap(s)[0],ci_hi=bootstrap(s)[1],
                    unmatched=int((~s.matched).sum()),wrong_class=int((s.matched&~s.correct_class).sum()),
                    common_matched=int(common.sum()),
                    delta_mask_iou_common=float((s.loc[common,'mask_iou']-s.loc[common,'base_mask_iou']).mean()),
                    delta_box_iou_common=float((s.loc[common,'box_iou']-s.loc[common,'base_box_iou']).mean())))
    pd.DataFrame(records).to_csv(out/'intervention_summary.csv',index=False)
    contrasts=[]
    for (arm,dose),g in df[(df.primary18)&(df.cue!='identity')].groupby(['arm','dose']):
        noise=g[g.cue=='noise'][KEY+['correct_class']].rename(columns={'correct_class':'noise_correct'})
        for cue,v in g[g.cue!='noise'].groupby('cue'):
            p=v.merge(noise,on=KEY,validate='one_to_one')
            p['delta']=p.correct_class.astype(int)-p.noise_correct.astype(int)
            lo,hi=bootstrap(p)
            contrasts.append(dict(arm=arm,dose=dose,cue=cue,n=len(p),delta_vs_noise=float(p.delta.mean()),ci_lo=lo,ci_hi=hi))
    pd.DataFrame(contrasts).to_csv(out/'matched_noise_contrasts.csv',index=False)

def run(cfg,old):
    assert ultralytics.__version__=='8.4.210' and torch.cuda.is_available()
    assert cfg['arms']==['RGB','HAAR'] and cfg['grids']==[2]
    data=validate_official_fold(Path(cfg['data']).resolve())
    assert _sha256(data.parent/'official_fold_contract.json')=='a1bcb6e1c7d2be1266cb29cf18a1a47b4b9d5fd3e92ea52956f60a70639d5c05'
    names=json.loads((data.parent/'official_fold_contract.json').read_text())['names']
    paths={str((data.parent/l).resolve()) for l in (data.parent/'val.txt').read_text().splitlines() if l.strip()}
    assert len(paths)==119
    assert _sha256(old)=='e4384bc433f7a7af11a5175c7d068d9bfd6099933b6c67c91345ed5ea2eda0cf'
    hist=pd.read_csv(old).query('grid == 2 and conf_threshold == .25 and box_threshold == .5')
    out=Path(cfg['output']); rows=[]; stats=[]; fps=[]; metrics=[]; signatures={}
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
            rows.extend(local);stats.extend(st);fps.extend(fp);metrics.append(dict(arm=arm,cue=cue,dose=dose,**metric))
            pd.DataFrame(rows).to_csv(out/'instance_interventions_partial.csv',index=False)
            del v; gc.collect(); torch.cuda.empty_cache()
        del model;gc.collect();torch.cuda.empty_cache()
    df=pd.DataFrame(rows)
    assert len(df)==2*len(CONDITIONS)*376
    df.to_csv(out/'instance_interventions.csv',index=False)
    pd.DataFrame(stats).to_csv(out/'image_distortion.csv',index=False)
    pd.DataFrame(fps).to_csv(out/'unmatched_predictions.csv',index=False)
    pd.DataFrame(metrics).to_csv(out/'metrics.csv',index=False)
    (out/'gt_fingerprints.json').write_text(json.dumps(signatures,indent=2))
    summarize(df,out)
    (out/'intervention_report.json').write_text(json.dumps(dict(protocol='auliya-controlled-cue-intervention-v1',arms=cfg['arms'],conditions=CONDITIONS,images=119,gt18=302,grid=2,conf=.25,box=.5,checkpoint_sha256={a:cfg['sha'][a] for a in cfg['arms']},training_executed=False,test_images_accessed=False,torch=str(torch.__version__),ultralytics=ultralytics.__version__,gpu=torch.cuda.get_device_name(0),note='Exploratory input sensitivity, not causal attribution of naturally occurring error; no class margin from postprocessed top-1 scores; no GT-driven transform. CI pointwise image-cluster bootstrap, not multiplicity-adjusted.'),indent=2))
    print('COMPLETE',out)

if __name__=='__main__':
    if sys.argv[1:]==['--self-test']: self_test()
    else: run(json.loads(Path(sys.argv[1]).read_text()),Path(sys.argv[2]))
