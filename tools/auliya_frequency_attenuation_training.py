"""Matched MASK2 training after the frozen frequency/angular response surface.
External preprocessing is mandatory for non-identity arms; a raw best.pt is not the pipeline.
"""
import argparse, gc, hashlib, json, shutil, sys
from copy import copy
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
import torch
import ultralytics
from ultralytics import YOLO
from ultralytics.cfg import get_cfg
from ultralytics.utils.metrics import box_iou
from coffee_detector.auliya_mask2 import HaarMask2Model, CommonMaskGridValidator
from coffee_detector.auliya_rgb_mask2 import RgbMask2Model
from coffee_detector.experiments.run_auliya_official_frequency import SCHEDULE, _ensure_runtime, trainer_for
from coffee_detector.experiments.run_auliya_robusta_frequency import _publish_file, _restore_results, _write_json
from coffee_detector.experiments.prepare_auliya_official_fold import validate_official_fold
from coffee_detector.experiments.compare_auliya_mask2 import _metrics
from coffee_detector.analysis.auliya_robusta_preflight import REUSED_OBJECT_CLASSES, _sha256
from frequency_angular_response_surface import GRID, spectrum, raw_field, bounded, rms, content_crop, attenuate as reference_transform, BUDGET, IMAGE_HASH
from complementarity_audit import match, iou

PROTOCOL='auliya-frequency-attenuation-training-v1'
POLICIES={'NONE':None,'ISO':(.12,0.,.5),'ANG':(.18,.5,.75),'MATCHED_ISO':(.18,0.,.75)}
ARMS={
 'T0_RGB':('RGB','NONE'), 'T1_HAAR':('HAAR','NONE'),
 'T2_RGB_ISO':('RGB','ISO'), 'T3_HAAR_ISO':('HAAR','ISO'),
 'T4_RGB_ANG':('RGB','ANG'), 'T5_HAAR_ANG':('HAAR','ANG'),
 'T6_HAAR_MATCHED_ISO':('HAAR','MATCHED_ISO')}
LOCAL=(0,1,2)
CONTRACT_SHA='a1bcb6e1c7d2be1266cb29cf18a1a47b4b9d5fd3e92ea52956f60a70639d5c05'
OLD_HAAR_SHA='454670887bb0ee7a941d43af92cda3f31279aa384bbbd682a4c71b6de2be1dcb'
EXPECTED={'ISO':(62,.9097294515278217),'ANG':(60,.9080481037391131),'MATCHED_ISO':(61,.9077873962976984)}

def schedule(seed):
    # Same historical training recipe; selection grid stays 4, reporting grid 2.
    return {**SCHEDULE,'mask_ratio':2,'seed':seed,'deterministic':True,'multi_scale':0.0}

@torch.no_grad()
def transform(x,policy):
    """Exact response-surface grid budget; no image/path cache during training.
    x is one normalized float32 RGB content domain. No GT or labels are used.
    """
    if policy=='NONE':return x
    sigma,mix,dose=POLICIES[policy]
    with torch.autocast(device_type=x.device.type,enabled=False):
        x=x.float()
        spec=spectrum(x)
        headroom=torch.minimum(x,1-x).amin(0).clamp_min(0)*.999
        energies=[];chosen=None;energy=None
        for a,b in GRID.values():
            v=bounded(raw_field(spec,a,b),headroom)
            e=rms(v);energies.append(e)
            if (a,b)==(sigma,mix):chosen=v;energy=e
        assert chosen is not None
        target=min(.005,.8*min(energies))*dose
        alpha=target/energy if energy>1e-10 else 0.
        z=x+(-alpha*chosen)[None]
        # Analytically bounded; check nonfinite/out-of-range on each image.
        assert bool(torch.isfinite(z).all() and z.min()>=0 and z.max()<=1)
        return z

@torch.no_grad()
def apply_batch(batch,policy,validation,source=None):
    if policy=='NONE':return batch
    img=batch['img']
    for i in range(len(img)):
        sy,sx=content_crop(batch,i) if validation else (slice(None),slice(None))
        # For AMP validation use the normalized original uint8 image (before half cast).
        # Training canvas already normalized by upstream preprocess_batch.
        x=(source[i,:,sy,sx].to(device=img.device,dtype=torch.float32)/255.) if source is not None else img[i,:,sy,sx].float()
        z=transform(x,policy)
        img[i,:,sy,sx]=z.to(img.dtype)
    return batch

def validator_for(policy,capture=False,allowed=None,expected_gt=None):
    class SurfaceValidator(CommonMaskGridValidator):
        def preprocess(self,batch):
            src=batch['img'] if policy!='NONE' else None
            if src is not None:
                # Clone before upstream possibly replaces or casts tensor.
                assert src.dtype==torch.uint8
                src=src.clone()
            batch=super().preprocess(batch)
            if allowed is not None:
                assert all(str(Path(p).resolve()) in allowed for p in batch['im_file'])
            return apply_batch(batch,policy,True,source=src)
        def update_metrics(self,preds,batch):
            if capture:
                if not hasattr(self,'instance_rows'):self.instance_rows=[];self.gt_signatures={};self.fp_rows=[]
                for si,p in enumerate(preds):
                    path=str(Path(batch['im_file'][si]).resolve())
                    assert path in allowed
                    image=allowed[path]
                    g=self._prepare_batch(si,batch)
                    gt=g['cls'].detach().cpu().numpy().reshape(-1).astype(int)
                    gb=g['bboxes'].detach().cpu().numpy();gm=g['masks'].detach().cpu().numpy().astype(bool)
                    sig=hashlib.sha256(gt.tobytes()+gb.tobytes()+gm.tobytes()).hexdigest()
                    assert image not in self.gt_signatures and expected_gt[image]==sig
                    self.gt_signatures[image]=sig
                    pred=p['cls'].detach().cpu().numpy().reshape(-1).astype(int)
                    scores=p['conf'].detach().cpu().numpy().reshape(-1)
                    overlaps=box_iou(g['bboxes'],p['bboxes']).detach().cpu().numpy()
                    pairs=match(overlaps,scores,.25,.5)
                    self.fp_rows.append(dict(image=image,unmatched_predictions=int(sum(scores>=.25)-len(pairs))))
                    for i,c in enumerate(gt):
                        j=pairs.get(i)
                        row=dict(image=image,gt_index=i,class_id=int(c),class_name=self.names[int(c)],primary18=int(c) not in REUSED_OBJECT_CLASSES,matched=j is not None,correct_class=False,pred_class=None,pred_conf=None,box_iou=0.,mask_iou=0.)
                        if j is not None:
                            pm=p['masks'][j].detach().cpu().numpy().astype(bool)
                            assert pm.shape==gm[i].shape
                            row.update(correct_class=bool(c==pred[j]),pred_class=int(pred[j]),pred_conf=float(scores[j]),box_iou=float(overlaps[i,j]),mask_iou=iou(gm[i],pm))
                        self.instance_rows.append(row)
            return super().update_metrics(preds,batch)
    return SurfaceValidator

def trainer_class(arm,allowed,train_paths):
    frontend,policy=ARMS[arm]
    base=trainer_for('HAAR_MASK2')
    class SurfaceTrainer(base):
        def get_model(self,cfg=None,weights=None,verbose=True):
            cls=HaarMask2Model if frontend=='HAAR' else RgbMask2Model
            model=cls(cfg,nc=self.data['nc'],ch=self.data['channels'],verbose=verbose)
            model=self.set_model_names_for_load(model)
            if weights is not None:model.load(weights)
            model.surface_policy=policy
            model.surface_training_arm=arm
            return model
        def preprocess_batch(self,batch):
            assert all(str(Path(p).resolve()) in train_paths for p in batch['im_file'])
            batch=super().preprocess_batch(batch)
            # Training uses the entire augmented canvas: mosaic/affine do not have
            # one valid original-image rectangle. Val uses the letterbox content.
            return apply_batch(batch,policy,False)
        def get_validator(self):
            args=copy(self.args);args.mask_ratio=4
            return validator_for(policy,allowed=allowed)(self.test_loader,save_dir=self.save_dir,args=args,_callbacks=self.callbacks)
    return SurfaceTrainer

def paths_for(data,role):
    root=data.parent
    return {str((root/l).resolve()):str((root/l).resolve().relative_to(root))
            for l in (root/f'{role}.txt').read_text().splitlines() if l.strip()}

def check_dataset(root):
    data=validate_official_fold(root.resolve())
    assert _sha256(data.parent/'official_fold_contract.json')==CONTRACT_SHA
    train,val=paths_for(data,'train'),paths_for(data,'val')
    assert len(train)==676 and len(val)==119 and not set(train)&set(val)
    return data,train,val

def synthetic(weights,data,seed,device):
    source=YOLO(str(weights),task='segment').model
    names=json.loads((data.parent/'official_fold_contract.json').read_text())['names']
    states={};x=torch.rand(2,3,96,128,device=device)*.7+.15
    for policy,p in POLICIES.items():
        if p is None:continue
        sig,mix,dose=p;cue=f's{sig:.2f}_m{mix:.1f}'
        for i in range(len(x)):
            ref,_=reference_transform(x[i],cue,dose,f'synthetic{i}')
            out=transform(x[i],policy)
            assert torch.equal(out,ref) or torch.max(torch.abs(out-ref))<2e-7
            assert torch.max(torch.abs((out[0]-out[1])-(x[i,0]-x[i,1])))<2e-7
        BUDGET.clear();IMAGE_HASH.clear()
    for arm in ARMS:
        tr=object.__new__(trainer_class(arm,{},{}))
        tr.data={'nc':21,'channels':3,'names':dict(enumerate(names))}
        tr.args=SimpleNamespace(cls_remap=True)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            model=tr.get_model(source.yaml,source,verbose=False)
        state=model.state_dict()
        if not states:states={k:v.detach().clone() for k,v in state.items()}
        assert state.keys()==states.keys() and all(torch.equal(v,states[k]) for k,v in state.items())
        # Synthetic real segmentation loss and gradient, no optimizer step.
        model=model.to(device);model.args=get_cfg(overrides={'task':'segment','mask_ratio':2})
        model.train()
        masks=torch.zeros((2,48,64),dtype=torch.uint8,device=device);masks[:,12:36,16:48]=1
        batch={'img':x.clone(),'batch_idx':torch.tensor([0,1],device=device),'cls':torch.tensor([[0.],[1.]],device=device),
               'bboxes':torch.tensor([[.5,.5,.5,.5],[.5,.5,.5,.5]],device=device),'masks':masks,'sem_masks':masks.clone()}
        batch=apply_batch(batch,ARMS[arm][1],False)
        loss,_=model(batch);assert torch.isfinite(loss).all()
        loss.sum().backward();grad=model.model[-1].proto.detail.weight.grad
        assert grad is not None and torch.isfinite(grad).all() and torch.count_nonzero(grad)
        del model,loss,grad;gc.collect();torch.cuda.empty_cache()
    print('PASS: seven identical initial state dicts, exact shortlisted transforms, finite loss and MASK2 gradients',flush=True)

def evaluate(checkpoint,policy,data,val,gt,device,folder,grid,capture):
    # Instantiate explicitly so per-instance capture is accessible after evaluation.
    folder.mkdir(parents=True,exist_ok=True)
    model=YOLO(str(checkpoint),task='segment')
    vclass=validator_for(policy,capture=capture,allowed=val,expected_gt=gt)
    holder=[]
    class Capture(vclass):
        def __init__(self,*a,**kw):
            super().__init__(*a,**kw);holder.append(self)
    metrics=model.val(validator=Capture,data=str(data),split='val',imgsz=640,
        mask_ratio=grid,batch=4 if grid==2 else SCHEDULE['batch'],workers=0,device=device,
        half=False,conf=.001,iou=.7,max_det=300,plots=False,save_txt=False,save_json=False,project=str(folder),name=f'grid{grid}')
    value=_metrics(metrics)
    if capture:
        v=holder[-1]
        df=pd.DataFrame(v.instance_rows);primary=df[df.primary18];local=primary[primary.class_id.isin(LOCAL)]
        assert len(df)==376 and len(primary)==302 and len(local)==70 and v.gt_signatures==gt
        value.update(correct_all=int(primary.correct_class.sum()),correct_local=int(local.correct_class.sum()),
            local_class_correct={str(int(c)):int(g.correct_class.sum()) for c,g in local.groupby('class_id')},
            unmatched_predictions=int(sum(x['unmatched_predictions'] for x in v.fp_rows)))
        df.to_csv(folder/'instances_grid2.csv',index=False)
        pd.DataFrame(v.fp_rows).to_csv(folder/'unmatched_grid2.csv',index=False)
    del model;gc.collect();torch.cuda.empty_cache()
    return value

def bridge(old,data,val,gt,device,output,source_sha):
    assert _sha256(old)==OLD_HAAR_SHA
    results={}
    for policy,(expected_n,expected_ap) in EXPECTED.items():
        m=evaluate(old,policy,data,val,gt,device,output/policy,2,True)
        assert m['correct_local']==expected_n and abs(m['mask_map50_95_18']-expected_ap)<=.001, (policy,m['correct_local'],m['mask_map50_95_18'])
        results[policy]=m
    _write_json(output/'bridge_report.json',dict(protocol=PROTOCOL,training_executed=False,test_images_accessed=False,source_sha=source_sha,development_sha256=CONTRACT_SHA,checkpoint_sha256=_sha256(old),torch=str(torch.__version__),gpu=torch.cuda.get_device_name(int(device)),ultralytics=ultralytics.__version__,metrics=results))
    print('PASS: three shortlisted conditions reproduced on frozen HAAR_MASK2',flush=True)

def train_arm(arm,seed,data,train,val,gt,weights,device,output,work,source_sha):
    frontend,policy=ARMS[arm];sched=schedule(seed)
    folder=output/f'seed_{seed}'/arm
    folder.mkdir(parents=True,exist_ok=True);(folder/'weights').mkdir(exist_ok=True)
    last,best=(folder/'weights'/f'{k}.pt' for k in ('last','best'))
    marker,progress,result=(folder/n for n in ('run_contract.json','progress.json','validation_result.json'))
    contract=dict(protocol=PROTOCOL,arm=arm,frontend=frontend,policy=policy,parameters=POLICIES[policy],seed=seed,
        schedule=sched,pretrained_sha256=_sha256(weights),development_sha256=CONTRACT_SHA,
        source_sha=source_sha,ultralytics=ultralytics.__version__,torch=str(torch.__version__),gpu=torch.cuda.get_device_name(int(device)),
        train_domain='full_augmented_canvas',validation_domain='letterbox_content',external_preprocessing_required=policy!='NONE')
    # JSON round trip converts parameter tuples to lists for resume comparison.
    contract=json.loads(json.dumps(contract))
    lock=folder/'.active_run'
    with lock.open('x') as f:f.write('Only one active session per arm/seed. Remove only after confirming no running process.\n')
    try:
        if marker.exists():assert json.loads(marker.read_text())==contract,'Run contract changed'
        else:
            assert not any(p.exists() for p in (last,best,progress,result))
            _write_json(marker,contract)
        if result.exists():
            r=json.loads(result.read_text())
            assert r['run_contract']==contract and r['checkpoint_sha256']==_sha256(best)
            print('Already complete',folder,flush=True);return r
        local=work/'runs'/f'seed_{seed}'/arm
        local_last,local_best=(local/'weights'/f'{k}.pt' for k in ('last','best'))
        local_last.parent.mkdir(parents=True,exist_ok=True)
        state=json.loads(progress.read_text()) if progress.exists() else {}
        assert last.exists()==bool(state) and best.exists()==bool(state),'Incomplete checkpoint publication'
        if state:
            for src,dst in ((last,local_last),(best,local_best)):
                assert _sha256(src)==state[f'{src.stem}_sha256']
                shutil.copyfile(src,dst)
            model=YOLO(str(local_last),task='segment')
            ck=model.ckpt
            assert getattr(model.model,'surface_training_arm',None)==arm and getattr(model.model,'surface_policy',None)==policy
            assert ck['epoch']+1==state['epoch'] and ck.get('optimizer') is not None and all(ck['train_args'].get(k)==v for k,v in sched.items())
            _restore_results(local/'results.csv',ck.get('train_results',{}))
        else:
            assert not local_last.exists() and not local_best.exists(),'Unidentified local checkpoint'
            model=YOLO(str(weights),task='segment')
        if not state.get('training_complete',False):
            best_sha=state.get('best_sha256')
            def publish(trainer):
                nonlocal best_sha
                assert all(getattr(trainer.args,k)==v for k,v in sched.items())
                assert getattr(trainer.ema.ema,'surface_policy',None)==policy
                _publish_file(trainer.last,last)
                if trainer.best_fitness==trainer.fitness or best_sha is None:
                    _publish_file(trainer.best,best);best_sha=_sha256(trainer.best)
                _publish_file(trainer.csv,folder/'results.csv')
                _write_json(progress,dict(epoch=trainer.epoch+1,maximum_epochs=sched['epochs'],training_complete=bool(trainer.stop),last_sha256=_sha256(last),best_sha256=best_sha))
                print(f"{arm} seed={seed} saved epoch {trainer.epoch+1}/{sched['epochs']}",flush=True)
            model.add_callback('on_model_save',publish)
            model.train(trainer=trainer_class(arm,val,train),data=str(data),save_dir=str(local),resume=str(local_last) if state else False,
                device=device,plots=False,**sched)
        del model;gc.collect();torch.cuda.empty_cache()
        state=json.loads(progress.read_text())
        assert state['training_complete'] and _sha256(best)==state['best_sha256']
        check=YOLO(str(best),task='segment')
        assert check.model.surface_policy==policy and check.model.surface_training_arm==arm
        del check
        values={str(grid):evaluate(best,policy,data,val,gt,device,folder/'evaluation',grid,grid==2) for grid in (4,2)}
        r=dict(run_contract=contract,checkpoint_sha256=_sha256(best),completed_epochs=state['epoch'],evaluation_split='val',test_images_accessed=False,grids=values)
        _write_json(result,r)
        print(json.dumps(r,indent=2),flush=True);return r
    finally:lock.unlink(missing_ok=True)

def main():
    p=argparse.ArgumentParser()
    for k in ('development','weights','output','work','gt','old-haar','shortlist'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--arm',choices=ARMS,default='T3_HAAR_ISO');p.add_argument('--seed',type=int,choices=(0,1,2),default=0)
    p.add_argument('--device',default='0');p.add_argument('--source-sha',required=True)
    p.add_argument('--authorize-training',action='store_true');p.add_argument('--bridge',action='store_true')
    a=p.parse_args();_ensure_runtime(a.weights)
    root=Path(__file__).resolve().parent
    code_files=['complementarity_audit.py','controlled_cue_v1.py','directional_selectivity_v2.py','frequency_angular_response_surface.py',Path(__file__).name]
    actual_sha=hashlib.sha256(b''.join((root/k).read_bytes() for k in code_files)).hexdigest()
    assert actual_sha==a.source_sha,'Source digest mismatch'
    assert torch.cuda.is_available() and a.device.isdecimal() and int(a.device)<torch.cuda.device_count()
    data,train,val=check_dataset(a.development);gt=json.loads(a.gt.read_text());assert set(gt)==set(val.values())
    short=json.loads(a.shortlist.read_text())
    for name,policy in [('isotropic','ISO'),('angular','ANG'),('matched_isotropic_for_angular','MATCHED_ISO')]:
        q=short[name];assert (q['sigma'],q['mix'],q['dose'])==POLICIES[policy] and q['eligible'] is True
    synthetic(a.weights,data,a.seed,'cuda:'+a.device)
    if a.bridge:bridge(a.old_haar,data,val,gt,a.device,a.output/'bridge'/f'seed_{a.seed}',a.source_sha)
    if a.authorize_training:
        # Force bridge before first training on this pinned runtime in notebook.
        br=a.output/'bridge'/f'seed_{a.seed}'/'bridge_report.json'
        assert br.is_file(),'Run --bridge preflight first'
        b=json.loads(br.read_text())
        assert b['protocol']==PROTOCOL and b['source_sha']==a.source_sha and b['development_sha256']==CONTRACT_SHA and b['checkpoint_sha256']==OLD_HAAR_SHA and b['torch']==str(torch.__version__) and b['gpu']==torch.cuda.get_device_name(int(a.device)) and b['ultralytics']==ultralytics.__version__ and b['test_images_accessed'] is False and set(b['metrics'])==set(EXPECTED),'Bridge contract mismatch'
        assert all(b['metrics'][k]['correct_local']==n and abs(b['metrics'][k]['mask_map50_95_18']-ap)<=.001 for k,(n,ap) in EXPECTED.items())
        train_arm(a.arm,a.seed,data,train,val,gt,a.weights,a.device,a.output,a.work,a.source_sha)
    else:print('PREFLIGHT ONLY: no training; no test access',flush=True)

if __name__=='__main__':main()
