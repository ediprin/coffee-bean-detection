"""Train one fresh RGB_MASK2 arm and evaluate four frozen arms on shared mask grids."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
import ultralytics
from ultralytics import YOLO
from ultralytics.cfg import get_cfg

from coffee_detector.analysis.auliya_robusta_preflight import _sha256
from coffee_detector.auliya_mask2 import MASK2_ARM, MASK2_PROTOCOL, CommonMaskGridValidator, prototypes_at_grid
from coffee_detector.auliya_rgb_mask2 import RGB_MASK2_ARM, RGB_MASK2_PROTOCOL, RgbMask2Model
from coffee_detector.experiments.compare_auliya_mask2 import _metrics, _report
from coffee_detector.experiments.prepare_auliya_official_fold import validate_official_fold
from coffee_detector.experiments.run_auliya_official_frequency import SCHEDULE, ULTRALYTICS_VERSION, _ensure_runtime, trainer_for
from coffee_detector.experiments.run_auliya_robusta_frequency import _publish_file, _restore_results, _summarize_masks, _write_json


HISTORICAL = ('RGB','HAAR',MASK2_ARM)
SCHEDULE_RGB_MASK2 = {**SCHEDULE,'mask_ratio':2}


class RgbMask2Trainer(trainer_for(MASK2_ARM)):
    """Inherit exactly the historical MASK2 data, validation, and checkpoint policy."""

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = RgbMask2Model(cfg,nc=self.data['nc'],ch=self.data['channels'],verbose=verbose)
        model = self.set_model_names_for_load(model)
        if weights is not None:
            model.load(weights)
        return model


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def reference_inputs(frequency_root, mask2_root, development_sha):
    refs = {arm:_report((mask2_root if arm==MASK2_ARM else frequency_root)/arm,arm,development_sha)
            for arm in HISTORICAL}
    reports = {arm:report for arm,(_,report) in refs.items()}
    ignore={'arm','protocol','schedule','haar_reference_checkpoint_sha256'}
    comparable=[{k:v for k,v in r['run_contract'].items() if k not in ignore} for r in reports.values()]
    require(all(c==comparable[0] for c in comparable),'RGB, HAAR, dan HAAR_MASK2 berbeda kontrak runtime/data')
    require(reports[MASK2_ARM]['run_contract']['haar_reference_checkpoint_sha256']==reports['HAAR']['checkpoint_sha256'],
            'HAAR_MASK2 tidak berpasangan dengan checkpoint HAAR tersebut')
    prior_path=mask2_root/'paired_validation.json'
    prior=json.loads(prior_path.read_text(encoding='utf-8'))
    require(prior['protocol']==MASK2_PROTOCOL and prior['evaluation_split']=='val' and prior['test_images_accessed'] is False
            and prior['checkpoint_sha256']=={arm:reports[arm]['checkpoint_sha256'] for arm in ('HAAR',MASK2_ARM)}
            and '2' in prior['grids'] and '4' in prior['grids'],'Laporan dua grid HAAR lama tidak cocok')
    return refs,prior,_sha256(prior_path)


def audit_models(source, names):
    models={}
    for arm,cls in (('RGB',trainer_for('RGB')),(RGB_MASK2_ARM,RgbMask2Trainer),(MASK2_ARM,trainer_for(MASK2_ARM))):
        trainer=object.__new__(cls)
        trainer.data={'nc':21,'channels':3,'names':dict(enumerate(names))}
        trainer.args=SimpleNamespace(cls_remap=True)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(SCHEDULE['seed'])
            models[arm]=trainer.get_model(source.yaml,source,verbose=False).eval()
    base,fine,haar=(models[k] for k in ('RGB',RGB_MASK2_ARM,MASK2_ARM))
    original,state=base.state_dict(),fine.state_dict()
    extra=set(state)-set(original)
    require(len(extra)==1 and next(iter(extra)).endswith('.proto.detail.weight') and state[next(iter(extra))].numel()==1152,
            'RGB_MASK2 harus menambah tepat 1.152 bobot prototype')
    require(all(k in state and torch.equal(v,state[k]) for k,v in original.items()),'Inisialisasi native RGB berubah')
    haar_state=haar.state_dict()
    require(state.keys()==haar_state.keys() and all(torch.equal(v,haar_state[k]) for k,v in state.items()),
            'RGB_MASK2 dan HAAR_MASK2 berbeda selain operator input')
    x=torch.rand((2,3,96,128),generator=torch.Generator().manual_seed(3))
    with torch.inference_mode():
        a,pa=base(x)[0]; b,pb=fine(x)[0]
        require(torch.equal(fine.input_enhancer(x),x) and not torch.equal(haar.input_enhancer(x),x),'Frontend tidak terisolasi')
        require(torch.equal(a,b) and torch.equal(pa,prototypes_at_grid(pb,(96,128),4))
                and pb.shape[-2:]==(48,64),'Output RGB berubah saat inisialisasi')
    with TemporaryDirectory(prefix='rgb-mask2-roundtrip-') as temp:
        path=Path(temp)/'audit.pt'
        torch.save({'model':fine,'train_args':{'task':'segment'}},path)
        model=YOLO(str(path),task='segment').model.eval()
        with torch.inference_mode():
            z,pz=model(x)[0]
        require(model.frequency_arm==RGB_MASK2_ARM and torch.equal(z,b) and torch.equal(pz,pb),'Checkpoint roundtrip berubah')
    fine.args=get_cfg(overrides={'task':'segment','mask_ratio':2})
    fine.train()
    masks=torch.zeros((2,48,64),dtype=torch.uint8); masks[:,12:36,16:48]=1
    batch={'img':x,'batch_idx':torch.tensor([0,1]),'cls':torch.tensor([[0.],[1.]]),
           'bboxes':torch.tensor([[.5,.5,.5,.5],[.5,.5,.5,.5]]),'masks':masks,'sem_masks':masks.clone()}
    loss,_=fine(batch)
    require(torch.isfinite(loss).all(),'Synthetic loss nonfinite')
    loss.sum().backward()
    grad=fine.model[-1].proto.detail.weight.grad
    require(grad is not None and torch.isfinite(grad).all() and torch.count_nonzero(grad),'No finite MASK2 detail gradient')
    return {'decision':'PASS','added_parameters':1152,'native_rgb_exact':True,'matched_haar_mask2_state':True,
            'only_frontend_differs':True,'checkpoint_roundtrip_exact':True,'synthetic_gradient_finite_nonzero':True,
            'optimizer_step':False,'training_executed':False,'test_images_accessed':False}


def candidate_contract(refs, prior_sha):
    return {**refs['RGB'][1]['run_contract'],'protocol':RGB_MASK2_PROTOCOL,'arm':RGB_MASK2_ARM,
            'schedule':SCHEDULE_RGB_MASK2,'historical_checkpoint_sha256':{arm:r['checkpoint_sha256'] for arm,(_,r) in refs.items()},
            'historical_paired_report_sha256':prior_sha}


def train(development, data, weights, output, device, refs, prior_sha):
    contract=candidate_contract(refs,prior_sha)
    require(device.isdecimal() and int(device)<torch.cuda.device_count(),'Gunakan GPU CUDA')
    require(contract['torch']==str(torch.__version__) and contract['gpu']==torch.cuda.get_device_name(int(device)),
            f"Runtime harus sama dengan historis: torch={contract['torch']}, GPU={contract['gpu']}")
    folder=output/RGB_MASK2_ARM
    last,best=(folder/'weights'/f'{name}.pt' for name in ('last','best'))
    marker,progress,result=(folder/name for name in ('run_contract.json','progress.json','validation_result.json'))
    last.parent.mkdir(parents=True,exist_ok=True)
    lock=folder/'.active_run'
    with lock.open('x',encoding='utf-8') as f:
        f.write('Only one active session for RGB_MASK2\n')
    try:
        if marker.exists():
            require(json.loads(marker.read_text())==contract,'Kontrak resume berbeda')
        else:
            require(not any(p.exists() for p in (progress,last,best,result)),'Output lama tidak memiliki kontrak')
            _write_json(marker,contract)
        if result.exists():
            candidate=result_report(folder,contract)
            return best,candidate
        with TemporaryDirectory(prefix='rgb-mask2-training-') as temp:
            local=Path(temp)/RGB_MASK2_ARM
            local_last,local_best=(local/'weights'/f'{name}.pt' for name in ('last','best'))
            local_last.parent.mkdir(parents=True)
            state=json.loads(progress.read_text()) if progress.is_file() else {}
            require(last.exists()==bool(state) and best.exists()==bool(state),'Pasangan checkpoint resume belum lengkap')
            if state:
                for src,dst in ((last,local_last),(best,local_best)):
                    require(_sha256(src)==state[f'{src.stem}_sha256'],'SHA checkpoint resume berbeda')
                    shutil.copyfile(src,dst)
                model=YOLO(str(local_last),task='segment')
                ckpt=model.ckpt
                require(model.model.frequency_arm==RGB_MASK2_ARM and ckpt['epoch']+1==state['epoch']
                        and ckpt.get('optimizer') is not None
                        and all(ckpt['train_args'].get(k)==v for k,v in SCHEDULE_RGB_MASK2.items()),'Resume bukan run yang sama')
                _restore_results(local/'results.csv',ckpt.get('train_results',{}))
            else:
                model=YOLO(str(weights),task='segment')
            if not state.get('training_complete'):
                best_sha=state.get('best_sha256')
                def publish(trainer):
                    nonlocal best_sha
                    require(all(getattr(trainer.args,k)==v for k,v in SCHEDULE_RGB_MASK2.items()),'Jadwal training berubah')
                    _publish_file(trainer.last,last)
                    if trainer.best_fitness==trainer.fitness or best_sha is None:
                        _publish_file(trainer.best,best)
                        best_sha=_sha256(trainer.best)
                    _publish_file(trainer.csv,folder/'results.csv')
                    _write_json(progress,{'epoch':trainer.epoch+1,'maximum_epochs':SCHEDULE['epochs'],
                        'training_complete':bool(trainer.stop),'last_sha256':_sha256(trainer.last),'best_sha256':best_sha})
                model.add_callback('on_model_save',publish)
                model.train(trainer=RgbMask2Trainer,data=str(data),save_dir=str(local),
                            resume=str(local_last) if state else False,device=device,plots=False,**SCHEDULE_RGB_MASK2)
            state=json.loads(progress.read_text())
            require(state['training_complete'] and _sha256(local_best)==state['best_sha256'],'Best checkpoint belum final')
            candidate=YOLO(str(local_best),task='segment')
            require(candidate.model.frequency_arm==RGB_MASK2_ARM,'Wrong best checkpoint arm')
            v=candidate.val(validator=CommonMaskGridValidator,mask_ratio=4,data=str(data),split='val',
                imgsz=SCHEDULE['imgsz'],batch=SCHEDULE['batch'],workers=SCHEDULE['workers'],device=device,project=str(local),plots=False)
            report={'arm':RGB_MASK2_ARM,'completed_epochs':state['epoch'],'evaluation_split':'val','run_contract':contract,
                    'metrics':_summarize_masks(v.seg,v.names),'checkpoint_sha256':state['best_sha256'],'test_images_accessed':False}
        _write_json(result,report)
        return best,report
    finally:
        lock.unlink(missing_ok=True)


def result_report(folder, contract):
    result=json.loads((folder/'validation_result.json').read_text())
    require(result['arm']==RGB_MASK2_ARM and result['run_contract']==contract and result['evaluation_split']=='val'
        and result['test_images_accessed'] is False and result['checkpoint_sha256']==_sha256(folder/'weights/best.pt'),
        'Laporan RGB_MASK2 tidak cocok')
    return result


def factorial(values):
    rgb,haar,fine_rgb,fine_haar=(values[k] for k in ('RGB','HAAR',RGB_MASK2_ARM,MASK2_ARM))
    numbers=[k for k,v in rgb.items() if isinstance(v,(float,int))]
    contrasts={'mask2_gain_in_rgb':(fine_rgb,rgb),'mask2_gain_in_haar':(fine_haar,haar),
               'haar_gain_stride4_training':(haar,rgb),'haar_gain_with_mask2':(fine_haar,fine_rgb)}
    pp={name:{k:100*(a[k]-b[k]) for k in numbers} for name,(a,b) in contrasts.items()}
    pp['interaction']={k:pp['haar_gain_with_mask2'][k]-pp['haar_gain_stride4_training'][k] for k in numbers}
    return pp


def compare(data, inputs, prior, device):
    grids={}
    with TemporaryDirectory(prefix='auliya-rgb-mask2-compare-') as tmp:
        for stride,batch in ((4,SCHEDULE['batch']),(2,4)):
            values={}
            for arm,(checkpoint,report) in inputs.items():
                print(f'VALIDATION ONLY: {arm}, common grid stride {stride}',flush=True)
                model=YOLO(str(checkpoint),task='segment')
                require(getattr(model.model,'frequency_arm','RGB')==arm,f'Wrong checkpoint arm: {arm}')
                v=model.val(validator=CommonMaskGridValidator,data=str(data),split='val',imgsz=SCHEDULE['imgsz'],
                    mask_ratio=stride,batch=batch,workers=0,device=device,plots=False,save_txt=False,save_json=False,
                    project=tmp,name=f'{arm}_s{stride}')
                values[arm]=_metrics(v)
                k='mask_map50_95_18'
                if stride==4:
                    require(abs(values[arm][k]-report['metrics'][k])<=.001,f'{arm}: native stride-4 endpoint differs')
                if arm in ('HAAR',MASK2_ARM):
                    prev=prior['grids'][str(stride)]['values'][arm]
                    for key in (k,'mask_ap90_18','mask_ap95_18','box_map50_95_21'):
                        require(abs(values[arm][key]-prev[key])<=.001,f'{arm}: historical shared grid {stride} {key} differs')
                del model
            grids[str(stride)]={'batch':batch,'values':values,'contrasts_pp':factorial(values)}
    return {'protocol':RGB_MASK2_PROTOCOL,'evaluation_split':'val','grids':grids,
            'checkpoint_sha256':{arm:r['checkpoint_sha256'] for arm,(_,r) in inputs.items()},
            'comparison_training_executed':False,'test_images_accessed':False}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('development','weights','frequency-root','haar-mask2-root','output'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--device',default='0')
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--authorize-training',action='store_true'); mode.add_argument('--compare-only',action='store_true')
    args=p.parse_args()
    _ensure_runtime(args.weights)
    data=validate_official_fold(args.development.resolve())
    contract=data.parent/'official_fold_contract.json'
    refs,prior,prior_sha=reference_inputs(args.frequency_root,args.haar_mask2_root,_sha256(contract))
    names=json.loads(contract.read_text())['names']
    if not args.compare_only:
        result=audit_models(YOLO(str(args.weights),task='segment').model,names)
        result['protocol']=RGB_MASK2_PROTOCOL
        print(json.dumps(result,indent=2),flush=True)
        if not args.authorize_training: return
        best,r=train(args.development,data,args.weights,args.output,args.device,refs,prior_sha)
    else:
        folder=args.output/RGB_MASK2_ARM
        r=result_report(folder,candidate_contract(refs,prior_sha))
        best=folder/'weights/best.pt'
    require(args.device.isdecimal() and int(args.device)<torch.cuda.device_count() and str(torch.__version__)==r['run_contract']['torch']
            and torch.cuda.get_device_name(int(args.device))==r['run_contract']['gpu'], 'Comparison GPU/Torch differs')
    value=compare(data,{**refs,RGB_MASK2_ARM:(best,r)},prior,args.device)
    out=args.output/'factorial_validation.json'
    _write_json(out,value)
    print('RESULT:',out)
    print(json.dumps({stride:grid['contrasts_pp'] for stride,grid in value['grids'].items()},indent=2))


if __name__=='__main__':
    main()
