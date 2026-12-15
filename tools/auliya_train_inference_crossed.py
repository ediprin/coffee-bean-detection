"""Frozen 2x2 train/inference crossover for T1 and T3 seed 0. No training."""
import argparse, hashlib, json, gc
from pathlib import Path
import pandas as pd
import torch, ultralytics
from scipy.stats import false_discovery_control
from coffee_detector.analysis.auliya_robusta_preflight import _sha256
from frequency_attenuation_training import check_dataset,evaluate,CONTRACT_SHA,PROTOCOL,POLICIES
from directional_selectivity_v2 import bootstrap,paired_test

EXPECTED_SOURCE='5231afd77e0b9e8852aa32293a3dfbe95da0a42fa34f74a1728a094e9ff04993'
CHECKPOINTS={'T1_HAAR':'a7bc86b802bdd4e7cdc506c5f8d2fb45735806dc826afa9d406ea103995e4cc2',
             'T3_HAAR_ISO':'8c5ac43bff3b5b46c739dffab26b50a0c8864ca0edc10b94056dc67c618a4d68'}
KEY=['image','gt_index','class_id']
METRICS=['mask_map50_95_18','bottom3_mask_ap50_95_18','worst_mask_ap50_95_18','mask_ap95_18','box_map50_95_21']
def main():
    p=argparse.ArgumentParser()
    for k in ('development','training-root','gt','output'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--device',default='0')
    a=p.parse_args()
    assert torch.cuda.is_available() and a.device.isdecimal() and int(a.device)<torch.cuda.device_count()
    data,_,val=check_dataset(a.development)
    gt=json.loads(a.gt.read_text());assert set(gt)==set(val.values())
    root=Path(__file__).resolve().parent
    names=['complementarity_audit.py','controlled_cue_v1.py','directional_selectivity_v2.py','frequency_angular_response_surface.py','frequency_attenuation_training.py']
    source_sha=hashlib.sha256(b''.join((root/k).read_bytes() for k in names)).hexdigest()
    assert source_sha==EXPECTED_SOURCE,'Embedded training source differs'
    reports={}; checkpoints={}
    for arm,sha in CHECKPOINTS.items():
        folder=a.training_root/'seed_0'/arm
        r=json.loads((folder/'validation_result.json').read_text());c=r['run_contract']
        expected_policy='NONE' if arm=='T1_HAAR' else 'ISO'
        assert c['protocol']==PROTOCOL and c['arm']==arm and c['frontend']=='HAAR' and c['policy']==expected_policy and c['seed']==0
        assert c['parameters']==(None if expected_policy=='NONE' else list(POLICIES[expected_policy]))
        assert r['evaluation_split']=='val' and r['test_images_accessed'] is False and r['completed_epochs']==80
        assert c['source_sha']==source_sha and c['development_sha256']==CONTRACT_SHA
        assert c['gpu']==torch.cuda.get_device_name(int(a.device)) and c['torch']==str(torch.__version__) and c['ultralytics']==ultralytics.__version__
        cp=folder/'weights/best.pt';assert _sha256(cp)==sha==r['checkpoint_sha256']
        checkpoints[arm]=cp;reports[arm]=r
    c0,c1=(reports[k]['run_contract'] for k in CHECKPOINTS)
    excluded={'arm','policy','parameters','external_preprocessing_required'}
    assert {k:v for k,v in c0.items() if k not in excluded}=={k:v for k,v in c1.items() if k not in excluded}
    a.output.mkdir(parents=True,exist_ok=True)
    rows=[]; dfs={}; drift={}
    for arm,cp in checkpoints.items():
        for policy in ('NONE','ISO'):
            folder=a.output/arm/policy
            m=evaluate(cp,policy,data,val,gt,a.device,folder,2,True)
            key=(arm,policy)
            dfs[key]=pd.read_csv(folder/'instances_grid2.csv')
            rows.append({'training_arm':arm,'inference_policy':policy,**m})
            if policy==reports[arm]['run_contract']['policy']:
                old=reports[arm]['grids']['2']
                drift[arm]={k:100*(m[k]-old[k]) for k in METRICS}
                assert all(abs(v)<=.1 for v in drift[arm].values())
                assert all(m[k]==old[k] for k in ('correct_all','correct_local','local_class_correct','unmatched_predictions'))
                reference=pd.read_csv(a.training_root/'seed_0'/arm/'evaluation/instances_grid2.csv')
                z=dfs[key].merge(reference,on=KEY,validate='one_to_one',suffixes=('','_ref'))
                assert len(z)==376 and (z.correct_class==z.correct_class_ref).all()
                assert (z.pred_class.fillna(-1)==z.pred_class_ref.fillna(-1)).all()
                assert (z.matched==z.matched_ref).all()
            print('EVALUATED',arm,policy,m['correct_local'],m['mask_map50_95_18'],flush=True)
    metrics=pd.DataFrame(rows);metrics.to_csv(a.output/'crossed_metrics.csv',index=False)
    cells=[('T1_HAAR','NONE'),('T1_HAAR','ISO'),('T3_HAAR_ISO','NONE'),('T3_HAAR_ISO','ISO')]
    pairs=[('ISO_inference_on_T1',1,0),('ISO_inference_on_T3',3,2),('ISO_training_at_identity',2,0),('ISO_training_at_ISO',3,1),('joint_ISO_vs_baseline',3,0)]
    base=dfs[cells[0]][KEY+['primary18']].copy()
    for i,k in enumerate(cells):
        df=dfs[k][KEY+['correct_class','matched']].rename(columns={'correct_class':f'c{i}','matched':f'm{i}'})
        base=base.merge(df,on=KEY,validate='one_to_one')
    assert len(base)==376
    base.to_csv(a.output/'paired_instances.csv',index=False)
    results=[]
    for scope in ('all','local_defect'):
        d=base[base.primary18].copy()
        if scope=='local_defect':d=d[d.class_id.isin([0,1,2])].copy()
        assert len(d)==(302 if scope=='all' else 70)
        for name,i,j in pairs:
            z=d.copy();z['delta']=z[f'c{i}'].astype(int)-z[f'c{j}'].astype(int)
            lo,hi=bootstrap(z)
            results.append(dict(contrast=name,scope=scope,n=len(z),delta_pp=100*z.delta.mean(),ci_lo_pp=100*lo,ci_hi_pp=100*hi,p=paired_test(z),rescue=int((z.delta==1).sum()),damage=int((z.delta==-1).sum())))
        z=d.copy();z['delta']=z.c3.astype(int)-z.c2.astype(int)-z.c1.astype(int)+z.c0.astype(int)
        lo,hi=bootstrap(z)
        results.append(dict(contrast='training_x_inference_interaction',scope=scope,n=len(z),delta_pp=100*z.delta.mean(),ci_lo_pp=100*lo,ci_hi_pp=100*hi,p=paired_test(z),rescue=None,damage=None))
    ct=pd.DataFrame(results)
    ct['q_bh']=false_discovery_control(ct.p.to_numpy(),method='bh')
    ct.to_csv(a.output/'paired_contrasts.csv',index=False)
    m=metrics.set_index(['training_arm','inference_policy'])
    ap=[]
    for name,i,j in pairs:
        ap.append(dict(contrast=name,**{k:100*(m.loc[cells[i],k]-m.loc[cells[j],k]) for k in METRICS}))
    ap.append(dict(contrast='training_x_inference_interaction',**{k:100*(m.loc[cells[3],k]-m.loc[cells[2],k]-m.loc[cells[1],k]+m.loc[cells[0],k]) for k in METRICS}))
    pd.DataFrame(ap).to_csv(a.output/'ap_contrasts_pp.csv',index=False)
    report=dict(protocol='auliya-train-inference-crossed-v1',seed=0,images=119,primary18=302,local=70,grid=2,checkpoint_sha256=CHECKPOINTS,source_sha=source_sha,training_executed=False,test_images_accessed=False,identity_reproduction_drift_pp=drift,note='Four frozen conditions, no selection or optimization. Same validation fold, single training seed. Cluster sign-flip assumes symmetric paired differences; BH across 12 correctness tests. Pointwise bootstrap CIs conditional on fixed checkpoints, not training-seed uncertainty. AP contrasts descriptive.')
    (a.output/'crossed_report.json').write_text(json.dumps(report,indent=2))
    print('COMPLETE',a.output,flush=True)
if __name__=='__main__':main()
