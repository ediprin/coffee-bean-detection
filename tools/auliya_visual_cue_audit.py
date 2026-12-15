"""Exploratory cue associations on the fixed official-fold-A six-arm audit.
No detector or classifier training, checkpoint load, or physical Group A access.
"""
import sys, json, hashlib, itertools, platform
from pathlib import Path
from collections import Counter
import cv2
import numpy as np
import pandas as pd
import pywt
import scipy
from scipy.stats import rankdata
from scipy.optimize import linear_sum_assignment
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
import ultralytics
from ultralytics.cfg import get_cfg
from ultralytics.data.build import build_yolo_dataset
from ultralytics.utils.ops import scale_boxes, xywh2xyxy
from coffee_detector.experiments.prepare_auliya_official_fold import validate_official_fold
from coffee_detector.analysis.auliya_robusta_preflight import REUSED_OBJECT_CLASSES, _sha256

ARMS=['RGB','HAAR','AF2','RGB_MASK2','HAAR_MASK2','RGBMARGIN1']
KEY=['image','gt_index','class_id']
CONTRASTS=[('RGB','HAAR'),('RGB_MASK2','HAAR_MASK2'),('RGB','RGB_MASK2'),('HAAR','HAAR_MASK2'),('RGB','AF2'),('RGB','RGBMARGIN1'),('RGB','HAAR_MASK2')]
EPS=1e-12

def support(mask,k):
    return cv2.erode(mask.astype('uint8'),np.ones((k,k),'uint8'),borderType=cv2.BORDER_CONSTANT,borderValue=0).astype(bool)

def stats(x,m):
    v=x[m]
    return (float(v.mean()),float(v.std())) if len(v)>=16 else (np.nan,np.nan)

def features(rgb,mask):
    # Fixed normalized crop (128 square); native size retained separately.
    ys,xs=np.where(mask)
    if len(xs)<16: raise ValueError('Insufficient mask support')
    x0,x1,y0,y1=xs.min(),xs.max()+1,ys.min(),ys.max()+1
    area=float(mask.sum())
    contours,_=cv2.findContours(mask.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    c=max(contours,key=cv2.contourArea)
    a=cv2.contourArea(c); p=cv2.arcLength(c,True); hull=cv2.contourArea(cv2.convexHull(c))
    mo=cv2.moments(c)
    ecc=np.nan
    if mo['m00']>0:
        v=np.linalg.eigvalsh([[mo['mu20']/mo['m00'],mo['mu11']/mo['m00']],[mo['mu11']/mo['m00'],mo['mu02']/mo['m00']]])
        ecc=float(np.sqrt(max(0,1-v[0]/max(v[1],EPS))))
    f={'area_px':area,'area_fraction':area/mask.size,'aspect':float((x1-x0)/(y1-y0)),
       'circularity':4*np.pi*a/max(p*p,EPS),'solidity':a/max(hull,EPS),'eccentricity':ecc}
    crop=rgb[y0:y1,x0:x1]
    m=cv2.resize(mask[y0:y1,x0:x1].astype('uint8'),(128,128),interpolation=cv2.INTER_NEAREST).astype(bool)
    # Weighted resize prevents background bleeding into color/texture.
    rawm=mask[y0:y1,x0:x1].astype('float32')
    w=cv2.resize(rawm,(128,128),interpolation=cv2.INTER_LINEAR)
    im=cv2.resize(crop.astype('float32')*rawm[:,:,None],(128,128),interpolation=cv2.INTER_LINEAR)
    im=np.clip(im/np.maximum(w[:,:,None],EPS),0,255).astype('uint8')
    m &= w>.99
    interior=support(m,3)
    lab=cv2.cvtColor(im,cv2.COLOR_RGB2LAB)
    for i,k in enumerate(['L','a','b']):
        f['lab_'+k+'_mean'],f['lab_'+k+'_std']=stats(lab[:,:,i].astype(float),interior)
    gray=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY).astype('float32')/255
    # Fill outside with masked median for filters; evaluate only where support lies inside.
    gray[~m]=np.median(gray[m]) if m.any() else 0
    gx=cv2.Sobel(gray,cv2.CV_32F,1,0,ksize=3); gy=cv2.Sobel(gray,cv2.CV_32F,0,1,ksize=3)
    f['gradient_mean'],f['gradient_std']=stats(np.hypot(gx,gy),interior)
    # Haar DWT detail energy by level; block support requires all contributing pixels valid.
    # Haar (not Tulsi's bior3.3) exactly local blocks, no boundary extension leakage.
    low=gray; valid=m
    for lev in (1,2,3):
        low,(h,v,d)=pywt.dwt2(low,'haar',mode='periodization')
        valid=valid.reshape(valid.shape[0]//2,2,valid.shape[1]//2,2).all(axis=(1,3))
        e=[float(np.mean(z[valid]**2)) if valid.sum()>=4 else np.nan for z in (h,v,d)]
        for k,x in zip(('cH','cV','cD'),e): f[f'dwt{lev}_{k}_energy']=x
        f[f'dwt{lev}_detail_total']=sum(e)
        f[f'dwt{lev}_diagonal_fraction']=e[2]/max(sum(e),EPS) if np.isfinite(e).all() else np.nan
    # Gabor quadrature energy at two fixed normalized frequencies; rotate within the bank.
    for freq,ksize,sigma in ((.05,41,7.),(.4,11,2.)):
        gmask=support(m,ksize)
        es=[]
        for theta in (0.,1.,2.,3.):
            responses=[]
            for phase in (0.,np.pi/2):
                ker=cv2.getGaborKernel((ksize,ksize),sigma,theta,1/freq,.6,phase,ktype=cv2.CV_32F)
                ker-=ker.mean(); ker/=max(float(np.linalg.norm(ker)),EPS)
                responses.append(cv2.filter2D(gray,-1,ker))
            v=np.hypot(*responses)
            e,_=stats(v,gmask)
            f[f'gabor_{freq}_{theta}_mean']=e; es.append(e)
        f[f'gabor_{freq}_mean']=float(np.mean(es))
        f[f'gabor_{freq}_anisotropy']=float((max(es)-min(es))/max(sum(es),EPS)) if np.isfinite(es).all() else np.nan
    # GLCM only valid adjacent interior pairs, 16 gray levels, four directions.
    q=np.minimum((gray*16).astype(int),15); mat=np.zeros((16,16),float)
    for dy,dx in ((0,1),(1,0),(1,1),(1,-1)):
        aa=np.roll(q,(dy,dx),axis=(0,1)); mm=interior & np.roll(interior,(dy,dx),axis=(0,1))
        if dy: mm[:dy]=False
        if dx==1: mm[:,:1]=False
        if dx==-1: mm[:,-1:]=False
        np.add.at(mat,(q[mm],aa[mm]),1)
    mat=mat+mat.T
    if mat.sum():
        mat/=mat.sum(); di=np.arange(16)[:,None]-np.arange(16)[None,:]
        f.update(glcm_contrast=float((mat*di**2).sum()),glcm_asm=float((mat**2).sum()),
                 glcm_entropy=float(-(mat[mat>0]*np.log2(mat[mat>0])).sum()))
    else: f.update(glcm_contrast=np.nan,glcm_asm=np.nan,glcm_entropy=np.nan)
    # LBP 8-neighbor, only interior; entropy/energy are diagnostic summaries.
    lbp=np.zeros_like(q)
    for i,(dy,dx) in enumerate(((-1,-1),(-1,0),(-1,1),(0,1),(1,1),(1,0),(1,-1),(0,-1))):
        lbp|=(np.roll(gray,(dy,dx),axis=(0,1))>=gray).astype(int)<<i
    hist=np.bincount(lbp[interior],minlength=256).astype(float)
    if hist.sum():
        hist/=hist.sum(); f['lbp_entropy']=float(-(hist[hist>0]*np.log2(hist[hist>0])).sum()); f['lbp_energy']=float((hist**2).sum())
    else: f.update(lbp_entropy=np.nan,lbp_energy=np.nan)
    # Laws filters, local mean removal, absolute response; conservative valid support.
    centered=gray-cv2.blur(gray,(7,7))
    law={'L':np.array([1,4,6,4,1],float),'E':np.array([-1,-2,0,2,1],float),'S':np.array([-1,0,2,0,-1],float)}
    for k in ('LL','LE','LS','EE','SS'):
        ker=np.outer(law[k[0]],law[k[1]]);ker/=np.linalg.norm(ker)
        f['law_'+k],_=stats(np.abs(cv2.filter2D(centered,-1,ker.astype('float32'))),support(m,11))
    f['interior_fraction']=float(interior.mean())
    return f

def read_audit(audit):
    report=json.loads((audit/'audit_report.json').read_text())
    assert report['protocol']=='auliya-fold-a-complementarity-colab-six-v1'
    assert report['images']==119 and report['training_executed'] is False and report['test_images_accessed'] is False
    assert set(report['checkpoint_sha256'])==set(ARMS)
    assert all(x['reproduced_within_0_1pp'] is True or x['reproduced_within_0_1pp'] is None for g in report['endpoints'].values() for x in g.values())
    df=pd.read_csv(audit/'instance_predictions.csv')
    for k in ('correct_class','matched','primary18'):
        assert df[k].isin([True,False]).all()
    d=df[(df.grid==2)&(df.conf_threshold==.25)&(df.box_threshold==.5)].copy()
    assert set(d.arm)==set(ARMS) and not d.duplicated(KEY+['arm']).any()
    assert d.groupby(KEY).size().eq(6).all()
    assert d.groupby(['image','gt_index']).class_id.nunique().eq(1).all()
    base=d[d.arm=='RGB'].copy()
    assert base.image.nunique()==119 and len(base)==376 and base.primary18.sum()==302
    assert base.primary18.eq(~base.class_id.isin(REUSED_OBJECT_CLASSES)).all()
    y=d[d.primary18].pivot(index=KEY,columns='arm',values='correct_class')
    assert int(y.RGB.sum())==266 and int(y.any(axis=1).sum())==287
    assert int((~y.any(axis=1)).sum())==15
    return d,base,report

def extract(data,base,out):
    names=json.loads((data/'official_fold_contract.json').read_text())['names']
    assert _sha256(data/'official_fold_contract.json')=='a1bcb6e1c7d2be1266cb29cf18a1a47b4b9d5fd3e92ea52956f60a70639d5c05'
    cfg=get_cfg(overrides=dict(task='segment',mode='val',imgsz=640,batch=4,rect=True,mask_ratio=2,overlap_mask=True,workers=0,cache=False))
    ds=build_yolo_dataset(cfg,str(data/'val.txt'),4,dict(names=dict(enumerate(names)),nc=21,channels=3),mode='val',stride=32)
    assert len(ds)==119
    rows=[]; native=[]; join=[]; crops=out/'review_crops'; crops.mkdir()
    for i in range(len(ds)):
        s=ds[i]
        path=Path(s['im_file']).resolve(); rel=str(path.relative_to(data))
        expect=base[base.image==rel].sort_values('gt_index')
        cls=s['cls'].numpy().reshape(-1).astype(int)
        assert expect.gt_index.tolist()==list(range(len(cls))),rel
        assert expect.class_id.tolist()==cls.tolist(),f'Class/order mismatch: {rel}'
        rgb=s['img'].numpy().transpose(1,2,0).copy()
        mm=s['masks'].numpy()
        assert mm.shape[0]==1 and mm.shape[1:]==(rgb.shape[0]//2,rgb.shape[1]//2),rel
        counts=Counter(cls.tolist())
        # Optional native-resolution mapping: exact same parsed annotation polygons,
        # geometry-based matching to reconstructed loader boxes. Never assume raw row order.
        raw=ds.labels[i]
        rawcls=np.asarray(raw['cls']).reshape(-1).astype(int)
        orig=cv2.imread(str(path),cv2.IMREAD_COLOR)
        assert orig is not None
        orig=cv2.cvtColor(orig,cv2.COLOR_BGR2RGB); oh,ow=orig.shape[:2]
        assert tuple(s['ori_shape'])==(oh,ow)
        rawboxes=np.asarray(raw['bboxes'],dtype=float).copy()
        rawboxes=xywh2xyxy(rawboxes)*np.array([ow,oh,ow,oh])
        boxes=xywh2xyxy(s['bboxes'].clone())
        boxes*=boxes.new_tensor([rgb.shape[1],rgb.shape[0],rgb.shape[1],rgb.shape[0]])
        boxes=scale_boxes(rgb.shape[:2],boxes,(oh,ow),ratio_pad=s['ratio_pad']).numpy()
        lo=np.maximum(boxes[:,None,:2],rawboxes[None,:,:2]);hi=np.minimum(boxes[:,None,2:],rawboxes[None,:,2:])
        inter=np.maximum(hi-lo,0).prod(2)
        den=np.maximum(boxes[:,2:]-boxes[:,:2],0).prod(1)[:,None]+np.maximum(rawboxes[:,2:]-rawboxes[:,:2],0).prod(1)[None,:]-inter
        ov=np.where(cls[:,None]==rawcls[None,:],inter/np.maximum(den,EPS),0.)
        aa,bb=linear_sum_assignment(ov,maximize=True) if ov.size else ([],[])
        assignment=dict(zip(aa,bb))
        for j,c in enumerate(cls):
            key=dict(image=rel,gt_index=j,class_id=int(c),class_name=names[c],same_class_in_image=counts[c]>1)
            assert expect.iloc[j].class_name==names[c]
            m=cv2.resize((mm[0]==j+1).astype('uint8'),(rgb.shape[1],rgb.shape[0]),interpolation=cv2.INTER_NEAREST).astype(bool)
            assert m.any(),(rel,j)
            j2=assignment.get(j,-1); iou=float(ov[j,j2]) if j2>=0 else 0.
            other=np.delete(ov[j],j2) if j2>=0 else np.array([])
            good=j2>=0 and iou>=.98 and (not len(other) or iou-other.max()>=.01)
            join.append({**key,'native_polygon_iou':iou,'native_unambiguous':bool(good)})
            if int(c) in REUSED_OBJECT_CLASSES: continue
            rows.append({**key,**features(rgb,m)})
            if good:
                poly=np.asarray(raw['segments'][j2],float)*[ow,oh]
                nm=np.zeros((oh,ow),np.uint8);cv2.fillPoly(nm,[np.round(poly).astype(np.int32)],1)
                if nm.sum()>=16: native.append({**key,**features(orig,nm.astype(bool))})
            # Export a model-scale crop without prediction or class text (blinded review).
            ys,xs=np.where(m); x0,x1=max(0,xs.min()-12),min(rgb.shape[1],xs.max()+13);y0,y1=max(0,ys.min()-12),min(rgb.shape[0],ys.max()+13)
            name=hashlib.sha256(f'{rel}:{j}'.encode()).hexdigest()[:20]+'.png'
            cv2.imwrite(str(crops/name),cv2.cvtColor(rgb[y0:y1,x0:x1],cv2.COLOR_RGB2BGR))
            rows[-1]['review_file']=name
    x=pd.DataFrame(rows); n=pd.DataFrame(native); j=pd.DataFrame(join)
    assert len(x)==302 and not x.duplicated(KEY).any() and len(j)==376
    x.to_csv(out/'visual_features_model_scale.csv',index=False)
    n.to_csv(out/'visual_features_native_scale.csv',index=False)
    j.to_csv(out/'join_audit.csv',index=False)
    return x,n,j

def model_effect(d,cue,target,control_area):
    # Exploratory OLS association: within-class centered feature rank, class fixed effects,
    # optional log area adjustment; image-cluster robust SE. No causal interpretation.
    cols=[cue,target,'class_id','image']+(['area_px'] if control_area and cue!='area_px' else [])
    z=d[cols].replace([np.inf,-np.inf],np.nan).dropna().copy()
    if len(z)<20 or z[target].nunique()<2 or z.image.nunique()<10: return None
    if target=='rescue':
        if min(z[target].value_counts())<8: return None
        informative=z.groupby('class_id')[target].nunique()
        z=z[z.class_id.isin(informative[informative==2].index)].copy()
        if z.class_id.nunique()<3 or len(z)<20 or min(z[target].value_counts())<8 or z.image.nunique()<10: return None
    z['r']=z.groupby('class_id')[cue].transform(lambda v: rankdata(v)/len(v))
    z['r']-=z.groupby('class_id')['r'].transform('mean')
    if z.r.std()<EPS:return None
    z['r']/=z.r.std()
    design=pd.concat([z[['r']],pd.get_dummies(z.class_id,prefix='class',drop_first=True,dtype=float)],axis=1)
    if control_area and cue!='area_px': design['log_area']=np.log(z.area_px)
    design=sm.add_constant(design,has_constant='add').astype(float)
    if np.linalg.matrix_rank(design)<design.shape[1] or len(z)-design.shape[1]<5 or z.image.nunique()<=design.shape[1]:return None
    fit=sm.OLS(z[target].astype(float),design).fit(cov_type='cluster',cov_kwds={'groups':z.image,'use_correction':True},use_t=True)
    ci=fit.conf_int().loc['r']
    return dict(n=len(z),images=z.image.nunique(),classes=z.class_id.nunique(),rescue=int(z[target].sum()) if target=='rescue' else None,
                damage=int((1-z[target]).sum()) if target=='rescue' else None,beta=float(fit.params['r']),lo=float(ci.iloc[0]),hi=float(ci.iloc[1]),p=float(fit.pvalues['r']))

def analyze(x,d,out):
    y=d[d.primary18].pivot(index=KEY,columns='arm',values='correct_class').reset_index()
    m=d[d.primary18].pivot(index=KEY,columns='arm',values='matched').reset_index()
    mi=d[d.primary18].pivot(index=KEY,columns='arm',values='mask_iou').reset_index()
    cues=[c for c in x if c not in KEY+['class_name','same_class_in_image','review_file'] and pd.api.types.is_numeric_dtype(x[c])]
    assert len(cues)>20
    dat=x.merge(y,on=KEY,validate='one_to_one')
    dat['persistent_error']=~dat[ARMS].any(axis=1)
    assert dat.persistent_error.sum()==15
    dat.to_csv(out/'instance_cues_and_correctness.csv',index=False)
    records=[]; pairs=[]
    for a,b in CONTRASTS:
        z=dat.copy()
        z['rescue']=(~z[a]&z[b]).astype(int)
        z['damage']=(z[a]&~z[b]).astype(int)
        pairs.append(dict(a=a,b=b,rescue=int(z.rescue.sum()),damage=int(z.damage.sum()),both_correct=int((z[a]&z[b]).sum()),both_wrong=int((~z[a]&~z[b]).sum())))
        disc=z[z.rescue+z.damage==1].copy()
        g=x.merge(mi[KEY+[a,b]].rename(columns={a:'iou_a',b:'iou_b'}),on=KEY).merge(m[KEY+[a,b]].rename(columns={a:'matched_a',b:'matched_b'}),on=KEY)
        g=g[g.matched_a & g.matched_b].copy();g['delta_iou']=g.iou_b-g.iou_a
        for target,sub in [('rescue',disc),('delta_iou',g)]:
            for cue in cues:
                for scope,ss in [('all',sub),('unique_class_in_image',sub[~sub.same_class_in_image])]:
                    e=model_effect(ss,cue,target,True)
                    if e is not None:records.append(dict(a=a,b=b,target=target,cue=cue,scope=scope,**e))
    t=pd.DataFrame(records)
    if not t.empty:
        t['q_bh']=np.nan
        # One multiplicity family per scope; all contrasts/features and both tasks.
        for scope,g in t.groupby('scope'):
            ids=g.index[np.isfinite(g.p)]
            if len(ids):t.loc[ids,'q_bh']=multipletests(t.loc[ids,'p'],method='fdr_bh')[1]
        t.sort_values(['scope','q_bh','p']).to_csv(out/'cue_associations.csv',index=False)
    else:pd.DataFrame(columns=['a','b','target','cue','scope','n','beta','lo','hi','p','q_bh']).to_csv(out/'cue_associations.csv',index=False)
    pd.DataFrame(pairs).to_csv(out/'rescue_damage.csv',index=False)
    x[cues].corr(method='spearman',min_periods=20).to_csv(out/'cue_redundancy_spearman.csv')
    # Persistent cases and class-matched correct controls, deterministic nearest log area.
    reviews=[]
    for _,v in dat[dat.persistent_error].iterrows():
        pool=dat[(dat.class_id==v.class_id)&dat[ARMS].all(axis=1)&(dat.image!=v.image)].copy()
        pool['distance']=abs(np.log(pool.area_px)-np.log(v.area_px))
        reviews.append({**{k:v[k] for k in KEY},'class_name':v.class_name,'review_file':v.review_file,'role':'persistent_error','pair':v.review_file})
        for _,w in pool.sort_values(['distance','image','gt_index']).head(1).iterrows():
            reviews.append({**{k:w[k] for k in KEY},'class_name':w.class_name,'review_file':w.review_file,'role':'correct_control','pair':v.review_file})
    pd.DataFrame(reviews).to_csv(out/'review_key.csv',index=False)
    return len(t),len(cues)

def main():
    data,audit,out=map(lambda p:Path(p).resolve(),sys.argv[1:4])
    assert ultralytics.__version__=='8.4.210'
    validate_official_fold(data)
    d,base,report=read_audit(audit)
    x,n,j=extract(data,base,out)
    tests,cues=analyze(x,d,out)
    r={'protocol':'auliya-visual-cue-v1','source_audit_sha256':{p:_sha256(audit/p) for p in ['audit_report.json','instance_predictions.csv','config.json']},
       'runtime':{'python':platform.python_version(),'ultralytics':ultralytics.__version__,'opencv':cv2.__version__,'pywavelets':pywt.__version__,'scipy':scipy.__version__},
       'grid':2,'conf':.25,'box_iou':.5,'images':119,'gt21':len(j),'gt18':len(x),'native_mapped18':len(n),'same_class_ambiguous18':int(x.same_class_in_image.sum()),
       'features':cues,'association_tests':tests,'training_executed':False,'checkpoint_loaded':False,'test_images_accessed':False,
       'identity_limit':'Recreated frozen loader order verified by per-image class sequence; old audit did not export GT geometry hashes. Same-class-in-image exclusions are sensitivity, not proof of byte-identical GT ordering.',
       'interpretation':'Exploratory associations; no independent confirmation or causal claims; native features exported for subsequent sensitivity only; no learned router. GT masks are oracle diagnostic support.'}
    (out/'visual_cue_report.json').write_text(json.dumps(r,indent=2))
    print(json.dumps(r,indent=2))
def self_test():
    # No images from the experiment: geometry, masking, and a known paired effect.
    mask=np.zeros((96,96),bool); mask[12:84,16:80]=True
    rgb=np.full((96,96,3),128,np.uint8)
    f=features(rgb,mask)
    assert abs(f['area_px']-72*64)<1e-9
    assert f['gradient_mean']<1e-6 and f['dwt1_detail_total']<1e-8
    rng=np.random.default_rng(42)
    textured=rgb.copy(); textured[mask]=rng.integers(0,256,(int(mask.sum()),3),dtype=np.uint8)
    t=features(textured,mask)
    assert t['dwt1_detail_total']>f['dwt1_detail_total']
    # Test independence from pixels outside the GT region.
    exterior=rgb.copy();exterior[~mask]=rng.integers(0,256,(int((~mask).sum()),3),dtype=np.uint8)
    e=features(exterior,mask)
    for k in f: assert np.isclose(f[k],e[k],equal_nan=True),k
    # Known within-class positive association, clustered at image level.
    z=pd.DataFrame({'class_id':np.repeat([0,1,2],20),'image':[f'i{i//2}' for i in range(60)],
                    'cue':np.tile(np.arange(20),3),'area_px':np.exp(rng.normal(7,.2,60)),
                    'rescue':np.tile([0]*10+[1]*10,3)})
    result=model_effect(z,'cue','rescue',True)
    assert result is not None and result['beta']>0
    print('Synthetic cue checks passed.',flush=True)

if __name__=='__main__':
    if sys.argv[1:]==['--self-test']: self_test()
    else: main()
