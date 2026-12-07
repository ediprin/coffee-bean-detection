"""Kaggle: compare annotation masks with frozen RGB masks on train B only."""

import hashlib
import importlib.metadata
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile


RGB_SHA = '659aecdb973e1a6b79adeb0d9b1ec6b633b7c50397abc72f8c15f334c8ea64b9'
BUNDLE_MANIFEST_SHA = 'ef51a83954b498a1ffbd5c80576a584b54a814b6028015714d389aefc6640cb2'
DEV_SHA = '23d653ca2e98c185a76bb7b2095d6afc6401876cbe48fd219cb42bdc7ecbd360'
FOCUS, RIVALS = 7, (0, 6, 11, 12, 13, 14)
LIGHTS = ('clean', 'exposure_065', 'exposure_135', 'warm', 'cool', 'shadow_x', 'shadow_y')
KINDS = ('gt', 'pred_target_gt_neighbors', 'pred')
FEATURES = ('raw_lab', 'relative')
CHECKPOINT_OVERRIDE = None
DATA_OVERRIDE = None


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def verified(read, name, expected):
    data = read(name)
    require(digest(data) == expected, f'SHA256 berbeda: {name}')
    return data


def first_or_fail(paths, description):
    require(bool(paths), description)
    return sorted(paths)[0]


def inputs(stack, inp, work, checkpoint_override=None, data_override=None):
    wanted = ([Path(checkpoint_override)] if checkpoint_override else
              [work/'auliya-bc-shape-coeff-v1/RGB/weights/last.pt'] +
              sorted(p for p in inp.rglob('last.pt') if p.parent.name=='weights' and p.parent.parent.name=='RGB'))
    ckpt = first_or_fail([p for p in wanted if p.is_file() and sha(p)==RGB_SHA],
                         'Pasang Notebook Output training yang berisi RGB/weights/last.pt epoch 50, bukan reports.zip.')
    zips = list(inp.rglob('auliya-shape-coeff-kaggle-code-v1.zip'))
    if zips:
        read_bundle = stack.enter_context(ZipFile(first_or_fail(zips, 'Paket kode hilang'))).read
    else:
        bundle = first_or_fail(list(inp.rglob('shape_coeff_bundle_manifest.json')), 'Pasang kembali input paket kode lama.')
        read_bundle = lambda key: (bundle.parent/key).read_bytes()
    manifest = json.loads(verified(read_bundle,'shape_coeff_bundle_manifest.json',BUNDLE_MANIFEST_SHA))['files']
    inventory = json.loads(verified(read_bundle,'development_files.json',manifest['development_files.json']))
    if data_override:
        dev = Path(data_override)
    else:
        dirs = [p.parent for p in inp.rglob('development_contract.json')
                if sha(p)==DEV_SHA and (p.parent/'train/images').is_dir()]
        zips = list(inp.rglob('auliya-robusta-sni-b-train-c-val.zip'))
        dev = first_or_fail(dirs or zips, 'Pasang input dataset B/C yang pernah dipakai, tanpa upload ulang.')
    if dev.is_file():
        read_data = stack.enter_context(ZipFile(dev)).read
    else:
        read_data = lambda key: (dev/key).read_bytes()
    con = json.loads(verified(read_data,'development_contract.json',DEV_SHA))
    labels = sorted(k for k in inventory if k.startswith('train/labels/') and k.endswith('.txt'))
    require(con['groups']['train']=='B' and len(labels)==375 and con['names'][FOCUS]=='biji_hitam_sebagian',
            'Inventaris train B berbeda')
    # Stable across reruns in the same Kaggle kernel, because pickle imports the package once.
    src = Path('/tmp')/f'auliya-rgb-mask-source-{BUNDLE_MANIFEST_SHA[:12]}'
    for key, expected in manifest.items():
        if key.startswith('src/coffee_detector/') and key.endswith('.py'):
            dest = src/key
            dest.parent.mkdir(parents=True,exist_ok=True)
            dest.write_bytes(verified(read_bundle,key,expected))
    return ckpt,read_data,inventory,labels,con['names'],src/'src'


def match_boxes(truth, pred):
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    inter = np.maximum(0,np.minimum(truth[:,None,2:],pred[None,:,2:])-np.maximum(truth[:,None,:2],pred[None,:,:2])).prod(2)
    area_t,area_p = (np.maximum(0,b[:,2:]-b[:,:2]).prod(1) for b in (truth,pred))
    iou = inter/np.maximum(area_t[:,None]+area_p[None,:]-inter,1e-9)
    ok = iou>=.5
    a,b = linear_sum_assignment(np.where(ok,len(truth)+1+iou,0),maximize=True)
    return {int(i):(int(j),float(iou[i,j])) for i,j in zip(a,b) if ok[i,j]}


def describe(rgb, mask, neighbors, scenario):
    import cv2
    import numpy as np
    from scipy.ndimage import binary_dilation as dilate, binary_erosion as erode

    inside = erode(mask)
    ring = dilate(mask,iterations=4)&~dilate(mask|neighbors)
    lab_empty, relative_empty = np.full(16,np.nan),np.full(15,np.nan)
    if inside.sum()<8:
        return lab_empty,relative_empty
    s = rgb.astype('float32')/255.
    lin = np.where(s<=.04045,s/12.92,((s+.055)/1.055)**2.4)
    if scenario!='clean':
        h,w = mask.shape
        gain = {'exposure_065':.65,'exposure_135':1.35,'warm':[1.15,1.,.82],'cool':[.82,1.,1.15],
                'shadow_x':np.linspace(.55,1,w)[None,:,None],'shadow_y':np.linspace(1,.55,h)[:,None,None]}[scenario]
        lin = np.clip(lin*gain,0,1)
        s = np.where(lin<=.0031308,12.92*lin,1.055*lin**(1/2.4)-.055).astype('float32')
    lab = cv2.cvtColor(s,cv2.COLOR_RGB2Lab)[inside]
    q = (.1,.25,.5,.75,.9)
    raw = np.r_[np.quantile(lab,q,axis=0).T.ravel(),(lab[:,0]<=np.median(lab[:,0])*.60).mean()]
    if ring.sum()<8:
        return raw,relative_empty
    y = lin@np.array([.2126,.7152,.0722],dtype=lin.dtype)
    log = np.log(lin+.008)
    chroma = log[:,:,[0,2]]-log[:,:,1:2]
    rel_l = np.log((y[inside]+.008)/(np.median(y[ring])+.008))
    rel_c = chroma[inside]-np.median(chroma[ring],axis=0)
    return raw,np.r_[np.quantile(rel_l,q),np.quantile(rel_c,q,axis=0).T.ravel()]


def make_sample(rgb, polygons):
    import cv2
    import numpy as np

    h,w = rgb.shape[:2]
    g = 640/max(h,w)
    new_w,new_h = round(w*g),round(h*g)
    x,y = (640-new_w)//2,(640-new_h)//2
    tile = np.full((640,640,3),114,'uint8')
    tile[y:y+new_h,x:x+new_w] = cv2.resize(rgb,(new_w,new_h),interpolation=cv2.INTER_LINEAR)
    pts = [p*[new_w,new_h]+[x,y] for p in polygons]
    return tile,pts,(x,y,x+new_w,y+new_h)


def evaluate(rows, names, groups):
    import numpy as np

    n = len(rows)
    y = np.array([r['class_id'] for r in rows])
    groups = np.asarray(groups)
    x = {k:np.vstack([r['descriptors'][k] for r in rows]) for k in rows[0]['descriptors']}
    usable = np.isfinite(x['pred','clean','relative']).all(1)
    paired = usable & np.isfinite(x['gt','clean','relative']).all(1)
    reference = {f:x['gt','clean',f] for f in FEATURES}
    allpairs = {}
    settings = [(a,s,f) for a in KINDS for s in LIGHTS for f in FEATURES]
    cases = ('gt_all','gt_paired','pred_target_gt_neighbors_paired','pred_paired','pred_all_missing_incorrect')
    for rival in RIVALS:
        scope = np.flatnonzero((y==FOCUS)|(y==rival))
        pred = {k:np.full(n,np.nan) for k in settings}
        for held in np.unique(groups[scope]):
            test,ref = scope[groups[scope]==held],scope[groups[scope]!=held]
            for source,light,feat in settings:
                clean = reference[feat]
                ri = ref[np.isfinite(clean[ref]).all(1)]
                ti = test[np.isfinite(x[source,light,feat][test]).all(1)]
                sd = clean[ri].std(0)
                sd[sd<=1e-7] = 1
                d = np.sqrt(np.mean(((x[source,light,feat][ti,None]-clean[None,ri])/sd)**2,axis=-1))
                scores = []
                for c in (FOCUS,rival):
                    rg = np.unique(groups[ri[y[ri]==c]])
                    require(len(rg)>=3,'Terlalu sedikit kelompok referensi')
                    dd = np.stack([d[:,(groups[ri]==g)&(y[ri]==c)].mean(1) for g in rg],axis=1)
                    scores.append(np.sort(dd,axis=1)[:,:3].mean(1))
                pred[source,light,feat][ti] = np.where(scores[0]<scores[1],1.,np.where(scores[0]>scores[1],0.,.5))
        pair = {}
        for case in cases:
            source = 'gt' if case.startswith('gt') else ('pred_target_gt_neighbors' if case.startswith('pred_target_gt_neighbors') else 'pred')
            pair[case] = {}
            for s in LIGHTS:
                pair[case][s] = {}
                for f in FEATURES:
                    # Paired cases use the same usable predicted masks, not a different subset for each feature.
                    eval_ids = scope[paired[scope]] if case.endswith('_paired') else scope
                    z = pred[source,s,f]
                    vals = []
                    for c in (FOCUS,rival):
                        ii = eval_ids[y[eval_ids]==c]
                        hit = np.nan_to_num(z[ii] if c==FOCUS else 1-z[ii],nan=0.)
                        vals.append(float(np.mean([hit[groups[ii]==g].mean() for g in np.unique(groups[ii])])) if len(ii) else None)
                    pair[case][s][f] = {'balanced':(vals[0]+vals[1])/2 if None not in vals else None,
                        'target_recall':vals[0],'rival_recall':vals[1],'n':len(eval_ids)}
        allpairs[names[rival]] = pair
    macro = {}
    for case in cases:
        macro[case] = {}
        for f in FEATURES:
            by_light = {}
            for s in LIGHTS:
                v = [p[case][s][f]['balanced'] for p in allpairs.values()]
                by_light[s] = float(np.mean(v)) if None not in v else None
            stress = [by_light[s] for s in LIGHTS[1:]]
            macro[case][f] = {'clean':by_light['clean'],'mean_lighting':float(np.mean(stress)) if None not in stress else None,
                             'worst_lighting':min(stress) if None not in stress else None,'by_light':by_light}
    return allpairs,macro,usable


def run(read, inventory, labels, names, predictor):
    import cv2
    import numpy as np

    selected = (FOCUS,*RIVALS)
    rows, pending = [], []
    img_count = 0
    def process(batch):
        expected = len(batch)
        results = predictor([cv2.cvtColor(entry[4],cv2.COLOR_RGB2BGR) for entry in batch])
        require(len(results)==expected,'Tidak semua gambar diprediksi')
        for (key,recs,small,points,tile,valid),res in zip(batch,results,strict=True):
            boxes = res.boxes.xyxy.cpu().numpy()
            pred = (res.masks.data.cpu().numpy()>0 if res.masks is not None else np.zeros((0,640,640),bool))
            require(pred.shape==(len(boxes),640,640),'Koordinat mask prediksi berbeda dari input 640')
            truth_boxes = np.array([[*p.min(0),*p.max(0)] for p in points],dtype='float32')
            match = match_boxes(truth_boxes,boxes)
            gt = np.zeros((len(points),640,640),'uint8')
            for j,p in enumerate(points): cv2.fillPoly(gt[j],[np.rint(p).astype('int32')],1)
            gt = gt.astype(bool)
            for j,c in enumerate(recs):
                if c not in selected: continue
                low,high = truth_boxes[j,:2],truth_boxes[j,2:]
                if j in match:
                    candidate = boxes[match[j][0]]
                    low = np.minimum(low,candidate[:2])
                    high = np.maximum(high,candidate[2:])
                x0,y0 = np.maximum(valid[:2],np.floor(low-6)).astype(int)
                x1,y1 = np.minimum(valid[2:],np.ceil(high+7)).astype(int)
                sl = np.s_[y0:y1,x0:x1]
                gt_other = np.delete(gt,j,axis=0).any(0)
                regions = {'gt':(gt[j][sl],gt_other[sl])}
                iou,mask_iou = None,None
                if j in match:
                    a,iou = match[j]
                    regions['pred'] = (pred[a][sl],np.delete(pred,a,axis=0).any(0)[sl])
                    regions['pred_target_gt_neighbors'] = (pred[a][sl],gt_other[sl])
                    mask_iou = float((gt[j]&pred[a]).sum()/max(1,(gt[j]|pred[a]).sum()))
                desc = {}
                for k in KINDS:
                    for scenario in LIGHTS:
                        v = describe(tile[sl],*regions[k],scenario) if k in regions else (np.full(16,np.nan),np.full(15,np.nan))
                        for f,z in zip(FEATURES,v): desc[k,scenario,f] = z
                rows.append({'image':key,'instance':j,'class_id':c,'texture_crop':small[j],'box_iou':iou,
                             'mask_iou':mask_iou,'descriptors':desc})
    for label in labels:
        rec = [l.split() for l in verified(read,label,inventory[label]).decode().splitlines() if l.strip()]
        cids = [int(r[0]) for r in rec]
        if not any(c in selected for c in cids): continue
        img_key = 'train/images/'+Path(label).with_suffix('.jpg').name
        image = cv2.imdecode(np.frombuffer(verified(read,img_key,inventory[img_key]),np.uint8),cv2.IMREAD_COLOR)
        require(image is not None,f'JPEG gagal dibaca: {img_key}')
        rgb = cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
        gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        h,w = gray.shape
        polys = [np.array(r[1:],dtype='float32').reshape(-1,2) for r in rec]
        tile,pts,valid = make_sample(rgb,polys)
        small = {}
        for j,c in enumerate(cids):
            if c not in selected: continue
            p = polys[j]*[w,h]
            low,high = p.min(0),p.max(0)
            p = cv2.getRectSubPix(gray,tuple(int(v+24) for v in high-low),tuple((low+high)/2))
            small[j] = cv2.resize(p,(64,64),interpolation=cv2.INTER_AREA).astype('float32')
        pending.append((Path(img_key).name,cids,small,pts,tile,valid))
        img_count += 1
        if len(pending)==8:
            process(pending)
            pending = []
            if img_count%32==0: print(f'RGB mask: {img_count}/125 gambar train B',flush=True)
    if pending: process(pending)
    require(img_count==125 and len(rows)==415,'Inventaris kelas target/pesaing berbeda')
    parents = list(range(len(rows)))
    def find(i):
        while parents[i]!=i:
            parents[i]=parents[parents[i]]
            i=parents[i]
        return i
    for i,r in enumerate(rows):
        for j,q in enumerate(rows[:i]):
            close = r['image']==q['image']
            if not close and r['class_id']==q['class_id']:
                a,b = r['texture_crop'],q['texture_crop']
                close = min(cv2.matchTemplate(a,b[4:-4,4:-4],cv2.TM_CCOEFF_NORMED).max(),
                            cv2.matchTemplate(b,a[4:-4,4:-4],cv2.TM_CCOEFF_NORMED).max())>=.90
            if close:
                a,b=find(i),find(j)
                parents[max(a,b)]=min(a,b)
    groups = [find(i) for i in range(len(rows))]
    pairs,macro,usable = evaluate(rows,names,groups)
    coverage = {}
    for c in selected:
        indexes = [i for i,r in enumerate(rows) if r['class_id']==c]
        ious = [rows[i]['mask_iou'] for i in indexes if rows[i]['mask_iou'] is not None]
        coverage[names[c]] = {'objects':len(indexes),'box_matched':len(ious),'usable_predicted_mask':sum(bool(usable[i]) for i in indexes),
            'appearance_groups':len({groups[i] for i in indexes}),'median_mask_iou':float(np.median(ious)) if ious else None}
    return {'checkpoint_sha256':RGB_SHA,'split':'train_B','images':img_count,'coverage':coverage,'macro':macro,'pairs':pairs,
            'objects':[{k:v for k,v in r.items() if k not in ('texture_crop','descriptors')}|{'group':g,'usable_predicted_mask':bool(u)}
                       for r,g,u in zip(rows,groups,usable,strict=True)],'box_match_iou':.5,'confidence':.25,
            'protocol_note':'RGB was trained on B. No detector generalization claim. Clean GT reference groups; held-out group only is perturbed. Lighting perturbs descriptor pixels after mask prediction, not detector outputs. GT/predicted box union defines a shared diagnostic crop. Unusable masks are counted as incorrect in pred_all_missing_incorrect.',
            'training_executed':False,'validation_C_accessed':False,'test_A_accessed':False}


def main():
    inp,work = Path('/kaggle/input'),Path('/kaggle/working')
    require(inp.is_dir() and work.is_dir(),'Jalankan sel ini di Kaggle.')
    with ExitStack() as stack:
        ckpt,read,inventory,labels,names,source = inputs(stack,inp,work,CHECKPOINT_OVERRIDE,DATA_OVERRIDE)
        try: version = importlib.metadata.version('ultralytics')
        except importlib.metadata.PackageNotFoundError: version = None
        if version!='8.4.96':
            result = subprocess.run([sys.executable,'-m','pip','install','-q','ultralytics==8.4.96'],capture_output=True,text=True)
            require(result.returncode==0,f'Install Ultralytics gagal; cek Internet Kaggle. {result.stderr[-2000:]}')
        sys.path.insert(0,str(source))
        import torch,ultralytics
        require(ultralytics.__version__=='8.4.96','Restart session: Ultralytics versi lain sudah terimpor')
        require(torch.cuda.is_available(),'Pilih Accelerator GPU di Kaggle. Audit ini tidak memakai CPU sebagai fallback.')
        import coffee_detector
        # Existing SHAPECOEF1 setup imports the same package; different cached code is not accepted.
        module_root = Path(coffee_detector.__file__).resolve().parent
        for file in ('auliya_frequency_model.py','experiments/run_auliya_shape_coeff.py'):
            require(sha(module_root/file)==sha(source/'coffee_detector'/file),'Restart session: kode paket berbeda')
        y = ultralytics.YOLO(str(ckpt),task='segment')
        require(getattr(y.model,'frequency_arm',None)=='RGB' and y.ckpt.get('epoch')==49,'Bukan RGB epoch 50')
        def predict(images):
            return y.predict(images,imgsz=640,rect=False,device='0',conf=.25,max_det=300,retina_masks=True,verbose=False)
        result = run(read,inventory,labels,names,predict)
    path = work/'shape_train_b_rgb_mask_audit.json'
    with TemporaryDirectory(dir=work) as tmp:
        p = Path(tmp)/path.name
        p.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
        os.replace(p,path)
    print('COVERAGE:',json.dumps(result['coverage'],indent=2))
    print('ACCURACY:',json.dumps(result['macro'],indent=2))
    print('SUMMARY:',path,'| TRAINING: False | C: False | A: False')


if __name__=='__main__':
    main()
