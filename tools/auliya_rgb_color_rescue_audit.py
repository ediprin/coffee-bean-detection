"""Train-B-only RGB queue diagnostic. No detector or classifier is trained."""

from collections import Counter
from contextlib import ExitStack
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from auliya_rgb_mask_probe_cell import FOCUS, RIVALS, RGB_SHA, describe, inputs, make_sample, match_boxes, require, sha, verified
from auliya_rgb_low_conf_mask_probe import FLOOR, OPERATING_CONF, EXPECTED_BASE, unique_low_boxes


QUEUE_SIZE, DEDUP_IOU = 5, .70
SELECTED = (FOCUS,*RIVALS)
CONTROLS = ('score_queue_native', 'dedup_queue_native', 'dedup_queue_raw_lab', 'dedup_queue_relative')
CHECKPOINT_OVERRIDE = None
DATA_OVERRIDE = None


def overlaps(a,b):
    import numpy as np

    inter=np.maximum(0,np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2])).prod(2)
    aa,bb=(np.maximum(0,z[:,2:]-z[:,:2]).prod(1) for z in (a,b))
    return inter/np.maximum(aa[:,None]+bb[None,:]-inter,1e-9)


def dedup_queue(low,ordered,high,budget=QUEUE_SIZE,threshold=DEDUP_IOU):
    """Greedy class-agnostic gate; keep existing high-confidence outputs unchanged."""
    import numpy as np

    kept=[]
    for i in ordered:
        existing=np.concatenate((high,low[kept]),axis=0)
        if len(existing) and (overlaps(low[i:i+1],existing)>=threshold).any(): continue
        kept.append(i)
        if len(kept)==budget: break
    return kept


def append_stats(gt,classes,high,high_labels,add):
    """Class-7 detection accounting with all original high-confidence decisions protected."""
    import numpy as np

    targets=np.flatnonzero(classes==FOCUS)
    high_ids=np.flatnonzero(high_labels==FOCUS)
    baseline=match_boxes(gt[targets],high[high_ids])
    missing=[i for i in range(len(targets)) if i not in baseline]
    gained=match_boxes(gt[targets[missing]],add)
    used={idx for idx,_ in gained.values()}
    gains=[int(targets[missing[g]]) for g in gained]
    hit_target=(overlaps(gt[targets],add)>=.5).any(0)
    hit_other=(overlaps(gt[classes!=FOCUS],add)>=.5).any(0)
    out=Counter(targets=len(targets),baseline_tp=len(baseline),baseline_fp=len(high_ids)-len(baseline),
                additions=len(add),added_tp=len(gained),added_fp=len(add)-len(gained))
    for i in range(len(add)):
        if i in used: continue
        key='added_fp_duplicate_target' if hit_target[i] else ('added_fp_other_class' if hit_other[i] else 'added_fp_no_match')
        out[key]+=1
    return dict(out),gains


def class_distances(query,features,labels,groups,held_groups):
    """Fixed nearest-three-group score with reference-only scaling; no parameter fitting."""
    import numpy as np

    if not np.isfinite(query).all(): return None
    index=np.flatnonzero(np.isfinite(features).all(1)&~np.isin(groups,list(held_groups)))
    if not len(index): return None
    refs=features[index]; std=refs.std(0); std[std<=1e-7]=1.
    d=np.sqrt(np.mean(((refs-query)/std)**2,axis=1)); scores={}
    for c in SELECTED:
        ok=labels[index]==c; cluster=np.unique(groups[index][ok])
        if len(cluster)<3: return None
        ds=sorted(float(d[ok&(groups[index]==g)].mean()) for g in cluster)
        scores[c]=float(np.mean(ds[:3]))
    return scores


def groups_from_appearance(rows):
    import cv2
    import numpy as np

    parents=list(range(len(rows)))
    def find(i):
        while parents[i]!=i:
            parents[i]=parents[parents[i]]
            i=parents[i]
        return i
    for i,row in enumerate(rows):
        for j,other in enumerate(rows[:i]):
            near=row['image']==other['image']
            if not near and row['class']==other['class']:
                a,b=row['patch'],other['patch']
                near=min(cv2.matchTemplate(a,b[4:-4,4:-4],cv2.TM_CCOEFF_NORMED).max(),
                         cv2.matchTemplate(b,a[4:-4,4:-4],cv2.TM_CCOEFF_NORMED).max())>=.90
            if near:
                a,b=find(i),find(j)
                parents[max(a,b)]=min(a,b)
    return np.array([find(i) for i in range(len(rows))])


def gt_image(read, inventory, key):
    import cv2
    import numpy as np

    lines=[r.split() for r in verified(read,key,inventory[key]).decode().splitlines() if r.strip()]
    classes=np.array([int(r[0]) for r in lines])
    if not np.isin(classes,SELECTED).any(): return None
    image='train/images/'+Path(key).with_suffix('.jpg').name
    bgr=cv2.imdecode(np.frombuffer(verified(read,image,inventory[image]),'uint8'),cv2.IMREAD_COLOR)
    require(bgr is not None,f'JPEG gagal dibaca: {image}')
    coords=[np.array(r[1:],dtype='float32').reshape(-1,2) for r in lines]
    square,pts,valid=make_sample(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB),coords)
    boxes=np.array([[*p.min(0),*p.max(0)] for p in pts],dtype='float32')
    masks=np.zeros((len(pts),640,640),'uint8')
    for i,p in enumerate(pts): cv2.fillPoly(masks[i],[np.rint(p).astype('int32')],1)
    return Path(image).name,square,boxes,masks.astype(bool),classes,valid,bgr,coords


def candidate_desc(tile,mask,neighbors,box,valid):
    import numpy as np

    x0,y0=np.maximum(valid[:2],np.floor(box[:2]-6)).astype(int)
    x1,y1=np.minimum(valid[2:],np.ceil(box[2:]+7)).astype(int)
    sl=np.s_[y0:y1,x0:x1]
    return describe(tile[sl],mask[sl],neighbors[sl],'clean')


def run(read, inventory, labels, names, predict):
    import cv2
    import numpy as np
    from scipy.ndimage import binary_dilation as dilate,binary_erosion as erode

    references,scenes=[],[]
    baseline_coverage=Counter()
    for key in labels:
        item=gt_image(read,inventory,key)
        if item is None: continue
        name,tile,gt,gt_masks,classes,valid,bgr,coords=item
        gray=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY); h,w=gray.shape
        for j,c in enumerate(classes):
            if c not in SELECTED: continue
            mask=gt_masks[j]; other=np.delete(gt_masks,j,0).any(0)
            desc=candidate_desc(tile,mask,other,gt[j],valid)
            xy=coords[j]*[w,h]; lo,hi=xy.min(0),xy.max(0)
            patch=cv2.getRectSubPix(gray,tuple(int(v+24) for v in hi-lo),tuple((lo+hi)/2))
            patch=cv2.resize(patch,(64,64),interpolation=cv2.INTER_AREA).astype('float32')
            references.append({'image':name,'gt_index':j,'class':int(c),'patch':patch,'features':desc})
        frame=cv2.cvtColor(tile,cv2.COLOR_RGB2BGR)
        high=predict(frame,OPERATING_CONF)
        hb=high.boxes.xyxy.cpu().numpy(); hc=high.boxes.cls.cpu().numpy().astype(int)
        hmask=high.masks.data.cpu().numpy()>0 if high.masks is not None else np.zeros((0,640,640),bool)
        require(hmask.shape==(len(hb),640,640),'Unexpected baseline mask shape')
        for j,(i,_) in match_boxes(gt,hb).items():
            if classes[j] not in SELECTED: continue
            others=np.delete(hmask,i,0).any(0)
            lo=np.minimum(gt[j,:2],hb[i,:2]); hi=np.maximum(gt[j,2:],hb[i,2:]); x,y=np.maximum(valid[:2],np.floor(lo-6)).astype(int)
            x1,y1=np.minimum(valid[2:],np.ceil(hi+7)).astype(int); sl=np.s_[y:y1,x:x1]
            curr=hmask[i][sl]; ring=dilate(curr,iterations=4)&~dilate(curr|others[sl])
            if erode(curr).sum()>=8 and ring.sum()>=8: baseline_coverage[int(classes[j])]+=1
        low=predict(frame,FLOOR)
        lb=low.boxes.xyxy.cpu().numpy(); lc=low.boxes.cls.cpu().numpy().astype(int); conf=low.boxes.conf.cpu().numpy()
        ordered=unique_low_boxes(lb,conf,hb)
        naive=ordered[:QUEUE_SIZE]; dedup=dedup_queue(lb,ordered,hb)
        masks=low.masks.data[dedup].cpu().numpy()>0 if dedup else np.zeros((0,640,640),bool)
        require(masks.shape==(len(dedup),640,640),'Unexpected low-confidence mask shape')
        high_other=hmask.any(0)
        desc=[candidate_desc(tile,masks[i],high_other|np.delete(masks,i,0).any(0),lb[j],valid)
              for i,j in enumerate(dedup)]
        scenes.append({'image':name,'gt':gt,'classes':classes,'hb':hb,'hc':hc,'lb':lb,'lc':lc,'conf':conf,
                       'naive':naive,'dedup':dedup,'features':desc})
        if len(scenes)%25==0: print(f'CACHE: {len(scenes)}/125 train B',flush=True)
    require(len(scenes)==125 and len(references)==415,'Inventaris train B berbeda')
    require(dict(baseline_coverage)==EXPECTED_BASE,f'Coverage mask baseline berubah: {dict(baseline_coverage)}')
    groups=groups_from_appearance(references)
    y=np.array([r['class'] for r in references]); X=[np.vstack([r['features'][j] for r in references]) for j in range(2)]
    scene_groups={}; lookup={}
    for j,r in enumerate(references):
        scene_groups.setdefault(r['image'],set()).add(int(groups[j]))
        lookup[(r['image'],r['gt_index'])]=int(groups[j])
    total={k:Counter() for k in CONTROLS}; effective_groups={k:set() for k in CONTROLS}; details=[]
    for r in scenes:
        held=scene_groups[r['image']]; lc=r['lc']; dedup,naive=r['dedup'],r['naive']
        keep={CONTROLS[0]:[i for i in naive if lc[i]==FOCUS],CONTROLS[1]:[i for i in dedup if lc[i]==FOCUS],
              CONTROLS[2]:[],CONTROLS[3]:[]}
        audited=[]
        for i,item in zip(dedup,r['features'],strict=True):
            entry={'index':i,'confidence':float(r['conf'][i]),'native_class':names[lc[i]],'scores':{}}
            # All three dedup arms see the same queue. Color is used only inside the frozen rival set.
            for j,key in enumerate(CONTROLS[2:]):
                score=class_distances(item[j],X[j],y,groups,held) if lc[i] in SELECTED else None
                rank=min(score,key=score.get) if score else None
                if rank==FOCUS and sum(s==score[FOCUS] for s in score.values())==1: keep[key].append(i)
                entry['scores'][key]=None if score is None else {names[c]:v for c,v in score.items()}
            audited.append(entry)
        baseline_geometry=match_boxes(r['gt'],r['hb'])
        missed=[i for i in range(len(r['gt'])) if i not in baseline_geometry]
        possible={}
        for label,indices in (('score_queue',naive),('dedup_queue',dedup)):
            recovered=match_boxes(r['gt'][missed],r['lb'][indices])
            possible[label]=sum(r['classes'][missed[j]]==FOCUS for j in recovered)
        scene={'image':r['image'],'dedup_candidates':len(dedup),'score_queue_candidates':len(naive),'arms':{},
               'new_target_geometric_before_rerank':{k:int(v) for k,v in possible.items()},'score_details':audited}
        for key,candidates in keep.items():
            row,gains=append_stats(r['gt'],r['classes'],r['hb'],r['hc'],r['lb'][candidates])
            total[key].update(row); effective_groups[key].update(lookup[(r['image'],i)] for i in gains)
            scene['arms'][key]={**row,'recovered_gt_indices':gains}
        details.append(scene)
    arms={}
    for k,n in total.items():
        tp,fp=n['baseline_tp']+n['added_tp'],n['baseline_fp']+n['added_fp']
        arms[k]={**n,'precision_at_append':tp/max(1,tp+fp),'recall_at_append':tp/n['targets'],
                 'added_precision':n['added_tp']/max(1,n['additions']),'appearance_groups_with_recovery':len(effective_groups[k])}
    relative=arms[CONTROLS[3]]
    deltas={k:{f:relative[f]-arms[k][f] for f in ('added_tp','added_fp','precision_at_append','recall_at_append')}
            for k in CONTROLS[:3]}
    return {'protocol':'auliya-rgb-train-b-color-rescue-audit-v1','checkpoint_sha256':RGB_SHA,'split':'train_B',
            'target':names[FOCUS],'images':len(scenes),'reference_objects':len(references),'queue_size':QUEUE_SIZE,
            'dedup_box_iou':DEDUP_IOU,'confidence_floor':FLOOR,'confidence_baseline':OPERATING_CONF,
            'baseline_coverage_reproduced':True,'arms':arms,'relative_minus_controls':deltas,'scenes':details,
            'new_target_geometric_before_rerank':{k:sum(s['new_target_geometric_before_rerank'][k] for s in details)
                                                 for k in ('score_queue','dedup_queue')},
            'queue_candidates_total':{k:sum(x[k] for x in details) for k in ('dedup_candidates','score_queue_candidates')},
            'boundary':'Train B descriptive audit, not mAP, not a validation or deployment claim. Existing high-confidence outputs unchanged. Query descriptors use predicted masks and nearby pixels without query GT. Clean annotation-mask reference crops exclude the entire query scene and near-duplicate group. No relabeling outside the fixed seven-class set.',
            'training_executed':False,'validation_C_accessed':False,'test_A_accessed':False}


def main():
    inp,work=Path('/kaggle/input'),Path('/kaggle/working')
    require(inp.is_dir() and work.is_dir(),'Jalankan notebook ini di Kaggle.')
    with ExitStack() as stack:
        ckpt,read,inventory,labels,names,source=inputs(stack,inp,work,CHECKPOINT_OVERRIDE,DATA_OVERRIDE)
        try: version=importlib.metadata.version('ultralytics')
        except importlib.metadata.PackageNotFoundError: version=None
        if version!='8.4.96':
            p=subprocess.run([sys.executable,'-m','pip','install','-q','ultralytics==8.4.96'],capture_output=True,text=True)
            require(p.returncode==0,f'Install Ultralytics gagal, cek Internet Kaggle: {p.stderr[-2000:]}')
        sys.path.insert(0,str(source))
        import torch,ultralytics,coffee_detector
        require(torch.cuda.is_available() and ultralytics.__version__=='8.4.96','Butuh GPU Kaggle dan Ultralytics 8.4.96')
        current=Path(coffee_detector.__file__).resolve().parent
        require(sha(current/'auliya_frequency_model.py')==sha(source/'coffee_detector/auliya_frequency_model.py'),
                'Restart session: kode paket yang terimpor berbeda')
        model=ultralytics.YOLO(str(ckpt),task='segment')
        require(getattr(model.model,'frequency_arm',None)=='RGB' and model.ckpt.get('epoch')==49,'Bukan RGB epoch 50')
        def predict(img,conf):
            return model.predict(img,imgsz=640,rect=False,device='0',conf=conf,max_det=300,retina_masks=True,verbose=False)[0]
        report=run(read,inventory,labels,names,predict)
    out=work/'shape_train_b_rgb_color_rescue_audit.json'
    with TemporaryDirectory(dir=work) as tmp:
        raw=Path(tmp)/out.name
        raw.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8'); os.replace(raw,out)
    print('ARMS:',json.dumps(report['arms'],indent=2))
    print('RELATIVE MINUS CONTROLS:',json.dumps(report['relative_minus_controls'],indent=2))
    print('TARGET GEOMETRY:',report['new_target_geometric_before_rerank'])
    print('QUEUES:',report['queue_candidates_total'])
    print('SUMMARY:',out,'| TRAINING: False | C: False | A: False')


if __name__=='__main__':
    main()
