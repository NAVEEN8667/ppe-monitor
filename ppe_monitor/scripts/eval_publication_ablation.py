"""Controlled score ablation using production assignment and cached detections."""
from pathlib import Path
import sys, json, csv, hashlib, contextlib, io
from unittest.mock import patch
import numpy as np
import cv2
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import utils.hungarian_assoc as assoc

OUT = ROOT / 'output/pdf/ppe_ieee_journal/evidence/controlled_ablation'
MODES = ['C', 'Z', 'A', 'CZ', 'CA', 'ZA', 'CZA']

def overlap(a, b):
    inter = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter
    return inter/union if union > 0 else 0

def score_for(mode):
    def score(key, item, person, pad):
        values = {'C': assoc._containment(item, assoc._padded_box(person, pad)),
                  'Z': assoc._zone_prior(key, item, person),
                  'A': assoc._horiz_inside(item, person)}
        return float(np.prod([values[k] for k in mode]))
    return score

def match_workers(refs, persons):
    # Maximize eligible match count, then IoU; dummy columns permit unmatched GT.
    scores = np.zeros((len(refs), len(persons)+len(refs)))
    for r, ref in enumerate(refs):
        for c, person in enumerate(persons):
            val = overlap(ref['box'], person['box'])
            if val >= .5: scores[r,c] = len(refs)+1+val
    rr, cc = linear_sum_assignment(-scores)
    return {r:c for r,c in zip(rr,cc) if c < len(persons) and scores[r,c] > 0}

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    weights = ROOT/'runs/detect/ppe_training/weights/best.pt'
    gt = json.loads((ROOT/'data/gt_association.json').read_text())
    model = YOLO(str(weights))
    cached = []
    for rec in gt:
        cap = cv2.VideoCapture(str(ROOT/'data/videos'/rec['video']))
        cap.set(cv2.CAP_PROP_POS_FRAMES, rec['frame_idx'])
        ok, frame = cap.read(); cap.release()
        if not ok: raise RuntimeError(f'Cannot read {rec["video"]}:{rec["frame_idx"]}')
        result = model.predict(frame, conf=.30, iou=.45, imgsz=640, device='cpu', verbose=False)[0]
        persons, items = [], []
        for b in result.boxes:
            name = model.names[int(b.cls.item())].lower()
            row = {'box':b.xyxy[0].tolist(), 'conf':float(b.conf.item())}
            if name == 'person': persons.append(row)
            elif name in ['helmet','vest','goggles','no-helmet']:
                items.append(dict(row, ppe_key=name.replace('-','_')))
        cached.append({'video':rec['video'],'frame_idx':rec['frame_idx'],
                       'refs':[w for w in rec['workers'] if not w['occluded']],
                       'persons':persons,'items':items})
    (OUT/'detections.json').write_text(json.dumps(cached,indent=2))
    rows=[]
    for mode in MODES:
        tp=fp=fn=tn=unknown=matched=workers_count=0
        for rec in cached:
            with contextlib.redirect_stdout(io.StringIO()):
                original = assoc.associate_hungarian(rec['persons'],rec['items'],.25,.10,40)
                with patch.object(assoc,'_score',score_for(mode)):
                    workers = assoc.associate_hungarian(rec['persons'],rec['items'],.25,.10,40)
            if mode == 'CZA': assert workers == original, 'Composite differs from production'
            matches=match_workers(rec['refs'],rec['persons'])
            matched+=len(matches);workers_count+=len(rec['refs'])
            for r, ref in enumerate(rec['refs']):
                pred = workers[matches[r]] if r in matches else {}
                for item in ['helmet','vest']:
                    val=pred.get(item)
                    if val is None: unknown+=1
                    positive=val is True
                    if ref[item] and positive: tp+=1
                    elif ref[item]: fn+=1
                    elif positive: fp+=1
                    else: tn+=1
        p=100*tp/(tp+fp) if tp+fp else 0
        r=100*tp/(tp+fn) if tp+fn else 0
        rows.append(dict(mode=mode,workers=workers_count,matched_workers=matched,TP=tp,FP=fp,FN=fn,TN=tn,
                         unknown=unknown,precision=p,recall=r,F1=2*p*r/(p+r) if p+r else 0))
    with (OUT/'metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    metadata={'threshold':.25,'min_height':40,'pad_top':.10,'confidence':.30,'iou':.45,
              'imgsz':640,'weights_sha256':hashlib.sha256(weights.read_bytes()).hexdigest(),
              'worker_matching':'one-to-one; eligible IoU >= .5; maximize count then overlap',
              'unknown_policy':'not predicted positive; positive GT counted as FN',
              'scope':'helmet/vest status on supplied non-occluded reference workers; unmatched predictions excluded',
              'rows':rows}
    (OUT/'summary.json').write_text(json.dumps(metadata,indent=2))
    print(json.dumps(rows,indent=2))

if __name__ == '__main__': main()
