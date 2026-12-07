from pathlib import Path
import json,csv,platform
import torch,ultralytics,numpy as np
from ultralytics import YOLO
R=Path(__file__).resolve().parents[2]; O=Path(__file__).parent
p=R/'runs/detect/ppe_training/weights/best.pt'
c=torch.load(p,map_location='cpu',weights_only=False)
h=c['train_results']; fit=.1*np.array(h['metrics/mAP50(B)'])+.9*np.array(h['metrics/mAP50-95(B)'])
meta={'version':c.get('version'),'date':c.get('date'),'epoch_field':c.get('epoch'),'history_rows':len(h['epoch']),'best_weighted_epoch':int(np.argmax(fit)+1),'best_map_epoch':int(np.argmax(h['metrics/mAP50-95(B)'])+1),'train_args':c['train_args'],'train_metrics':c.get('train_metrics'),'runtime':{'python':platform.python_version(),'torch':torch.__version__,'ultralytics':ultralytics.__version__,'cuda':torch.cuda.is_available()}}
(O/'checkpoint_verified.json').write_text(json.dumps(meta,indent=2,default=str))
with (O/'checkpoint_history.csv').open('w',newline='') as f:
    w=csv.writer(f); w.writerow(h); w.writerows(zip(*h.values()))
model=YOLO(str(p))
m=model.val(data=str(R/'train/dataset.yaml'),split='test',imgsz=640,batch=8,device='cpu',workers=0,conf=.001,iou=.7,plots=False,verbose=False,project=str(O/'evaluation'),name='test_recheck',exist_ok=True)
rows=[]
for i,k in enumerate(m.box.ap_class_index): rows.append([model.names[int(k)],float(m.box.p[i]),float(m.box.r[i]),float(m.box.ap50[i]),float(m.box.ap[i])])
rows.append(['Overall',float(m.box.mp),float(m.box.mr),float(m.box.map50),float(m.box.map)])
with (O/'rechecked_test_metrics.csv').open('w',newline='') as f:
    w=csv.writer(f); w.writerow(['Class','Precision','Recall','AP50','AP50-95']);w.writerows(rows)
print(rows)
