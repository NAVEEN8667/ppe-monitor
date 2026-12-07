from pathlib import Path
import csv, json, hashlib, collections, statistics, zipfile, pickletools
from PIL import Image, ImageOps, ImageDraw
from pypdf import PdfReader
import pypdfium2 as pdfium
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).parent
TMP=ROOT/'tmp/pdfs'
TMP.mkdir(parents=True,exist_ok=True)
inventory=[]
for p in ROOT.rglob('*'):
    if not p.is_file() or any(x in p.parts for x in ['.venv','.venv_gpu','.git','__pycache__','.pytest_cache','output','tmp']): continue
    inventory.append({'path':str(p.relative_to(ROOT)),'bytes':p.stat().st_size})
(OUT/'inventory.json').write_text(json.dumps(inventory,indent=2))
e={}
ds=ROOT/'ppe_monitor/train/data/ppe_dataset'
hashes={}; dh={}
def dhash(im):
    im=im.convert('L').resize((9,8),Image.Resampling.LANCZOS)
    v=list(im.getdata()); n=0
    for y in range(8):
        for x in range(8): n=(n<<1)|int(v[y*9+x]>v[y*9+x+1])
    return n
for split in ['train','val','test']:
    imgs=sorted((ds/'images'/split).glob('*.jpg')); labels=list((ds/'labels'/split).glob('*.txt'))
    cnt=collections.Counter()
    for p in labels:
        for row in p.read_text().splitlines():
            if row.strip(): cnt[int(row.split()[0])]+=1
    e[split]={'images':len(imgs),'labels':len(labels),'instances':dict(cnt)}
    hashes[split]={hashlib.md5(p.read_bytes()).hexdigest() for p in imgs}
    dh[split]=[]
    for p in imgs:
        with Image.open(p) as im: dh[split].append((p.name,dhash(im),dhash(ImageOps.mirror(im))))
e['exact_hash_overlap']={s:len(hashes['train']&hashes[s]) for s in ['val','test']}
for split in ['val','test']:
    pairs=[]
    for name,h,_ in dh[split]:
        dist,near=min((min((h-a).bit_count() if False else (h^a).bit_count(),(h^b).bit_count()),n) for n,a,b in dh['train'])
        pairs.append({'image':name,'distance':dist,'nearest_train':near})
    e[split+'_dhash_histogram']=dict(collections.Counter(p['distance'] for p in pairs))
    e[split+'_near_pairs']=[p for p in pairs if p['distance']<=3]
    with (OUT/(split+'_hash_pairs.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=pairs[0]); w.writeheader(); w.writerows(pairs)
for f in ['gt_association','gt_violations']:
    a=json.loads((ROOT/'data'/f'{f}.json').read_text()); e[f]={'records':len(a),'videos':dict(collections.Counter(x['video'] for x in a))}
    if f=='gt_association':
        ws=[w for x in a for w in x['workers']]; e[f]['workers']=len(ws); e[f]['nonoccluded']=sum(not w['occluded'] for w in ws);e[f]['statuses']={k:dict(collections.Counter(str(w[k]) for w in ws)) for k in ['helmet','vest','goggles','occluded']}
rows=list(csv.DictReader((ROOT/'runs/detect/ppe_training/results.csv').open()))
e['local_training_csv_rows']=len(rows)
e['metric_means']={k:statistics.mean(float(r[k]) for r in list(csv.DictReader((ROOT/'results/test_metrics.csv').open()))[:-1]) for k in ['Precision','Recall','mAP@50','mAP@50-95']}
e['checkpoint_sha256']=hashlib.sha256((ROOT/'runs/detect/ppe_training/weights/best.pt').read_bytes()).hexdigest()
(OUT/'evidence_verified.json').write_text(json.dumps(e,indent=2))
reader=PdfReader(ROOT/'ppe_2.pdf'); (TMP/'original.txt').write_text('\n'.join(p.extract_text() for p in reader.pages),encoding='utf8')
doc=pdfium.PdfDocument(str(ROOT/'ppe_2.pdf'))
thumbs=[]
for i in range(len(doc)):
    im=doc[i].render(scale=1.1).to_pil().convert('RGB'); im.save(TMP/f'original_{i+1}.png'); im.thumbnail((410,580)); thumbs.append(im)
sheet=Image.new('RGB',(1640,1200),'#aaaaaa')
for i,im in enumerate(thumbs): sheet.paste(im,((i%4)*410,(i//4)*600))
sheet.save(TMP/'original_contact.png')
print(json.dumps(e,indent=2))
