"""Validate the final manuscript and package only the current submission assets."""
from pathlib import Path
import re, json, csv, shutil, zipfile, hashlib
import pymupdf

ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'output/pdf/ppe_ieee_journal'
tex=(P/'main.tex').read_text(encoding='utf-8')
body=tex.split(r'\begin{thebibliography}')[0]
# Explicit escaping below ensures literal TeX commands are matched.
keys=[k for c in re.findall(r'\\cite\{([^}]+)\}',tex) for k in c.split(',')]
bib=re.findall(r'\\bibitem\{([^}]+)\}',tex)
labels=set(re.findall(r'\\label\{([^}]+)\}',tex))
refs=set(re.findall(r'\\(?:ref|eqref)\{([^}]+)\}',tex))
assert list(dict.fromkeys(keys))==bib
assert not (refs-labels)
assert 'DATA NEEDED' not in tex and 'VERIFY CITATION' not in tex
assert '10.1109/CVPR.2019.00672' not in tex
rows=list(csv.DictReader((P/'evidence/controlled_ablation/metrics.csv').open()))
for row in rows:
    assert int(row['TP'])+int(row['FN'])==126
    assert int(row['TN'])+int(row['FP'])==10
    assert int(row['matched_workers'])==68
    assert f"{float(row['recall']):.2f}" in tex
    assert f"{float(row['F1']):.2f}" in tex
for key in ['0.9173','0.8656','0.9223','0.5953','0.9166','0.8645','0.9229','0.5951']:
    assert key in tex
video=list(csv.DictReader((P/'evidence/video_conf_compare/summary.csv').open()))
real={}
for threshold in ['0.3','0.1']:
    rr=[x for x in video if x['confidence']==threshold and not x['video'].startswith('gemini_')]
    real[threshold]={k:sum(int(x[k]) for x in rr) for k in ['frames','unique_tracks','opened_events','track_fragmentations']}
assert real['0.3']==dict(frames=1130,unique_tracks=89,opened_events=53,track_fragmentations=117)
assert real['0.1']==dict(frames=1130,unique_tracks=96,opened_events=55,track_fragmentations=98)
log=(P/'main.log').read_text(errors='replace')
assert 'Overfull' not in log
doc=pymupdf.open(P/'main.pdf');pdftext='\n'.join(page.get_text() for page in doc)
assert len(doc)==8
assert 'Figure asset' not in pdftext
assert '10.1109/ICCV.2019.00667' in pdftext
qa={'pages':len(doc),'figures':len(re.findall(r'\\begin\{figure\*?\}',tex)),
    'tables':len(re.findall(r'\\begin\{table\*?\}',tex)),'references':len(bib),
    'citation_order_pass':True,'undefined_references':sorted(refs-labels),'overfull_boxes':0,
    'number_checks':'detector values, controlled ablation and real-video aggregates passed',
    'controlled_ablation':rows,'real_video_aggregates':real,
    'restricted_prose_terms':re.findall(r'\b(?:we|our|us|my|group|project)\b',body,flags=re.I),
    'prohibited_phrases':[x for x in ['implementation audit','rather than','remains to be established','does not establish'] if x in body.lower()],
    'pdf_sha256':hashlib.sha256((P/'main.pdf').read_bytes()).hexdigest()}
(P/'quality_checks.json').write_text(json.dumps(qa,indent=2))
(P/'paper_preview.txt').write_text(pdftext,encoding='utf-8')
final=ROOT/'output/pdf/ppe_final_submission.pdf';shutil.copy2(P/'main.pdf',final)
with zipfile.ZipFile(ROOT/'output/pdf/ppe_final_submission_source.zip','w',zipfile.ZIP_DEFLATED) as z:
    for name in ['main.tex','submission_notes.md','quality_checks.json','rechecked_test_metrics.csv','checkpoint_verified.json']:
        z.write(P/name,name)
    for name in ['architecture.pdf','geometry.pdf']:z.write(P/'figures'/name,'figures/'+name)
    for folder in ['controlled_ablation','video_conf_compare']:
        for file in (P/'evidence'/folder).glob('*'):
            if file.is_file():z.write(file,str(file.relative_to(P)))
    for name in ['metrics.csv','summary.json']:z.write(P/'evidence/dedup_eval'/name,'evidence/dedup_eval/'+name)
    z.write(ROOT/'scripts/eval_publication_ablation.py','scripts/eval_publication_ablation.py')
print(json.dumps({k:v for k,v in qa.items() if k not in ['controlled_ablation','real_video_aggregates']},indent=2))
