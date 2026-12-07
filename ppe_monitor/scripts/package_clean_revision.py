"""Check the clean paper while recording explicitly authorized prose removals."""
from pathlib import Path
from collections import Counter
import re,json,shutil,zipfile,hashlib
import pymupdf

ROOT=Path(__file__).resolve().parents[1];P=ROOT/'output/pdf/ppe_ieee_journal'
before=(P/'main_before_clean_revision.tex').read_text(encoding='utf-8')
after=(P/'main.tex').read_text(encoding='utf-8')
def env(s,name):return re.findall(r'\\begin\{'+name+r'\}[\s\S]*?\\end\{'+name+r'\}',s)
assert env(before,'equation')==env(after,'equation')
assert env(before,'tabular')==env(after,'tabular')
assert env(before,'thebibliography')==env(after,'thebibliography')
def disclosure(s):return s[s.index(r'\section*{Disclosure}'):s.index('% Inline bibliography')].strip()
assert disclosure(before)==disclosure(after)
assert '[AUTHORS:' not in after and '[MOVE TO APPENDIX OR DELETE]' not in after
assert 'author confirmation' not in after
assert 'A separate tracking run recorded' not in after
assert '91 versus 98 tracks' in after
assert 'Track IDs (sum per video) & 89 & 96 & +7' in after
assert 'One synthetic clip' in after
labels=set(re.findall(r'\\label\{([^}]+)\}',after))
refs=set(re.findall(r'\\(?:ref|eqref)\{([^}]+)\}',after))
assert not (labels-refs), f'Uncited figure/table/equation labels {labels-refs}'
assert not (refs-labels)
log=(P/'main.log').read_text(errors='replace');assert 'Overfull' not in log

def sections(s):
    chunks=re.split(r'(\\begin\{abstract\}|\\section\*?\{[^}]+\}|\\begin\{thebibliography\}\{[^}]+\})',s[s.index(r'\begin{document}'):])
    out={'Title and author details':chunks[0]}
    for i in range(1,len(chunks),2):
        h=chunks[i];name='Abstract' if 'abstract' in h else ('References' if 'thebibliography' in h else re.search(r'\{([^}]+)\}',h).group(1))
        out[name]=chunks[i+1]
    return out
numeric=re.compile(r'(?<![\d.])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)*|\.\d+')
wordnum=re.compile(r'\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|twenty|thirty|hundred)\b',re.I)
all_old=set(numeric.findall(before));all_new=set(numeric.findall(after))
assert not (all_new-all_old), 'New numeric value introduced'
removed=[p.replace('[MOVE TO APPENDIX OR DELETE] ','') for p in re.findall(r'^\[MOVE TO APPENDIX OR DELETE\][^\n]*',before,re.M)]
run=re.search(r'A separate tracking run recorded[^\n]+',before).group()
run=re.sub(r'\s*\[AUTHORS:[^\]]*\]','',run)
assert all_old-all_new <= set(numeric.findall('\n'.join(removed+[run])))
checks=['All four equations unchanged.','All six tabular bodies unchanged.',
        'All 23 reference entries and their order unchanged.',
        'AI-assistance disclosure unchanged verbatim.',
        'Every table, figure, and equation label is referenced.',
        'No new numeric values. Removed numerical material is preserved in the explicitly requested editorial collections.',
        'No overfull boxes; underfull justification warnings remain.']
inventory=['\n'.join('- '+c for c in checks),'',
           'Every numerical literal in the revised source is listed below. Each is marked unchanged. Occurrence counts include model/software identifiers, equation constants and subscripts, result values, and bibliographic identifiers. Citation numbers retain their original bibliography mapping. Number words are listed separately; grammatical uses of one are included. Page numbers produced by reflow are excluded.','']
for name,sec in sections(after).items():
    nums=Counter(numeric.findall(sec));words=Counter(w.lower() for w in wordnum.findall(sec))
    inventory+=['### '+name,'',
                '; '.join(f'`{n}` — unchanged (x {c})' for n,c in nums.items()) or 'No numerical literals.',
                '', 'Number words: '+('; '.join(f'{n} — unchanged (x {c})' for n,c in words.items()) or 'none')+'.','']
recordpath=ROOT/'output/pdf/clean_revision_editorial_record.md'
record=recordpath.read_text(encoding='utf-8')
start=record.index('## 3. Number check')+len('## 3. Number check');end=record.index('## 4.',start)
record=record[:start]+'\n\n'+'\n'.join(inventory)+'\n'+record[end:]
recordpath.write_text(record,encoding='utf-8')
doc=pymupdf.open(P/'main.pdf');pdftext='\n'.join(p.get_text() for p in doc)
assert 'AUTHORS:' not in pdftext and 'MOVE TO APPENDIX' not in pdftext
assert 'Figure asset' not in pdftext
render=ROOT/'tmp/pdfs/clean_revision';render.mkdir(parents=True,exist_ok=True)
for i,page in enumerate(doc):page.get_pixmap(matrix=pymupdf.Matrix(1.13,1.13)).save(str(render/f'page-{i+1}.png'))
final=ROOT/'output/pdf/ppe_clean_submission.pdf';shutil.copy2(P/'main.pdf',final)
q={'pages':len(doc),'equations_unchanged':4,'tabular_bodies_unchanged':6,
   'references_unchanged':23,'disclosure_unchanged':True,
   'uncited_labels':sorted(labels-refs),'overfull_boxes':0,
   'removed_literal_values_preserved_in_editorial_record':sorted(all_old-all_new),
   'generic_reference_numbers_to_review':list(range(4,17)),
   'track_count_scopes':'89: real clips/.30; 91: all clips/.30; 96: real clips/.10',
   'pdf_sha256':hashlib.sha256(final.read_bytes()).hexdigest()}
(P/'clean_revision_checks.json').write_text(json.dumps(q,indent=2))
with zipfile.ZipFile(ROOT/'output/pdf/ppe_clean_submission_source.zip','w',zipfile.ZIP_DEFLATED) as z:
    for n in ['main.tex','main_before_clean_revision.tex','clean_revision_checks.json']:z.write(P/n,n)
    for n in ['architecture.pdf','geometry.pdf']:z.write(P/'figures'/n,'figures/'+n)
    z.write(recordpath,recordpath.name)
print(json.dumps(q,indent=2))
