"""Check an editorial revision and generate the requested number inventory."""
from pathlib import Path
from collections import Counter
import re, json, hashlib, shutil, zipfile
import pymupdf

ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'output/pdf/ppe_ieee_journal'
before=(P/'main_before_author_voice.tex').read_text(encoding='utf-8')
after=(P/'main.tex').read_text(encoding='utf-8')

def blocks(text, env):
    return re.findall(r'\\begin\{'+env+r'\}[\s\S]*?\\end\{'+env+r'\}',text)

assert blocks(before,'equation')==blocks(after,'equation')
assert [b.replace('Archived total','Reported total') for b in blocks(before,'tabular')]==blocks(after,'tabular')
assert blocks(before,'thebibliography')==blocks(after,'thebibliography')
assert re.findall(r'\\cite\{[^}]+\}',before)==re.findall(r'\\cite\{[^}]+\}',after)

number_pattern=re.compile(r'(?<![\d.])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)*|\.\d+')
def numbers(text):return number_pattern.findall(text)
assert set(numbers(before))==set(numbers(after)), 'A numerical literal was introduced or lost'
assert re.findall(r'\\label\{[^}]+\}',before)==re.findall(r'\\label\{[^}]+\}',after)
assert 'Overfull' not in (P/'main.log').read_text(errors='replace')

def sections(text):
    text=text[text.index(r'\begin{document}'):]
    chunks=re.split(r'(\\begin\{abstract\}|\\section\*?\{[^}]+\}|\\begin\{thebibliography\}\{[^}]+\})',text)
    out={'Title and author details':chunks[0]}
    for i in range(1,len(chunks),2):
        header=chunks[i]
        name='Abstract' if 'abstract' in header else ('References' if 'thebibliography' in header else re.search(r'\{([^}]+)\}',header).group(1))
        out[name]=chunks[i+1]
    return out

oldsections=sections(before);newsections=sections(after)
word_re=re.compile(r'\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|twenty|thirty|hundred)\b',re.I)
report=['# Full-paper editorial revision and number check','',
        'The revised section text is in the accompanying PDF and main.tex. The prior PDF is preserved. This is an author-review version because the requested bracketed author prompts and implementation flags are visible.','',
        '## Changes and reasons','',
        '- Abstract and introduction: used direct descriptions and author voice; removed references to unseen draft artifacts.',
        '- Related work: kept claims and citations; replaced defensive transitions with direct descriptions.',
        '- Methodology: used concrete actions, preserved the equations and conditions, added design-choice prompts, and flagged implementation details.',
        '- Experimental setup: described what was evaluated directly; retained all parameter values and protocol details.',
        '- Results: preserved all results; removed references to earlier versions and comparisons the reader cannot inspect.',
        '- Section VI: consolidated scientific and deployment limitations without increasing the certainty of the results.',
        '- Conclusion and disclosure: stated the work directly using we; preserved tool roles and author responsibility.',
        '- Tables, equations, figures, bibliography, and citation numbering: numerical and technical content preserved. Table captions no longer refer to archived files; the total-row label reads Reported total.',
        '', '## Preservation checks','',
        '- All four displayed equations: exact LaTeX match.',
        '- All six tabular bodies: exact match after the text-only Archived total to Reported total relabeling.',
        '- All 23 bibliography entries and the citation-command sequence: exact match. Citation numbers are unchanged.',
        '- The set of numerical literals is identical across the before/after sources. Repetition counts may change when duplicate limitations are consolidated.',
        '- The two existing figure assets were reused without alteration.',
        '- No experiments were rerun and no new results were added in this editorial pass.',
        '', '## Number inventory by revised section','',
        'Every numerical literal is listed below with its occurrence count (x N). Decimal spelling is preserved. This includes equation constants/subscripts, model and software versions, table values, and bibliographic identifiers; it is deliberately broader than result values. Each listed value is unchanged from the original source. Number words are also listed; some uses of one are grammatical rather than measurements. Layout page numbers and the new editorial notes are excluded.', '']
for name,text in newsections.items():
    report+=['### '+name,'']
    counts=Counter(numbers(text))
    report+=['Numerical literals, unchanged: '+('; '.join(f'`{v}` x {c}' for v,c in counts.items()) if counts else 'none')+'.','']
    words=Counter(w.lower() for w in word_re.findall(text))
    report+=['Number words: '+('; '.join(f'{v} x {c}' for v,c in words.items()) if words else 'none')+'.','']
    previous=Counter(numbers(oldsections.get(name,'')))
    decreases={v:previous[v]-counts[v] for v in previous if previous[v]>counts[v]}
    increases={v:counts[v]-previous[v] for v in counts if counts[v]>previous[v]}
    if decreases or increases:
        report+=['Occurrence changes from the corresponding original section (values unchanged; consolidation/relocation only):',
                 '- Fewer occurrences: '+(str(decreases) if decreases else 'none'),
                 '- Additional occurrences: '+(str(increases) if increases else 'none'),'']
report+=['## Author prompts','']
for i,m in enumerate(re.finditer(r'\[(?:AUTHORS:|MOVE TO APPENDIX OR DELETE)[^\]]*\]',after),1):
    start=after.rfind('\n\n',0,m.start())
    context=after[start+2:m.start()].strip()
    report.append(f'{i}. {m.group(0)} Context: {context[-220:]}')
report+=['','These prompts require author input. Do not submit the marked PDF as a clean final manuscript. The revision does not establish a new Turnitin score.']
reportpath=ROOT/'output/pdf/ppe_author_revision_changes_and_numbers.md'
reportpath.write_text('\n'.join(report),encoding='utf-8')

pdf=pymupdf.open(P/'main.pdf')
render=ROOT/'tmp/pdfs/author_revision';render.mkdir(parents=True,exist_ok=True)
for i,page in enumerate(pdf):page.get_pixmap(matrix=pymupdf.Matrix(1.12,1.12)).save(str(render/f'page-{i+1}.png'))
final=ROOT/'output/pdf/ppe_final_author_revision.pdf';shutil.copy2(P/'main.pdf',final)
qa={'pages':len(pdf),'equations_unchanged':4,'tables_numerically_unchanged':6,
    'bibliography_entries_unchanged':23,'citation_sequence_unchanged':True,
    'numerical_literal_set_unchanged':True,'overfull_boxes':0,
    'author_prompts':after.count('[AUTHORS:'),'implementation_flags':after.count('[MOVE TO APPENDIX OR DELETE]'),
    'pdf_sha256':hashlib.sha256(final.read_bytes()).hexdigest()}
(P/'author_revision_checks.json').write_text(json.dumps(qa,indent=2))
with zipfile.ZipFile(ROOT/'output/pdf/ppe_author_revision_source.zip','w',zipfile.ZIP_DEFLATED) as z:
    for name in ['main.tex','main_before_author_voice.tex','author_revision_checks.json']:
        z.write(P/name,name)
    for name in ['architecture.pdf','geometry.pdf']:z.write(P/'figures'/name,'figures/'+name)
    z.write(reportpath,reportpath.name)
print(json.dumps(qa,indent=2))
