from pathlib import Path
import re,json,csv,collections
O=Path(__file__).parent; R=O.parents[1]
t=(O/'main.tex').read_text(encoding='utf8')
abstract=re.search(r'\\begin\{abstract\}(.*?)\\end\{abstract\}',t,re.S).group(1)
keys=re.findall(r'\\bibitem\{([^}]+)\}',t)
citations=[k.strip() for g in re.findall(r'\\cite\{([^}]+)\}',t) for k in g.split(',')]
refs={k:str(i+1) for i,k in enumerate(keys)}
labels=re.findall(r'\\label\{([^}]+)\}',t)
used=re.findall(r'\\(?:ref|eqref)\{([^}]+)\}',t)
tables={k:str(i+1) for i,k in enumerate(re.findall(r'\\label\{(tab:[^}]+)\}',t))}
romans=['I','II','III','IV','V','VI','VII']
table_refs={k:romans[int(v)-1] for k,v in tables.items()}
equations={k:str(i+1) for i,k in enumerate(re.findall(r'\\label\{(eq:[^}]+)\}',t))}
def basic(s):
    s=re.sub(r'\\cite\{([^}]+)\}',lambda m:', '.join('['+refs[k.strip()]+']' for k in m[1].split(',')),s)
    s=re.sub(r'\\eqref\{([^}]+)\}',lambda m:'('+equations[m[1]]+')',s)
    s=re.sub(r'\\ref\{([^}]+)\}',lambda m:table_refs.get(m[1],'1'),s)
    s=re.sub(r'\\needed\{([^}]+)\}',r'[DATA NEEDED: \1]',s)
    s=re.sub(r'\\(?:textit|emph|texttt|textbf|url)\{([^}]+)\}',r'\1',s)
    s=s.replace('\\%','%').replace('\\_','_').replace('~',' ').replace('``','“').replace("''",'”')
    s=s.replace('\\noindent','').replace('---','—').replace('--','–')
    return s.strip()
body=t[t.index('\\section{Introduction}'):t.index('% Inline bibliography')]
def table(m):
    s=m[0]; cap=re.search(r'\\caption\{([^}]+)\}',s)[1]; lab=re.search(r'\\label\{([^}]+)\}',s)[1]
    inn=re.search(r'\\begin\{tabular\}\{[^}]+\}(.*?)\\end\{tabular\}',s,re.S)[1]
    inn=re.sub(r'\\(?:toprule|midrule|bottomrule)','',inn)
    rows=[[basic(c) for c in row.strip().split('&')] for row in inn.split('\\\\') if row.strip()]
    return '\n\nTABLE '+table_refs[lab]+'. '+cap+'\n\n'+'\n'.join(['| '+' | '.join(rows[0])+' |','| '+' | '.join(['---']*len(rows[0]))+' |']+['| '+' | '.join(r)+' |' for r in rows[1:]])+'\n\n'
body=re.sub(r'\\begin\{table\}.*?\\end\{table\}',table,body,flags=re.S)
body=re.sub(r'\\begin\{figure\}.*?\\end\{figure\}', '\n\nFrame selection and resize → YOLO11s and ByteTrack → Spatial assignment and item states → Onset/clearance timers and event storage\n\nFig. 1. Implemented video processing stages. Worker identities connect spatial item states to temporal event records.\n\n',body,flags=re.S)
body=re.sub(r'\\begin\{equation\}(.*?)\\label\{([^}]+)\}\s*\\end\{equation\}',lambda m:'\n\n$$\n'+m[1].strip()+' \\tag{'+equations[m[2]]+'}\n$$\n\n',body,flags=re.S)
section=0;sub=0
def heading(m):
    global section,sub
    if m[1]=='section':
        if m[2]:return '## '+m[3]
        section+=1;sub=0;return '## '+romans[section-1]+'. '+m[3]
    sub+=1;return '### '+chr(64+sub)+'. '+m[3]
body=re.sub(r'\\(section|subsection)(\*?)\{([^}]+)\}',heading,body)
body=basic(body)
body=re.sub(r'\n{3,}','\n\n',body)
body=re.sub(r'^(#{2,3} .+)\n(?!\n)',r'\1\n\n',body,flags=re.M)
biblio=t[t.index('\\begin{thebibliography}') : t.index('\\end{thebibliography}')]
bibs=re.findall(r'\\bibitem\{([^}]+)\}(.*?)(?=\\bibitem|$)',biblio,re.S)
title=re.search(r'\\title\{([^}]+)\}',t)[1]
md='# '+title+'\n\nPraneetha R S\n\nDepartment of Computer Science and Engineering, Kongu Engineering College, Perundurai, India\n\n[DATA NEEDED: confirm author list, affiliation, and contact email]\n\n**Abstract—** '+basic(abstract)+'\n\n**Index Terms—** '+re.search(r'\\begin\{IEEEkeywords\}(.*?)\\end\{IEEEkeywords\}',t,re.S)[1].strip()+'\n\n'+body+'\n\n## References\n\n'+'\n\n'.join('['+refs[k]+'] '+basic(s) for k,s in bibs)+'\n'
(O/'paper_preview.md').write_text(md,encoding='utf8')
placeholders=list(dict.fromkeys(re.findall(r'\[DATA NEEDED: [^\]]+\]',md)))
missing='# Items to resolve before submission\n\nThe revised manuscript is an evidence-bounded draft, not an unconditional submission-ready paper. Resolve or explicitly delimit the following items.\n\n'+'\n\n'.join(f'{i+1}. {p}' for i,p in enumerate(placeholders))
missing+='\n\n## Original citations omitted from the revision\n\nNo [VERIFY CITATION] marker remains in the revised paper: all eight retained references have a primary verification source. If restoring omitted original references, resolve these audit flags:\n\n'
missing+='\n'.join('- '+x for x in re.findall(r'\[VERIFY CITATION: [^\]]+\]',(O/'audit_report.md').read_text(encoding='utf8')))
missing+='\n\nAssumptions: general IEEE conference format; author identity provisionally retained from the supplied PDF; existing code is documented rather than modified; archived secondary results are explicitly distinguished from the fresh detector evaluation.\n'
(O/'placeholders.md').write_text(missing,encoding='utf8')
# Whole-word checks exclude only Roman numbering for the substantive prose result.
prose=re.sub(r'^#{1,3} [IVX]+\. ','',md,flags=re.M)
prose=re.sub(r'TABLE [IVX]+\.','TABLE',prose)
prose=re.sub(r'Section [IVX]+\b','Section',prose)
prose=re.sub(r'Table [IVX]+\b','Table',prose)
banned=['we','our','us','I','my','group','project']
negative=['fails','failure','poor','bad','worst','weak','unfortunately','drawback','flaw','useless','problem with our','could not','unable to','not good enough','lacks']
phrases=['delve into','in the realm of','it is important to note','plays a crucial role',"in today's fast-paced world",'tapestry','landscape of','leverage','unlock','game-changer','cutting-edge','robust','seamless','comprehensive','furthermore','moreover','in conclusion','revolutionary','best ever','perfect','state-of-the-art']
def hits(text,words):return {w:len(re.findall(r'(?<!\w)'+re.escape(w)+r'(?!\w)',text,re.I)) for w in words if re.search(r'(?<!\w)'+re.escape(w)+r'(?!\w)',text,re.I)}
old=(R/'tmp/pdfs/original.txt').read_text(encoding='utf8')
def sentences(s):return {re.sub(r'\s+',' ',x).strip().lower() for x in re.split(r'(?<=[.!?])\s+',s) if len(x.split())>=12}
shared=sentences(old)&sentences(md)
q={'abstract_words':len(abstract.split()),'index_terms':6,'restricted_prose_hits':hits(prose,banned),'literal_full_preview_hits':hits(md,banned),'negative_hits':hits(prose,negative),'style_hits':hits(prose,phrases),'citation_keys':keys,'missing_citations':sorted(set(citations)-set(keys)),'uncited_references':sorted(set(keys)-set(citations)),'unreferenced_labels':sorted(set(labels)-set(used)),'undefined_labels':sorted(set(used)-set(labels)),'placeholders':len(placeholders),'exact_normalized_long_sentence_overlap_with_pdf':sorted(shared)}
(O/'quality_checks.json').write_text(json.dumps(q,indent=2),encoding='utf8')
print(json.dumps(q,indent=2))
