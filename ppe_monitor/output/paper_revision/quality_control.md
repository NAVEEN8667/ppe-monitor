# Quality control

## Evidence and content

1. **Restricted words:** whole-word, case-insensitive checks found zero occurrences of `we`, `our`, `us`, `my`, `group`, or `project` in the manuscript preview. There are no first-person uses of `I`. A literal full-preview search finds three `I` tokens: section I, Table I's caption, and its cross-reference. These are the IEEE Roman numerals explicitly requested; claiming a literal zero would be inaccurate. With structural Roman labels excluded, all requested words have zero matches.
2. **Negative terms and stylistic phrases:** zero matches for the user's banned negative words and listed AI-style phrases, including `robust`, `seamless`, `furthermore`, `moreover`, and `state-of-the-art`. Matching is by complete words/phrases, not arbitrary substrings within names.
3. **Numbers:** all retained quantitative claims have source classifications in `numeric_evidence.md`. Detector metrics were freshly reproduced; dataset counts and split hashes were recomputed; archived secondary tables were re-read and explicitly labeled. This does not authenticate the independence of their ground truth or reproduce their historical hardware measurements.
4. **Figures/tables/equations:** one figure, five tables, and four numbered equations; every label is referenced, and no reference points to an undefined label. Captions are below the figure and above tables. Equation numbers are supplied by the equation environment.
5. **Citations:** eight citation keys, eight inline references, and eight BibTeX entries; no missing citation or uncited entry. Order follows first appearance. Retained references have primary verification sources linked in the audit. The inline bibliography is intentionally used for standalone compilation and has a matching `.bib` alternative.
6. **Terminology/tense:** standardized YOLO11s, AP versus mAP, worker-item status agreement, event-count suppression, and synthetic stage timing. Methods and recorded results use past tense; definitions and interpretation use present tense. Abbreviations are introduced on first substantive use. CPU evaluation and archived GPU timing are kept distinct.
7. **Similarity:** the narrative was rewritten rather than line-edited or copied. A normalized exact-sentence check found zero shared sentences of at least twelve words with the extracted source PDF. No external plagiarism database was used; this is not a guaranteed similarity percentage or assurance against every possible phrase overlap. Reference titles, technical names, required headings, and equations are conventional material.

## Structure and compilation

- Abstract: 200 whitespace-delimited words, single paragraph, no citations.
- Index terms: six.
- Required sections I-VII present; capital-letter subsections use IEEEtran defaults.
- The current `main.tex` compiled successfully with the desktop compiler after the final wording corrections.
- Missing-data markers: nine, intentionally retained. No unresolved-citation marker remains in the revised paper; optional original-reference flags are separately listed in `placeholders.md`.
- `quality_checks.json` records mechanical check outputs.

## Visual rendering

The final source also compiled with Tectonic 0.15.0 to a five-page PDF. All five rendered pages were inspected at readable resolution. The title, two columns, diagram, equations, captions, tables, and reference list fit without clipping or overlap. No overfull boxes or missing-character messages were reported. Tectonic reported underfull justification warnings and initial font substitutions; the rendered manuscript was checked for their visible effects. The resulting `main.pdf` is included for review. Page numbering is suppressed by the conference class default.

## Publication readiness

The document is a corrected IEEE-format draft with verified detector results. It is not certified ready for submission while provenance, independent event evaluation, and author/disclosure confirmations remain unresolved. The revision does not invent experiments, bibliographic entries, hardware, or permission records to fill those gaps.
