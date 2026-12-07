# Submission revision - 12 October 2026

The revised PDF is an eight-page IEEEtran journal-style system study. It is not tailored to a named journal. It contains two method figures, six tables, four numbered equations, and 23 references.

## Changes verified

- Re-ran seven controlled score conditions with cached detections, identical acceptance threshold 0.25, production assignment, one-to-one worker matching, and an exact composite-versus-production assertion. The metrics in `evidence/controlled_ablation/` supersede older prior-ablation and composite-diagnostic tables. All 68 reference workers matched; all rows have zero unknown item decisions.
- Kept detector metrics and dataset counts; clarified the historical detector runtime from checkpoint metadata and the runtime used for the new comparison.
- Separated six real-video totals from one synthetic clip. Described within-track gaps as heuristic counts and removed causal attribution to ByteTrack alone.
- Corrected CenterNet's conference, DOI, and page range; normalized IEEE pagination; cited all 23 references and ordered them by first appearance.
- Corrected retention wording to describe startup/session-start cleanup. No new claim of continuous retention enforcement is made.
- Added the binary assignment domain, tightened repeated prose, clarified the geometry caption, and balanced the last-page references.
- Preserved the current source's author spelling and corresponding-author designation. Authors must confirm that `Dharshini M E` is the intended author name; earlier user details described M.E. as a qualification.

## Author checks before actual submission

1. Confirm author names, affiliations, corresponding author, target journal, and that journal's template and disclosure requirements.
2. Confirm video permissions and provenance, especially the synthetic clip. Its filename alone is not adequate generation documentation.
3. Review limitations on independent worker/event labels, validation overlap, historical training provenance, and timing provenance. These limitations remain in the paper; a journal may require additional experiments.
4. Read and approve the corrected manuscript. No statement that all authors have already approved it is included.
5. Run Turnitin on this exact final PDF if required by the institution. Previous 14% similarity and 22% AI reports concern an older seven-page submission and cannot be reused as this version's scores.

The final PDF is a corrected manuscript for author review and submission preparation, not a guarantee of acceptance or any detector score. The inline bibliography in main.tex is authoritative; the older references.bib is not used by this build and is omitted from the source package.

Compilation uses Tectonic because latexmk is unavailable. Built-in editor compilation is also checked. The delivered PDF includes both actual figure assets; an isolated editor preview without supplementary files may use preview-only figure placeholders.
