# Revised manuscript package

Start with `audit_report.md`, then read `paper_preview.md` or open `main.tex` in the Codex LaTeX editor. The revised paper contains nine data-needed markers. It is not ready for submission until those are resolved or the scope is explicitly narrowed with appropriate evidence.

## Deliverables

- `audit_report.md`: 46 grouped claim findings, citation review, layout/style findings, and reproduction boundaries.
- `main.tex`: standalone IEEEtran conference manuscript with two-column layout, numbered equations, an architecture diagram, five tables, and numeric references.
- `main.pdf`: compiled five-page reading copy, visually checked on every page.
- `references.bib`: eight matching, verified bibliography entries.
- `paper_preview.md`: clean reading version with the same content, tables, equations, references, and placeholders.
- `placeholders.md`: all unresolved manuscript data items and optional verification flags for omitted original citations.
- `change_log.md`: corrections and reasons.
- `figures_and_tables.md`: included visuals and exact source columns for proposed additions.
- `numeric_evidence.md`, `quality_control.md`: provenance and delivery checks.

## Building

The desktop LaTeX compiler successfully compiled `main.tex`. The document uses `IEEEtran` in conference mode because no specific venue was supplied. The bibliography is embedded so the desktop's standalone compiler does not need additional files. `references.bib` is the matching editable BibTeX source.

For a conventional BibTeX workflow, replace the entire `thebibliography` environment in `main.tex` with:

```tex
\bibliographystyle{IEEEtran}
\bibliography{references}
```

Then run pdfLaTeX, BibTeX, pdfLaTeX, pdfLaTeX, or upload the sources to a standard IEEEtran-compatible editor. Do not keep both bibliography mechanisms active. The main document has no external figure dependencies.

## Verification evidence

`rechecked_test_metrics.csv` contains unrounded fresh results. `checkpoint_verified.json` and `checkpoint_history.csv` preserve extracted metadata and retained epoch history. `evidence_verified.json`, `test_hash_pairs.csv`, and `val_hash_pairs.csv` hold recount and hash-screen results. `quality_checks.json` records mechanical manuscript checks. `inventory.json` records repository file coverage, excluding environments and caches. The supporting scripts reproduce these checks; no private keys or model weights are included in the manuscript bundle.

The fresh inference run used the existing CPU environment. Archived association, event, and timing results were inspected but were not represented as fresh reruns or independent clinical/safety validation. Author and institution details were provisionally retained from the source manuscript.
