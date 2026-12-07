# IEEE journal-style manuscript

The manuscript is eight pages in IEEEtran journal mode, with two figures and six tables. No specific journal has been selected; journal-specific submission requirements remain to be applied.

- `main.pdf`: compiled manuscript.
- `main.tex`: editable LaTeX source. Compile with the figures directory alongside it.
- `references.bib`: editable matching bibliography. The source uses an inline bibliography for direct compilation; do not enable both bibliography methods simultaneously.
- `paper_preview.txt`: searchable plain-text extraction of the final PDF; the PDF is authoritative for equations, tables, and layout.
- `figures/`: vector PDF and PNG figure assets.
- `placeholders.md`: nine unresolved evidence items retained outside the manuscript.
- `audit_report.md`: earlier full audit, retained as historical context; `change_log.md` records this revision.
- `figures_and_tables.md`: data provenance for all visual material.
- `quality_checks.json`: automated structural and wording checks.

## Validation

The final source compiled with the desktop compiler and Tectonic. All eight pages were rendered and inspected. No clipped content, overlapping labels, or overfull boxes remained; the compiler reported underfull justification warnings. The source contains two figures, six tables, and four equations, with citations resolving to the inline bibliography. The checked restricted prose terms produced zero matches; Roman section/table numbering and bibliographic initials are not first-person prose.

Figures 1 and 2 are original method diagrams. The event-count sweep is reported as a table, and the training-history plot was removed because its selected epoch was not recorded. Numerical results retain the available project provenance and the limitations listed in Section VI. Original prose was prepared for the revision; no external similarity-detection score is claimed.

This is a review draft. The marked evidence gaps must be resolved before it can be treated as submission-ready.
