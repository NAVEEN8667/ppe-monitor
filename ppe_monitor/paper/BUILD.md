# Build Instructions for Overleaf

The LaTeX compilation toolchain (`pdflatex`, `latexmk`, etc.) is not installed in the local environment. To compile the final PDF manuscript, please use Overleaf or a similar LaTeX editor.

## Instructions
1. Create a new "Blank Project" on Overleaf.
2. Upload the following files and directories from the `paper/` directory to the root of your Overleaf project:
   - `main.tex`
   - `references.bib`
   - `figures/` (Ensure this contains the three latest panel figures from `results/`)
   - `tables/` (if any separate table files exist)
3. Set the compiler to **pdfLaTeX** (this is usually the default on Overleaf).

## Required Packages
The manuscript relies on the following standard LaTeX packages, which are pre-installed in TeX Live and Overleaf:
- `graphicx` (for figures)
- `amsmath`, `amssymb` (for math equations)
- `booktabs` (for tables)
- `cite` (for bibliography management)
- `hyperref` (for clickable links)
- `IEEEtran.cls` (the standard IEEE document class)

**Note:** The local compilation of the paper was NOT VERIFIED due to the missing toolchain.
