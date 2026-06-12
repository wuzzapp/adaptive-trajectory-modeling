# Overleaf Upload Instructions

This folder is a self-contained ETASR-style draft LaTeX manuscript project for Overleaf. It follows the visual structure of the provided Engineering, Technology & Applied Science Research template as closely as possible in LaTeX. The official ETASR file is a Word template, so use this project as the ready manuscript source and verify final formatting against the journal's latest instructions.

## Files
- `main.tex`: ETASR-like two-column manuscript draft.
- `references.bib`: bibliography database.
- `figures/`: copied result figures used by the manuscript.

## Upload to Overleaf
1. Compress the contents of `overleaf_project/` into a ZIP file.
2. Upload the ZIP to Overleaf as a new project.
3. Set `main.tex` as the main file if Overleaf does not detect it automatically.
4. Compile with `pdfLaTeX`. The references are embedded in `main.tex`, so BibTeX is not required.

## Before Submission
- Replace placeholder author names, affiliations, and emails.
- Check ETASR's current Microsoft Word template requirements. This LaTeX version follows the visual structure closely, but ETASR may still require final Word formatting.
- Review citations and add ETASR references if required by the journal's current checklist. Do not add unrelated citations only to satisfy a count.
- Verify all figures are readable at final column width.
- The main manuscript intentionally uses five figures: architecture, feature-group comparison, early prediction, cluster projection, and SHAP summary.
- Keep the AI declaration only if it accurately describes your manuscript preparation process.
- Update received/revised/accepted dates and DOI only if instructed by the journal. Usually these are completed by the editorial office.
- Confirm that the OULAD data availability statement matches the dataset license and your repository contents.

## Main Manuscript Focus
- Technical framework architecture.
- Temporal feature engineering over T1-T4 windows.
- Competency-state construction and formula.
- Ablation results S1-S6.
- Early prediction experiments.
- Latent profile discovery.
- Uncertainty and error analysis.
- SHAP explainability.
- Rule-based adaptive decision logic.
