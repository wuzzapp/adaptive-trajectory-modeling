# ETASR Submission Checklist

Use this checklist before uploading or converting the manuscript to the official ETASR Word template.

## Required replacements
- Replace all author placeholders in `main.tex`.
- Replace affiliations with official English institution names.
- Replace emails.
- Remove or keep the AI-use declaration according to the actual manuscript preparation history.
- Do not manually invent received/revised/accepted dates or DOI.

## Technical checks
- `main.tex` compiles on Overleaf using pdfLaTeX and BibTeX.
- Every figure referenced in `main.tex` exists in `figures/`.
- Figure captions are below figures.
- Table captions are above tables.
- Tables fit one column or are manually adjusted if Overleaf shows overflow.
- References are cited in order of appearance.
- OULAD is cited and the dataset availability statement is included.
- The GitHub repository does not contain raw OULAD CSV files.

## Scientific checks
- The novelty is stated as a unified temporal competency-aware framework, not simply as using machine learning.
- Early prediction claims use T1-T3 results, not only the full-course T4 result.
- Cluster labels are described as relative to discovered groups.
- S5 and S6 are discussed as interpretability/diagnostic components, not as accuracy improvements.
- Limitations mention the proxy nature of the competency score and the retrospective nature of T4.

## Journal checks
- Confirm whether ETASR accepts LaTeX source or requires the final Word template.
- Check whether current ETASR rules require a minimum number of journal-specific citations.
- Add only relevant ETASR citations if needed.
- Check page length after compilation.
