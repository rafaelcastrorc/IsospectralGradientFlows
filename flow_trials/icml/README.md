# LaTeX results

Include the fragments in a two-column manuscript. The preview is a standalone article for checking the tables. Keep the conference template and its margins in the submission. The preamble needs `booktabs` and `graphicx`.

```latex
% Main text
\input{results.tex}
\input{main_tables.tex}

% Supplement, after the references
\clearpage
\appendix
\section{Extended results}
\input{notes.tex}
\input{appendix.tex}
```

Use the paths relative to your main TeX file. The supplement covers the exploratory ranking, both training settings, clean validation, clean test, three transfers, pooled and size-specific noise results, the assignment ablation and ten validation starts. The registry tables cover all eligible methods. Size-specific tables also include diagnostic controls. The [numerical summary](../summary.csv) has raw hit counts and secondary metrics. The [paired comparisons](../paired.csv) report graph-clustered uncertainty.

Run `python flow_trials/icml/render.py` from the repository root to refresh the tables and ranking. Compile `preview.tex` twice with pdfLaTeX from this directory to resolve table references. The prose describes the archived December 12 run and needs review if the inputs change.
