BJAI EXPERIMENTAL RESULTS PACKAGE

Contents:
- figures/: separate 300-dpi PNG figures
- tables/BJAI_experimental_results_tables.xlsx: all result tables in worksheets
- tables/*.csv: individual tables for manuscript preparation
- BJAI_results_tables_and_figure_captions.docx: formatted tables, figure captions, and a concise Results interpretation

Important methodological notes:
1. Confusion matrices are from seed 0 only.
2. Exp1 summary metrics are reported as mean and SD in the supplied JSON; check the near-zero SD values and repetition protocol before publication.
3. The feature-subset experiment's best F1 is at 50 features; the best ROC-AUC is at 483 features.
4. Leave-one-type-out results are a distinct experiment and should not be conflated with the standard held-out test results.
5. ROC curves cannot be reconstructed from AUC values alone; raw prediction scores or per-sample probabilities are required.
