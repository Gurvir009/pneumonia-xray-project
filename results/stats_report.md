# Statistical analysis report

## 1. Test performance (mean +/- std over seeds, threshold 0.5)

| Variant | Seeds | Accuracy | Precision | Recall | Specificity | F1 | AUC | Params (M) | ms/img |
|---|---|---|---|---|---|---|---|---|---|
| A_baseline | 5 | 89.55 +/- 3.57 | 86.36 +/- 4.25 | 99.18 +/- 0.11 | 73.50 +/- 9.63 | 92.28 +/- 2.42 | 96.91 +/- 1.08 | 4.01 | 8.5 |
| B_cbam | 5 | 91.25 +/- 0.82 | 88.31 +/- 0.97 | 99.13 +/- 0.29 | 78.12 +/- 2.04 | 93.41 +/- 0.59 | 97.53 +/- 0.32 | 4.22 | 10.2 |
| C_cbam_fusion | 5 | 89.23 +/- 2.80 | 85.91 +/- 3.67 | 99.23 +/- 0.60 | 72.56 +/- 8.36 | 92.05 +/- 1.87 | 97.37 +/- 0.64 | 4.54 | 10.1 |
| D_plus_focal | 5 | 89.97 +/- 2.76 | 86.98 +/- 3.49 | 98.92 +/- 0.46 | 75.04 +/- 7.92 | 92.53 +/- 1.86 | 97.13 +/- 0.92 | 4.54 | 10.9 |
| E_full | 5 | 93.59 +/- 0.79 | 91.93 +/- 1.40 | 98.41 +/- 0.56 | 85.56 +/- 2.78 | 95.05 +/- 0.56 | 98.53 +/- 0.27 | 4.54 | 11.2 |

## 2. Bootstrap 95% confidence intervals (2000 resamples of the test images)

| Variant | Accuracy (%) | F1 (%) | AUC (%) |
|---|---|---|---|
| A_baseline | [87.50, 91.60] | [90.60, 93.92] | [95.48, 98.05] |
| B_cbam | [89.20, 93.30] | [91.78, 95.04] | [96.23, 98.55] |
| C_cbam_fusion | [87.12, 91.41] | [90.32, 93.79] | [95.95, 98.50] |
| D_plus_focal | [87.85, 92.02] | [90.85, 94.17] | [95.60, 98.37] |
| E_full | [91.89, 95.29] | [93.68, 96.39] | [97.57, 99.27] |

## 3. McNemar exact test: E_full vs other variants (seed-averaged predictions)

b = target correct & other wrong, c = target wrong & other correct.

| Compared with | b | c | p-value | p (Holm) | Significant (0.05) |
|---|---|---|---|---|---|
| A_baseline | 30 | 4 | 0.0000 | 0.0000 | yes |
| B_cbam | 24 | 3 | 0.0000 | 0.0000 | yes |
| C_cbam_fusion | 34 | 2 | 0.0000 | 0.0000 | yes |
| D_plus_focal | 30 | 3 | 0.0000 | 0.0000 | yes |

### Per-seed McNemar: E_full vs A_baseline

| Seed | b | c | p-value |
|---|---|---|---|
| 0 | 42 | 11 | 0.0000 |
| 1 | 15 | 8 | 0.2100 |
| 2 | 28 | 6 | 0.0002 |
| 3 | 65 | 6 | 0.0000 |
| 4 | 18 | 11 | 0.2649 |

## 4. Paired tests across seeds: E_full vs A_baseline (accuracy)

- Paired t-test over 5 seeds: t = 2.621, p = 0.0587
- Wilcoxon skipped: needs >= 6 seeds to be able to reach p < 0.05 (you have 5).
- Mean accuracy difference: +4.04 percentage points