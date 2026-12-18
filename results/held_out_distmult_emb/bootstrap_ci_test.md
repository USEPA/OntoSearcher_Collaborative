# Bootstrap 95% CIs (test split, 13 relations, 2000 resamples)

Stratified bootstrap within each relation (positives and negatives resampled separately), macro-averaged over relations. The same resampled indices score both models, so the difference is paired. Percentile 95% intervals.

| Quantity | Estimate [95% CI] |
| --- | --- |
| R-GCN ROC-AUC | 0.879 [0.871, 0.886] |
| Degree baseline ROC-AUC | 0.752 [0.742, 0.763] |
| **Difference (R-GCN − degree), ROC-AUC** | **0.127 [0.115, 0.139]** |
| R-GCN AP | 0.870 [0.861, 0.879] |
| Degree baseline AP | 0.701 [0.692, 0.712] |
| **Difference, AP** | **0.169 [0.156, 0.181]** |

Bootstrap resamples in which the degree baseline matched or beat the R-GCN: 0.0000 (ROC-AUC), 0.0000 (AP).
