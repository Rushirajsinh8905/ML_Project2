# Results summary (auto-generated - every number below comes from the last training run)

## 1. Data and protocol
- File `bank-additional-full.csv`: 41,188 rows -> 41,176 after removing 12 duplicates; 19 input features; subscription rate 11.27%.
- `duration` removed (target leakage). Random stratified split: 34,999 development rows (5-fold stratified CV for tuning / selection) and 6,177 test rows used once.
- Subscription rate by time period (file order): see `figures/eda_time_drift.png`. Rate in the first 85% of rows vs last 15%: 6.5% vs 38.5%.

## 2. Model comparison (5-fold stratified CV on the development data)
| Model | CV PR-AUC | CV PR-AUC std | CV ROC-AUC | PR-AUC diff vs best | Paired p-value vs best | Verdict vs best |
|---|---|---|---|---|---|---|
| Random Forest | 0.4684 | 0.0104 | 0.7987 | 0.0000 | - | (best) |
| Gradient Boosting | 0.4666 | 0.0140 | 0.7970 | -0.0019 | 0.6575 | tied (p >= 0.05) |
| Neural Network (MLP) | 0.4521 | 0.0149 | 0.7905 | -0.0163 | 0.0293 | worse (p < 0.05) |
| Logistic Regression (L2) | 0.4505 | 0.0104 | 0.7900 | -0.0179 | 0.0079 | worse (p < 0.05) |
| Logistic Regression (L1) | 0.4505 | 0.0104 | 0.7902 | -0.0180 | 0.0099 | worse (p < 0.05) |
| LDA | 0.4460 | 0.0110 | 0.7862 | -0.0225 | 0.0177 | worse (p < 0.05) |
| Logistic Regression (L2) + PCA | 0.4424 | 0.0090 | 0.7871 | -0.0261 | 0.0014 | worse (p < 0.05) |
| Decision Tree | 0.4410 | 0.0090 | 0.7879 | -0.0275 | 0.0090 | worse (p < 0.05) |
| SVC | 0.4097 | 0.0326 | 0.7241 | -0.0588 | - | not comparable (subsample) |
| Naive Bayes (Gaussian) | 0.3867 | 0.0107 | 0.7715 | -0.0817 | 0.0001 | worse (p < 0.05) |
| Dummy (majority class) | 0.1127 | 0.0001 | 0.5000 | -0.3558 | 0.0000 | worse (p < 0.05) |

Selected (highest mean CV PR-AUC): **Random Forest**. Models statistically tied with it (Nadeau-Bengio corrected paired t-test, 5 folds - low power): Gradient Boosting. Treat the ranking among tied models as a tie, not a win.

## 3. Final model on the held-out test set (95% bootstrap CIs)
| Metric (tuned threshold) | Value | 95% CI |
|---|---|---|
| pr_auc | 0.4924 | [0.4533, 0.5307] |
| roc_auc | 0.8155 | [0.7959, 0.8337] |
| precision | 0.4825 | [0.4484, 0.5140] |
| recall | 0.5747 | [0.5391, 0.6086] |
| f1 | 0.5246 | [0.4943, 0.5535] |
| brier | 0.0749 | [0.0703, 0.0795] |

At the default threshold (0.5) test recall is 0.216 and precision 0.676; the F1-optimal threshold (0.265) gives recall 0.575, precision 0.483.

## 4. Choosing a threshold for the intended use (thresholds chosen on out-of-fold scores; metrics on the test set)
| Rule | Threshold | Clients flagged | Precision | Recall | F1 | Lift | Net gain per 100 clients (call-cost units) |
|---|---|---|---|---|---|---|---|
| F1-optimal (balanced) | 0.265 | 0.134 | 0.483 | 0.575 | 0.525 | 4.282 | 18.957 |
| Default threshold (0.5) | 0.500 | 0.036 | 0.676 | 0.216 | 0.327 | 5.997 | 8.548 |
| Precision >= 50% | 0.324 | 0.100 | 0.528 | 0.467 | 0.495 | 4.682 | 16.335 |
| Precision >= 60% | 0.411 | 0.055 | 0.640 | 0.312 | 0.419 | 5.681 | 12.077 |
| Precision >= 70% | 0.525 | 0.032 | 0.713 | 0.200 | 0.312 | 6.326 | 8.095 |
| Recall >= 50% | 0.308 | 0.112 | 0.516 | 0.513 | 0.514 | 4.579 | 17.695 |
| Recall >= 70% | 0.081 | 0.278 | 0.298 | 0.736 | 0.425 | 2.648 | 13.664 |
| Recall >= 80% | 0.061 | 0.452 | 0.206 | 0.826 | 0.330 | 1.826 | 1.311 |
| Call top 5% of clients | 0.439 | 0.047 | 0.659 | 0.277 | 0.390 | 5.846 | 10.879 |
| Call top 10% of clients | 0.332 | 0.094 | 0.543 | 0.454 | 0.495 | 4.819 | 16.157 |
| Call top 20% of clients | 0.109 | 0.198 | 0.372 | 0.654 | 0.474 | 3.302 | 17.031 |
| Call top 30% of clients | 0.078 | 0.298 | 0.284 | 0.750 | 0.412 | 2.519 | 12.482 |
| Value-optimal (1 subscription = 5 calls) | 0.211 | 0.149 | 0.462 | 0.611 | 0.526 | 4.104 | 19.524 |
| Call every client (no model) | 0.012 | 1.000 | 0.113 | 1.000 | 0.203 | 1.000 | -43.662 |

Gains: top 10% of clients reach 47% of subscribers; top 20% of clients reach 66% of subscribers; top 30% of clients reach 75% of subscribers; top 50% of clients reach 85% of subscribers.

## 5. Probability calibration (out-of-fold evidence on development data)
| method | brier | brier_skill_score | ece | log_loss | pr_auc | roc_auc |
|---|---|---|---|---|---|---|
| none | 0.0771 | 0.2292 | 0.0058 | 0.2726 | 0.4658 | 0.7983 |
| sigmoid | 0.0779 | 0.2203 | 0.0136 | 0.2757 | 0.4627 | 0.7975 |
| isotonic | 0.0773 | 0.2264 | 0.0019 | 0.2733 | 0.4617 | 0.7971 |

Decision: **none** (adopt calibration only if out-of-fold Brier improves by >= 1%). Test-set Brier of the deployed model 0.0749, ECE 0.0124; Brier skill score vs. predicting the base rate: 0.251.

## 6. Chronological validation (train on earlier rows, test on later rows)
| Model | Random-CV ROC-AUC | TimeSeries-CV ROC-AUC | Chrono-holdout ROC-AUC | Random-CV lift (PR-AUC / base rate) | TimeSeries-CV lift | Chrono-holdout lift |
|---|---|---|---|---|---|---|
| Random Forest | 0.799 | 0.512 | 0.681 | 4.158 | 1.091 | 1.433 |
| Gradient Boosting | 0.797 | 0.525 | 0.641 | 4.141 | 1.199 | 1.315 |
| Neural Network (MLP) | 0.791 | 0.502 | 0.623 | 4.013 | 1.097 | 1.347 |
| Logistic Regression (L2) | 0.790 | 0.585 | 0.690 | 3.999 | 1.419 | 1.408 |
| Logistic Regression (L1) | 0.790 | 0.569 | 0.690 | 3.998 | 1.339 | 1.395 |
| LDA | 0.786 | 0.577 | 0.617 | 3.958 | 1.435 | 1.281 |
| Logistic Regression (L2) + PCA | 0.787 | 0.567 | 0.636 | 3.927 | 1.309 | 1.408 |
| Decision Tree | 0.788 | 0.503 | 0.562 | 3.914 | 1.026 | 1.225 |
| SVC | 0.724 | 0.537 | 0.684 | 3.636 | 1.173 | 1.438 |
| Naive Bayes (Gaussian) | 0.772 | 0.504 | 0.682 | 3.432 | 1.127 | 1.469 |
| Dummy (majority class) | 0.500 | 0.500 | 0.500 | 1.000 | 1.000 | 1.000 |

Final configuration trained on the first 35,000 rows, tested on the last 6,176: PR-AUC 0.551 (lift 1.43x), ROC-AUC 0.681; at the threshold tuned on the earlier rows: precision 0.491, recall 0.694. PR-AUC is not comparable across periods with different base rates, so lift and ROC-AUC are shown.
 Mean predicted probability on the later rows: 0.195 vs observed rate 0.385.

Time-series CV folds for the final model:

| fold | train_rows | test_base_rate | pr_auc | lift | roc_auc |
|---|---|---|---|---|---|
| 1.000 | 5835.000 | 0.040 | 0.041 | 1.019 | 0.507 |
| 2.000 | 11668.000 | 0.063 | 0.066 | 1.050 | 0.513 |
| 3.000 | 17501.000 | 0.055 | 0.058 | 1.060 | 0.519 |
| 4.000 | 23334.000 | 0.093 | 0.104 | 1.124 | 0.514 |
| 5.000 | 29167.000 | 0.108 | 0.130 | 1.202 | 0.509 |

## 7. Feature importance (test set NOT used)
- Permutation importance (CV validation folds), top 10: nr_employed (0.0296), pdays (0.0239), contact (0.0237), euribor3m (0.0192), emp_var_rate (0.0185), poutcome (0.0118), cons_price_idx (0.0088), month (0.0061), day_of_week (0.0048), cons_conf_idx (0.0042)
- Model-based importance summed per raw column, top 10: euribor3m (0.172), nr_employed (0.159), pdays (0.149), poutcome (0.096), cons_conf_idx (0.068), emp_var_rate (0.059), month (0.056), cons_price_idx (0.055), age (0.052), contact (0.023)
- The two rankings can differ because correlated features share importance in the model-based measure while permutation importance measures the loss from breaking one column at a time.

## 8. Fairness check by age group (test set, tuned threshold; descriptive only)
| age_group | n | actual_rate | flagged_rate | precision | recall |
|---|---|---|---|---|---|
| <30 | 816 | 0.153 | 0.237 | 0.446 | 0.688 |
| 30-39 | 2571 | 0.113 | 0.112 | 0.526 | 0.522 |
| 40-49 | 1559 | 0.070 | 0.067 | 0.452 | 0.431 |
| 50-59 | 1075 | 0.095 | 0.109 | 0.436 | 0.500 |
| 60+ | 156 | 0.442 | 0.808 | 0.508 | 0.928 |

## 9. Unsupervised analysis - interpret cautiously
- PCA: 29 of 69 encoded features for 95% variance (no strong low-dimensional structure).
- K-Means: best silhouette 0.261 at k=2 (weak separation; values below ~0.25 indicate little cluster structure). Seed-to-seed agreement (ARI): mean 1.00, min 1.00. Cluster subscription rates: {0: 0.049, 1: 0.2423}.
- Cluster profile (raw-feature means) - check whether clusters simply reflect the economic period:

| cluster | n_clients | subscription_rate | age | campaign | euribor3m | emp_var_rate | nr_employed | cons_conf_idx | share_cellular | share_prev_contacted |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.000 | 23478.000 | 0.049 | 40.182 | 2.797 | 4.819 | 1.119 | 5213.451 | -39.460 | 0.504 | 0.000 |
| 1.000 | 11521.000 | 0.242 | 39.696 | 2.090 | 1.174 | -2.033 | 5072.096 | -42.637 | 0.901 | 0.111 |

- GMM (10 PCs, full covariance, tested 1-20 components): BIC minimum at 20, AIC minimum at 20; the optimum lies at the edge of the tested range, so no reliable number of components can be claimed.

## 10. Reproducibility
- Library versions: {'scikit-learn': '1.6.1', 'pandas': '2.2.3', 'numpy': '1.26.4'}; random_state = 42.