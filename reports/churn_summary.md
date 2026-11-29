# Churn prediction: results

Rows: 7,043 (train 5,634 | test 1,409); churn rate train 26.54%, test 26.54%.
A model with no skill scores ROC-AUC 0.500 and PR-AUC equal to the churn rate (0.265).

**Final model:** Logistic regression. Chosen with the one-standard-error rule on cross-validated ROC-AUC
(simplest model within one standard error of the best), then calibrated only if that lowered the
out-of-fold Brier score (No calibration: 0.1344, sigmoid calibration: 0.1344, isotonic calibration: 0.1348).

## Model comparison

CV = 5-fold stratified cross-validation on the training part. Test = the 20% hold-out, scored once.
Intervals are bootstrap 95% intervals over test customers.

| Model | CV ROC-AUC | CV PR-AUC | Test ROC-AUC (95% CI) | Test PR-AUC (95% CI) | Test Brier |
|---|---|---|---|---|---|
| Always predict the churn rate | 0.500 | 0.265 | 0.500 | 0.265 | 0.195 |
| FINAL: Logistic regression |  |  | 0.844 (0.821-0.865) | 0.648 (0.594-0.701) | 0.137 |
| Gradient boosting (default) | 0.845 | 0.655 |  |  |  |
| Gradient boosting (tuned) | 0.849 | 0.664 | 0.844 (0.822-0.866) | 0.659 (0.607-0.709) | 0.136 |
| HistGradientBoosting (default) | 0.834 | 0.634 |  |  |  |
| HistGradientBoosting (tuned) | 0.849 | 0.666 | 0.844 (0.823-0.866) | 0.662 (0.609-0.710) | 0.136 |
| LightGBM (default) | 0.825 | 0.613 |  |  |  |
| LightGBM (tuned) | 0.848 | 0.663 | 0.848 (0.827-0.869) | 0.665 (0.612-0.713) | 0.134 |
| Logistic regression (default) | 0.847 | 0.662 |  |  |  |
| Logistic regression (tuned) | 0.847 | 0.661 | 0.844 (0.821-0.865) | 0.648 (0.594-0.701) | 0.137 |
| Random forest (default) | 0.828 | 0.624 |  |  |  |
| Random forest (tuned) | 0.847 | 0.661 | 0.843 (0.820-0.863) | 0.654 (0.601-0.703) | 0.137 |
| Rule of thumb: contract type only | 0.739 | 0.416 | 0.737 (0.716-0.758) | 0.414 (0.376-0.448) | 0.163 |
| XGBoost (default) | 0.814 | 0.598 |  |  |  |
| XGBoost (tuned) | 0.850 | 0.669 | 0.846 (0.824-0.867) | 0.665 (0.613-0.713) | 0.135 |

## Who to contact (illustrative business assumptions)

Assumptions (edit in `src/config.py`): a contact costs 20; if the customer was really going to
leave, the offer works with probability 30% and keeps 300 of future margin.
With calibrated probabilities the break-even is p > 0.22. The profit-maximising threshold on
out-of-fold training predictions is **0.20**; on the test set it gives TP 326, FP 358, FN 48, TN 677.

| strategy | customers_contacted | churners_reached | profit_per_1000_customers |
|---|---|---|---|
| Contact nobody | 0 | 0 | 0 |
| Contact everybody | 1409 | 374 | 3,889 |
| Model, default threshold 0.50 | 296 | 193 | 8,126 |
| Model, chosen threshold 0.20 | 684 | 326 | 11,114 |

If only the riskiest customers can be contacted:

| Contact top % | Contacted | Churners reached | Precision | Recall | Lift |
|---|---|---|---|---|---|
| 5.0 | 70.0 | 60.0 | 85.7% | 16.0% | 3.2x |
| 10.0 | 141.0 | 104.0 | 73.8% | 27.8% | 2.8x |
| 20.0 | 282.0 | 185.0 | 65.6% | 49.5% | 2.5x |
| 30.0 | 423.0 | 244.0 | 57.7% | 65.2% | 2.2x |

## Most important features (permutation importance, drop in test ROC-AUC)

| Feature | Importance | SD |
|---|---|---|
| tenure | 0.2409 | 0.0041 |
| MonthlyCharges | 0.1332 | 0.0111 |
| InternetService | 0.1253 | 0.0123 |
| TotalCharges | 0.0457 | 0.0038 |
| Contract | 0.0419 | 0.0050 |
| StreamingMovies | 0.0212 | 0.0035 |
| StreamingTV | 0.0209 | 0.0046 |
| MultipleLines | 0.0100 | 0.0028 |
| OnlineBackup | 0.0080 | 0.0021 |
| OnlineSecurity | 0.0080 | 0.0025 |

## Notes (read before quoting any number)

* The split is stratified random, not by time, because the public file has no dates. A deployed
  model would face a future that differs from its past, so expect real-world scores to be a little lower.
* Importance and odds ratios show **association**, not cause. Month-to-month contracts predict churn;
  that does not prove that moving people to yearly contracts would stop them leaving.
* The business numbers are assumptions, not facts. Change them and re-run to see the threshold move.
* If the data came from `data/sample`, everything above is made up. Never quote it.
