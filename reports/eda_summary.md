# Exploratory analysis

Rows: 7,043. Overall churn rate: 26.5%. Blank TotalCharges values: 11
(customers with tenure 0; filled with 0 inside `FeatureBuilder`).

## Categorical columns vs churn (chi-square test, Cramer's V = strength 0 to 1)

| Feature | Cramer's V | p-value |
|---|---|---|
| Contract | 0.410 | < 0.001 |
| tenure_band | 0.349 | < 0.001 |
| OnlineSecurity | 0.347 | < 0.001 |
| TechSupport | 0.343 | < 0.001 |
| InternetService | 0.322 | < 0.001 |
| PaymentMethod | 0.303 | < 0.001 |
| OnlineBackup | 0.292 | < 0.001 |
| DeviceProtection | 0.282 | < 0.001 |
| StreamingMovies | 0.231 | < 0.001 |
| StreamingTV | 0.231 | < 0.001 |
| PaperlessBilling | 0.191 | < 0.001 |
| Dependents | 0.164 | < 0.001 |
| Partner | 0.150 | < 0.001 |
| MultipleLines | 0.040 | 0.003 |
| PhoneService | 0.011 | 0.339 |
| gender | 0.008 | 0.487 |

## Numeric columns vs churn (Mann-Whitney U, rank-biserial effect size -1 to 1)

| Feature | Median churned | Median stayed | Rank-biserial | p-value |
|---|---|---|---|---|
| tenure | 10.0 | 38.0 | -0.480 | < 0.001 |
| MonthlyCharges | 79.7 | 64.4 | 0.242 | < 0.001 |
| TotalCharges | 703.5 | 1679.5 | -0.301 | < 0.001 |

Reading guide: with thousands of rows almost every p-value is tiny, so judge the SIZE of the effect
(Cramer's V about 0.1 small, 0.3 medium; rank-biserial about 0.1 small, 0.3 medium, 0.5 large).
These are associations, not causes. If the data came from `data/sample`, all of this is made up.
