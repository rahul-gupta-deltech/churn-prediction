-- 1. No nulls in critical columns
SELECT
  COUNTIF(churn_label IS NULL) AS null_labels,
  COUNTIF(MonthlyCharges IS NULL) AS null_charges,
  COUNTIF(tenure IS NULL) AS null_tenure,
  COUNTIF(total_charges IS NULL) AS null_total
FROM `gcp-exploration-492301.churn_dataset.churn_features`;

-- 2. Churn rate in expected range (20-35%)
SELECT
  ROUND(AVG(churn_label) * 100, 1) AS overall_churn_rate
FROM `gcp-exploration-492301.churn_dataset.churn_features`;

-- 3. No negative values in numeric columns
SELECT
  COUNTIF(MonthlyCharges < 0) AS neg_monthly,
  COUNTIF(total_charges < 0) AS neg_total,
  COUNTIF(tenure < 0) AS neg_tenure
FROM `gcp-exploration-492301.churn_dataset.churn_features`;