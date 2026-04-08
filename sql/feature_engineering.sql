CREATE OR REPLACE TABLE `gcp-exploration-492301.churn_dataset.churn_features` AS

WITH cleaned AS (
  SELECT
    customerID,

    -- Target variable: binary encode
    CASE WHEN Churn = true THEN 1 ELSE 0 END AS churn_label,

    -- Numeric: fix TotalCharges (loaded as STRING, empty = new customer)
    tenure,
    MonthlyCharges,
    CASE
      WHEN TotalCharges = ' ' THEN 0.0
      ELSE CAST(TotalCharges AS FLOAT64)
    END AS total_charges,

    -- Derived numeric features
    CASE
      WHEN tenure = 0 THEN MonthlyCharges
      ELSE (CASE WHEN TotalCharges = ' ' THEN 0.0 ELSE CAST(TotalCharges AS FLOAT64) END) / NULLIF(tenure, 0)
      END AS avg_monthly_spend,

    SAFE_DIVIDE(
      MonthlyCharges,
      NULLIF((CASE WHEN TotalCharges = ' ' THEN 0.0 ELSE CAST(TotalCharges AS FLOAT64) END), 0)
    ) AS monthly_to_total_ratio,

    -- Tenure bucketed into bands
    CASE
      WHEN tenure <= 12  THEN '0-1yr'
      WHEN tenure <= 24  THEN '1-2yr'
      WHEN tenure <= 48  THEN '2-4yr'
      WHEN tenure <= 60  THEN '4-5yr'
      ELSE '5yr+'
    END AS tenure_band,

    -- Contract and billing
    Contract,
    PaperlessBilling,
    PaymentMethod,

    -- Internet and add-on services
    InternetService,
    OnlineSecurity,
    OnlineBackup,
    DeviceProtection,
    TechSupport,
    StreamingTV,
    StreamingMovies,

    -- Account and demographics
    gender,
    SeniorCitizen,
    Partner,
    Dependents,
    PhoneService,
    MultipleLines

  FROM `gcp-exploration-492301.churn_dataset.churn_raw`
  where TotalCharges <> ''
),

enriched AS (
  SELECT
    *,

    -- Count of add-on services subscribed (useful signal)
    (
      CASE WHEN OnlineSecurity  = 'Yes' THEN 1 ELSE 0 END +
      CASE WHEN OnlineBackup    = 'Yes' THEN 1 ELSE 0 END +
      CASE WHEN DeviceProtection = 'Yes' THEN 1 ELSE 0 END +
      CASE WHEN TechSupport     = 'Yes' THEN 1 ELSE 0 END +
      CASE WHEN StreamingTV     = 'Yes' THEN 1 ELSE 0 END +
      CASE WHEN StreamingMovies = 'Yes' THEN 1 ELSE 0 END
    ) AS addon_count,

    -- Flag: is the customer on a risky profile?
    -- (month-to-month + no online security + fiber optic = highest churn segment)
    CASE
      WHEN Contract = 'Month-to-month'
       AND OnlineSecurity = 'No'
       AND InternetService = 'Fiber optic'
      THEN 1 ELSE 0
    END AS high_risk_profile

  FROM cleaned
)

SELECT * FROM enriched