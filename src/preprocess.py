# src/preprocess.py
import pandas as pd
import numpy as np
from google.cloud import bigquery

PROJECT_ID = "gcp-exploration-492301"
DATASET    = "churn_dataset"
RAW_TABLE  = f"{PROJECT_ID}.{DATASET}.churn_raw"
FEAT_TABLE = f"{PROJECT_ID}.{DATASET}.churn_features"


def load_raw_data(client: bigquery.Client) -> pd.DataFrame:
    """Pull raw table from BigQuery into a dataframe."""
    query = f"SELECT * FROM `{RAW_TABLE}`"
    return client.query(query).to_dataframe()


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """
    All feature engineering in one place.
    This same function is reused at inference time.
    """
    df = df.copy()

    # ── 1. Fix TotalCharges (space strings → 0.0) ──────────────────
    df["TotalCharges"] = df["TotalCharges"].str.strip()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)

    # ── 2. Target variable ──────────────────────────────────────────
    df["churn_label"] = (df["Churn"] == "Yes").astype(int)
    df = df.drop(columns=["Churn"])

    # ── 3. Derived numeric features ─────────────────────────────────
    df["avg_monthly_spend"] = np.where(
        df["tenure"] == 0,
        df["MonthlyCharges"],
        df["TotalCharges"] / df["tenure"].replace(0, np.nan)
    )
    df["monthly_to_total_ratio"] = df["MonthlyCharges"] / df["TotalCharges"].replace(0, np.nan)

    # ── 4. Tenure band ──────────────────────────────────────────────
    df["tenure_band"] = pd.cut(
        df["tenure"],
        bins=[0, 12, 24, 48, 60, np.inf],
        labels=["0-1yr", "1-2yr", "2-4yr", "4-5yr", "5yr+"],
        right=True
    ).astype(str)

    # ── 5. Add-on service count ─────────────────────────────────────
    addon_cols = [
        "OnlineSecurity", "OnlineBackup", "DeviceProtection",
        "TechSupport", "StreamingTV", "StreamingMovies"
    ]
    df["addon_count"] = (df[addon_cols] == "Yes").sum(axis=1)

    # ── 6. High-risk profile flag ───────────────────────────────────
    df["high_risk_profile"] = (
        (df["Contract"]        == "Month-to-month") &
        (df["OnlineSecurity"]  == "No") &
        (df["InternetService"] == "Fiber optic")
    ).astype(int)

    # ── 7. Drop columns not useful for training ─────────────────────
    df = df.drop(columns=["customerID"])

    return df


def write_features(df: pd.DataFrame, client: bigquery.Client) -> None:
    """Write the processed dataframe back to BigQuery."""
    job_config = bigquery.LoadJobConfig(
        write_disposition="WRITE_TRUNCATE"  # overwrite on each run
    )
    client.load_table_from_dataframe(
        df, FEAT_TABLE, job_config=job_config
    ).result()
    print(f"Written {len(df)} rows to {FEAT_TABLE}")


if __name__ == "__main__":
    client = bigquery.Client(project=PROJECT_ID)

    print("Loading raw data from BigQuery...")
    raw_df = load_raw_data(client)
    print(f"  → {len(raw_df)} rows loaded")

    print("Running preprocessing...")
    features_df = preprocess(raw_df)
    print(f"  → {len(features_df)} rows, {len(features_df.columns)} features")

    print("Writing features to BigQuery...")
    write_features(features_df, client)
    print("Done.")