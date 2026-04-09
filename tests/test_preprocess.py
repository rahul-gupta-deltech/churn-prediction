# tests/test_preprocess.py

import pytest
import pandas as pd
import numpy as np
from preprocess import preprocess


# ─────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────

def make_row(**overrides):
    """Return a single valid raw customer row, with optional overrides."""
    base = {
        "customerID":       "test-001",
        "Churn":            "No",
        "tenure":           24,
        "MonthlyCharges":   70.0,
        "TotalCharges":     "1680.0",
        "Contract":         "One year",
        "PaperlessBilling": "Yes",
        "PaymentMethod":    "Bank transfer (automatic)",
        "InternetService":  "DSL",
        "OnlineSecurity":   "Yes",
        "OnlineBackup":     "No",
        "DeviceProtection": "No",
        "TechSupport":      "No",
        "StreamingTV":      "No",
        "StreamingMovies":  "No",
        "gender":           "Male",
        "SeniorCitizen":    0,
        "Partner":          "Yes",
        "Dependents":       "No",
        "PhoneService":     "Yes",
        "MultipleLines":    "No",
    }
    base.update(overrides)
    return base


@pytest.fixture
def single_row():
    return pd.DataFrame([make_row()])


@pytest.fixture
def multi_row():
    return pd.DataFrame([
        make_row(customerID="c1", Churn="Yes", tenure=2,  MonthlyCharges=90.0,  TotalCharges=" ",     Contract="Month-to-month", InternetService="Fiber optic", OnlineSecurity="No"),
        make_row(customerID="c2", Churn="No",  tenure=12, MonthlyCharges=50.0,  TotalCharges="600.0", Contract="Month-to-month", InternetService="DSL",         OnlineSecurity="Yes"),
        make_row(customerID="c3", Churn="Yes", tenure=36, MonthlyCharges=80.0,  TotalCharges="2880.0",Contract="One year",        InternetService="Fiber optic", OnlineSecurity="No"),
        make_row(customerID="c4", Churn="No",  tenure=72, MonthlyCharges=100.0, TotalCharges="7200.0",Contract="Two year",        InternetService="DSL",         OnlineSecurity="Yes",
                 OnlineBackup="Yes", DeviceProtection="Yes", TechSupport="Yes", StreamingTV="Yes", StreamingMovies="Yes"),
    ])


# ─────────────────────────────────────────────
# 1. Schema tests
# ─────────────────────────────────────────────

class TestOutputSchema:

    def test_customerid_dropped(self, single_row):
        result = preprocess(single_row)
        assert "customerID" not in result.columns

    def test_churn_column_dropped(self, single_row):
        result = preprocess(single_row)
        assert "Churn" not in result.columns

    def test_churn_label_present(self, single_row):
        result = preprocess(single_row)
        assert "churn_label" in result.columns

    def test_all_expected_columns_present(self, single_row):
        result = preprocess(single_row)
        expected = [
            "churn_label", "tenure", "MonthlyCharges", "TotalCharges",
            "avg_monthly_spend", "monthly_to_total_ratio", "tenure_band",
            "addon_count", "high_risk_profile"
        ]
        for col in expected:
            assert col in result.columns, f"Missing column: {col}"

    def test_row_count_preserved(self, multi_row):
        result = preprocess(multi_row)
        assert len(result) == len(multi_row)

    def test_does_not_mutate_input(self, single_row):
        original_cols = list(single_row.columns)
        preprocess(single_row)
        assert list(single_row.columns) == original_cols


# ─────────────────────────────────────────────
# 2. Target variable tests
# ─────────────────────────────────────────────

class TestChurnLabel:

    def test_yes_maps_to_1(self):
        df = pd.DataFrame([make_row(Churn="Yes")])
        assert preprocess(df)["churn_label"].iloc[0] == 1

    def test_no_maps_to_0(self):
        df = pd.DataFrame([make_row(Churn="No")])
        assert preprocess(df)["churn_label"].iloc[0] == 0

    def test_label_is_integer(self, single_row):
        result = preprocess(single_row)
        assert result["churn_label"].dtype in [np.int32, np.int64, int]

    def test_label_only_contains_0_and_1(self, multi_row):
        result = preprocess(multi_row)
        assert set(result["churn_label"].unique()).issubset({0, 1})


# ─────────────────────────────────────────────
# 3. TotalCharges cleaning tests
# ─────────────────────────────────────────────

class TestTotalChargesCleaning:

    def test_space_string_becomes_zero(self):
        df = pd.DataFrame([make_row(TotalCharges=" ", tenure=0)])
        result = preprocess(df)
        assert result["TotalCharges"].iloc[0] == 0.0

    def test_empty_string_becomes_zero(self):
        df = pd.DataFrame([make_row(TotalCharges="", tenure=0)])
        result = preprocess(df)
        assert result["TotalCharges"].iloc[0] == 0.0

    def test_valid_string_parsed_correctly(self):
        df = pd.DataFrame([make_row(TotalCharges="1234.56")])
        result = preprocess(df)
        assert result["TotalCharges"].iloc[0] == pytest.approx(1234.56)

    def test_total_charges_is_float(self, single_row):
        result = preprocess(single_row)
        assert result["TotalCharges"].dtype == np.float64

    def test_no_nulls_after_cleaning(self, multi_row):
        result = preprocess(multi_row)
        assert result["TotalCharges"].isnull().sum() == 0


# ─────────────────────────────────────────────
# 4. Derived feature tests
# ─────────────────────────────────────────────

class TestDerivedFeatures:

    def test_avg_monthly_spend_normal_tenure(self):
        # tenure=24, TotalCharges=1680 → avg = 1680/24 = 70.0
        df = pd.DataFrame([make_row(tenure=24, TotalCharges="1680.0", MonthlyCharges=70.0)])
        result = preprocess(df)
        assert result["avg_monthly_spend"].iloc[0] == pytest.approx(70.0)

    def test_avg_monthly_spend_zero_tenure_uses_monthly(self):
        # tenure=0 → avg_monthly_spend should equal MonthlyCharges
        df = pd.DataFrame([make_row(tenure=0, TotalCharges=" ", MonthlyCharges=85.0)])
        result = preprocess(df)
        assert result["avg_monthly_spend"].iloc[0] == pytest.approx(85.0)

    def test_monthly_to_total_ratio(self):
        # MonthlyCharges=70, TotalCharges=1680 → ratio = 70/1680 ≈ 0.04167
        df = pd.DataFrame([make_row(tenure=24, TotalCharges="1680.0", MonthlyCharges=70.0)])
        result = preprocess(df)
        assert result["monthly_to_total_ratio"].iloc[0] == pytest.approx(70.0 / 1680.0)

    def test_monthly_to_total_ratio_zero_total_is_nan(self):
        # TotalCharges=0 → ratio should be NaN, not error
        df = pd.DataFrame([make_row(tenure=0, TotalCharges=" ", MonthlyCharges=50.0)])
        result = preprocess(df)
        assert pd.isna(result["monthly_to_total_ratio"].iloc[0])


# ─────────────────────────────────────────────
# 5. Tenure band tests
# ─────────────────────────────────────────────

class TestTenureBand:

    @pytest.mark.parametrize("tenure,expected_band", [
        (1,   "0-1yr"),
        (12,  "0-1yr"),
        (13,  "1-2yr"),
        (24,  "1-2yr"),
        (25,  "2-4yr"),
        (48,  "2-4yr"),
        (49,  "4-5yr"),
        (60,  "4-5yr"),
        (61,  "5yr+"),
        (72,  "5yr+"),
    ])
    def test_tenure_band_boundaries(self, tenure, expected_band):
        df = pd.DataFrame([make_row(tenure=tenure)])
        result = preprocess(df)
        assert result["tenure_band"].iloc[0] == expected_band

    def test_tenure_band_is_string(self, single_row):
        result = preprocess(single_row)
        assert result["tenure_band"].dtype == object


# ─────────────────────────────────────────────
# 6. Addon count tests
# ─────────────────────────────────────────────

class TestAddonCount:

    def test_no_addons(self):
        df = pd.DataFrame([make_row(
            OnlineSecurity="No", OnlineBackup="No", DeviceProtection="No",
            TechSupport="No", StreamingTV="No", StreamingMovies="No"
        )])
        assert preprocess(df)["addon_count"].iloc[0] == 0

    def test_all_addons(self):
        df = pd.DataFrame([make_row(
            OnlineSecurity="Yes", OnlineBackup="Yes", DeviceProtection="Yes",
            TechSupport="Yes", StreamingTV="Yes", StreamingMovies="Yes"
        )])
        assert preprocess(df)["addon_count"].iloc[0] == 6

    def test_partial_addons(self):
        df = pd.DataFrame([make_row(
            OnlineSecurity="Yes", OnlineBackup="Yes", DeviceProtection="No",
            TechSupport="No", StreamingTV="No", StreamingMovies="No"
        )])
        assert preprocess(df)["addon_count"].iloc[0] == 2

    def test_addon_count_non_negative(self, multi_row):
        result = preprocess(multi_row)
        assert (result["addon_count"] >= 0).all()

    def test_addon_count_max_six(self, multi_row):
        result = preprocess(multi_row)
        assert (result["addon_count"] <= 6).all()


# ─────────────────────────────────────────────
# 7. High-risk profile tests
# ─────────────────────────────────────────────

class TestHighRiskProfile:

    def test_all_three_conditions_met_is_high_risk(self):
        df = pd.DataFrame([make_row(
            Contract="Month-to-month",
            OnlineSecurity="No",
            InternetService="Fiber optic"
        )])
        assert preprocess(df)["high_risk_profile"].iloc[0] == 1

    def test_missing_one_condition_is_not_high_risk(self):
        # Has fiber + no security but on annual contract
        df = pd.DataFrame([make_row(
            Contract="One year",
            OnlineSecurity="No",
            InternetService="Fiber optic"
        )])
        assert preprocess(df)["high_risk_profile"].iloc[0] == 0

    def test_dsl_customer_not_high_risk(self):
        df = pd.DataFrame([make_row(
            Contract="Month-to-month",
            OnlineSecurity="No",
            InternetService="DSL"
        )])
        assert preprocess(df)["high_risk_profile"].iloc[0] == 0

    def test_high_risk_profile_only_0_or_1(self, multi_row):
        result = preprocess(multi_row)
        assert set(result["high_risk_profile"].unique()).issubset({0, 1})

    def test_high_risk_churn_rate_higher(self, multi_row):
        result = preprocess(multi_row)
        high_risk_churn = result[result["high_risk_profile"] == 1]["churn_label"].mean()
        low_risk_churn  = result[result["high_risk_profile"] == 0]["churn_label"].mean()
        assert high_risk_churn > low_risk_churn