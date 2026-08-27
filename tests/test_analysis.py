"""Unit tests for analysis, anomaly detection, and natural language insights."""

import pytest
import pandas as pd
from datetime import datetime, timedelta
from src.analysis import (
    calculate_summary_kpis,
    get_monthly_category_breakdown,
    get_category_totals,
    get_weekday_vs_weekend_analysis,
    detect_spending_anomalies,
)
from src.insights import generate_spending_insights, format_insights_headline


@pytest.fixture
def sample_categorized_df():
    records = []
    base_date = datetime(2023, 10, 1)

    # 30 days of transactions
    for i in range(30):
        dt = base_date + timedelta(days=i)
        is_wknd = dt.weekday() >= 5
        records.append({
            "date": pd.Timestamp(dt),
            "raw_description": "SWIGGY MEAL" if not is_wknd else "BARBEQUE DINNER",
            "merchant": "Swiggy" if not is_wknd else "Barbeque Nation",
            "amount": 300.0 if not is_wknd else 2500.0,
            "type": "debit",
            "day_name": dt.strftime("%A"),
            "day_of_week": dt.weekday(),
            "is_weekend": is_wknd,
            "year_month": dt.strftime("%Y-%m"),
            "category": "Food & Dining",
            "categorization_source": "rule_based",
            "categorization_confidence": 0.95,
        })

    # Add one high anomaly
    records.append({
        "date": pd.Timestamp(base_date + timedelta(days=15)),
        "raw_description": "APPLE STORE IPHONE",
        "merchant": "Apple",
        "amount": 79900.0,
        "type": "debit",
        "day_name": "Sunday",
        "day_of_week": 6,
        "is_weekend": True,
        "year_month": "2023-10",
        "category": "Shopping & E-Commerce",
        "categorization_source": "rule_based",
        "categorization_confidence": 0.95,
    })

    # Add Salary credit
    records.append({
        "date": pd.Timestamp(base_date),
        "raw_description": "SALARY CREDIT",
        "merchant": "Salary",
        "amount": 150000.0,
        "type": "credit",
        "day_name": "Sunday",
        "day_of_week": 6,
        "is_weekend": True,
        "year_month": "2023-10",
        "category": "Income",
        "categorization_source": "rule_based",
        "categorization_confidence": 0.95,
    })

    return pd.DataFrame(records)


def test_calculate_summary_kpis(sample_categorized_df):
    kpis = calculate_summary_kpis(sample_categorized_df)
    assert kpis["total_income"] == 150000.0
    assert kpis["total_spend"] > 80000.0
    assert kpis["net_savings"] > 0
    assert kpis["num_transactions"] == 31


def test_monthly_and_category_breakdown(sample_categorized_df):
    monthly = get_monthly_category_breakdown(sample_categorized_df)
    assert not monthly.empty
    assert "Food & Dining" in monthly["category"].values

    totals = get_category_totals(sample_categorized_df)
    assert len(totals) >= 2
    assert totals.iloc[0]["amount"] >= totals.iloc[1]["amount"]


def test_weekday_vs_weekend_analysis(sample_categorized_df):
    analysis = get_weekday_vs_weekend_analysis(sample_categorized_df)
    assert analysis["weekend_spend"] > 0
    assert analysis["weekday_spend"] > 0
    assert analysis["weekend_avg_txn"] > analysis["weekday_avg_txn"]


def test_detect_spending_anomalies(sample_categorized_df):
    anomalies_df = detect_spending_anomalies(sample_categorized_df, std_dev_threshold=2.0)
    flagged = anomalies_df[anomalies_df["is_anomaly"]]
    assert not flagged.empty
    # Apple purchase should definitely be flagged
    assert any(flagged["merchant"] == "Apple")
    assert any(flagged["anomaly_severity"] == "High")


def test_generate_spending_insights(sample_categorized_df):
    insights = generate_spending_insights(sample_categorized_df)
    assert len(insights) >= 2
    headline = format_insights_headline(insights)
    assert len(headline) > 10
