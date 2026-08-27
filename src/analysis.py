"""
Spending Analysis & Anomaly Detection Module.

Calculates aggregations, monthly trends, weekday vs weekend patterns,
and statistical anomaly flags using rolling z-scores on spending data.
"""

from __future__ import annotations
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd


def get_expense_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Filters dataframe to only debit / expense records."""
    if df.empty:
        return df
    if "type" in df.columns:
        return df[df["type"] == "debit"].copy()
    return df.copy()


def calculate_summary_kpis(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Computes top-level KPIs for dashboard metrics:
    - Total expenses
    - Total income (if any credits present)
    - Net savings / cashflow
    - Average transaction size
    - Average daily expense
    - Total transaction count
    """
    if df.empty:
        return {
            "total_spend": 0.0,
            "total_income": 0.0,
            "net_savings": 0.0,
            "avg_transaction": 0.0,
            "avg_daily_spend": 0.0,
            "num_transactions": 0,
            "date_min": None,
            "date_max": None,
            "num_days": 0,
        }

    expenses_df = df[df["type"] == "debit"] if "type" in df.columns else df
    income_df = df[df["type"] == "credit"] if "type" in df.columns else pd.DataFrame()

    total_spend = float(expenses_df["amount"].sum()) if not expenses_df.empty else 0.0
    total_income = float(income_df["amount"].sum()) if not income_df.empty else 0.0
    net_savings = total_income - total_spend

    date_min = df["date"].min()
    date_max = df["date"].max()
    num_days = max(1, (date_max - date_min).days + 1) if (date_min and date_max) else 1

    avg_daily = total_spend / num_days if num_days > 0 else 0.0
    avg_txn = float(expenses_df["amount"].mean()) if not expenses_df.empty else 0.0

    return {
        "total_spend": round(total_spend, 2),
        "total_income": round(total_income, 2),
        "net_savings": round(net_savings, 2),
        "avg_transaction": round(avg_txn, 2),
        "avg_daily_spend": round(avg_daily, 2),
        "num_transactions": len(expenses_df),
        "date_min": date_min,
        "date_max": date_max,
        "num_days": num_days,
    }


def get_monthly_category_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregates spend by month and category.
    Returns DataFrame with columns: ['year_month', 'category', 'amount', 'percentage'].
    """
    expenses = get_expense_dataframe(df)
    if expenses.empty:
        return pd.DataFrame(columns=["year_month", "category", "amount", "percentage"])

    monthly = (
        expenses.groupby(["year_month", "category"])["amount"]
        .sum()
        .reset_index()
    )

    # Calculate percentage per month
    month_totals = monthly.groupby("year_month")["amount"].transform("sum")
    monthly["percentage"] = (monthly["amount"] / month_totals * 100).round(1)
    monthly = monthly.sort_values(by=["year_month", "amount"], ascending=[True, False])
    return monthly


def get_category_totals(df: pd.DataFrame) -> pd.DataFrame:
    """
    Returns overall category totals sorted descending by spend with percentage share.
    """
    expenses = get_expense_dataframe(df)
    if expenses.empty:
        return pd.DataFrame(columns=["category", "amount", "count", "percentage", "avg_spend"])

    cat_grp = expenses.groupby("category").agg(
        amount=("amount", "sum"),
        count=("amount", "count"),
        avg_spend=("amount", "mean"),
    ).reset_index()

    total_amount = cat_grp["amount"].sum()
    cat_grp["percentage"] = (cat_grp["amount"] / total_amount * 100).round(1) if total_amount > 0 else 0.0
    cat_grp["amount"] = cat_grp["amount"].round(2)
    cat_grp["avg_spend"] = cat_grp["avg_spend"].round(2)

    return cat_grp.sort_values(by="amount", ascending=False).reset_index(drop=True)


def get_weekday_vs_weekend_analysis(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Computes in-depth comparison between weekday and weekend spending behavior:
    - Total spend per type
    - Average spend per day of week (Mon, Tue, ..., Sun)
    - Average spend per transaction on weekends vs weekdays
    - Percentage of total budget spent on weekends
    - Top categories dominant on weekends vs weekdays
    """
    expenses = get_expense_dataframe(df)
    if expenses.empty:
        return {
            "weekday_spend": 0.0,
            "weekend_spend": 0.0,
            "weekend_spend_percentage": 0.0,
            "weekday_avg_txn": 0.0,
            "weekend_avg_txn": 0.0,
            "day_of_week_breakdown": pd.DataFrame(),
            "weekend_top_categories": pd.DataFrame(),
            "weekday_top_categories": pd.DataFrame(),
        }

    weekday_df = expenses[~expenses["is_weekend"]]
    weekend_df = expenses[expenses["is_weekend"]]

    weekday_spend = float(weekday_df["amount"].sum())
    weekend_spend = float(weekend_df["amount"].sum())
    total_spend = weekday_spend + weekend_spend

    weekend_pct = (weekend_spend / total_spend * 100) if total_spend > 0 else 0.0
    weekday_avg_txn = float(weekday_df["amount"].mean()) if not weekday_df.empty else 0.0
    weekend_avg_txn = float(weekend_df["amount"].mean()) if not weekend_df.empty else 0.0

    # Day of week breakdown ordered Mon to Sun
    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    day_grp = (
        expenses.groupby(["day_name", "day_of_week"])
        .agg(total_spend=("amount", "sum"), avg_spend=("amount", "mean"), txn_count=("amount", "count"))
        .reset_index()
    )
    day_grp["day_name"] = pd.Categorical(day_grp["day_name"], categories=day_order, ordered=True)
    day_grp = day_grp.sort_values("day_of_week").reset_index(drop=True)

    # Top categories for weekend vs weekday
    weekend_cats = get_category_totals(weekend_df).head(5)
    weekday_cats = get_category_totals(weekday_df).head(5)

    return {
        "weekday_spend": round(weekday_spend, 2),
        "weekend_spend": round(weekend_spend, 2),
        "weekend_spend_percentage": round(weekend_pct, 1),
        "weekday_avg_txn": round(weekday_avg_txn, 2),
        "weekend_avg_txn": round(weekend_avg_txn, 2),
        "day_of_week_breakdown": day_grp,
        "weekend_top_categories": weekend_cats,
        "weekday_top_categories": weekday_cats,
    }


def detect_spending_anomalies(
    df: pd.DataFrame,
    std_dev_threshold: float = 2.0,
    rolling_window_days: int = 14,
    min_window_records: int = 5,
) -> pd.DataFrame:
    """
    Detects anomalous transactions and days exceeding `rolling_mean + std_dev_threshold * rolling_std`.

    Adds:
      - is_anomaly (bool)
      - rolling_mean (float)
      - rolling_std (float)
      - z_score (float)
      - anomaly_severity ('High' | 'Moderate' | 'Normal')
      - anomaly_reason (str)
    """
    expenses = get_expense_dataframe(df)
    if expenses.empty:
        return df.copy()

    sorted_df = expenses.sort_values("date").copy().reset_index(drop=True)

    # Compute rolling statistics over time window
    # Group by transaction sequence or date
    amounts = sorted_df["amount"]

    # Rolling window stats based on record count with min_periods
    rolling_mean = amounts.rolling(window=rolling_window_days, min_periods=min_window_records).mean()
    rolling_std = amounts.rolling(window=rolling_window_days, min_periods=min_window_records).std()

    # Fill initial window with expanding stats
    expanding_mean = amounts.expanding(min_periods=1).mean()
    expanding_std = amounts.expanding(min_periods=2).std().fillna(0.0)

    rolling_mean = rolling_mean.fillna(expanding_mean)
    rolling_std = rolling_std.fillna(expanding_std)
    # Avoid division by zero
    rolling_std = rolling_std.replace(0.0, amounts.std() if amounts.std() > 0 else 1.0)

    z_scores = (amounts - rolling_mean) / rolling_std
    z_scores = z_scores.fillna(0.0)

    is_anomaly = (z_scores >= std_dev_threshold) & (amounts > rolling_mean)

    severity = []
    reasons = []

    for idx, row in sorted_df.iterrows():
        z = z_scores.iloc[idx]
        amt = row["amount"]
        rm = rolling_mean.iloc[idx]
        
        if is_anomaly.iloc[idx]:
            if z >= 3.0:
                sev = "High"
            else:
                sev = "Moderate"
            
            diff = amt - rm
            pct_higher = (diff / rm * 100) if rm > 0 else 100.0
            reason = f"{z:.1f}σ above rolling mean (₹{amt:,.0f} vs expected ₹{rm:,.0f}, +{pct_higher:.0f}%)"
        else:
            sev = "Normal"
            reason = "Within expected statistical range"

        severity.append(sev)
        reasons.append(reason)

    sorted_df["rolling_mean"] = rolling_mean.round(2)
    sorted_df["rolling_std"] = rolling_std.round(2)
    sorted_df["z_score"] = z_scores.round(2)
    sorted_df["is_anomaly"] = is_anomaly
    sorted_df["anomaly_severity"] = severity
    sorted_df["anomaly_reason"] = reasons

    return sorted_df


def detect_daily_anomalies(
    df: pd.DataFrame, std_dev_threshold: float = 2.0
) -> pd.DataFrame:
    """
    Aggregates transactions into daily spend and detects anomalous spending days.
    """
    expenses = get_expense_dataframe(df)
    if expenses.empty:
        return pd.DataFrame()

    daily = (
        expenses.groupby("date")
        .agg(
            total_amount=("amount", "sum"),
            txn_count=("amount", "count"),
            merchants=("merchant", lambda s: ", ".join(list(dict.fromkeys(s))[:3])),
        )
        .reset_index()
        .sort_values("date")
    )

    rolling_mean = daily["total_amount"].rolling(window=7, min_periods=3).mean().fillna(daily["total_amount"].mean())
    rolling_std = daily["total_amount"].rolling(window=7, min_periods=3).std().fillna(daily["total_amount"].std())
    rolling_std = rolling_std.replace(0.0, 1.0)

    z_scores = (daily["total_amount"] - rolling_mean) / rolling_std
    daily["z_score"] = z_scores.round(2)
    daily["is_anomaly"] = (z_scores >= std_dev_threshold)
    daily["rolling_mean"] = rolling_mean.round(2)

    return daily
