"""
Automated Spending Insight Generation Module.

Analyzes categorized transactions and anomaly metrics to generate concise,
actionable, natural-language spending insights and alerts.
"""

from __future__ import annotations
from typing import List, Dict, Any, Optional
import pandas as pd
from .analysis import (
    get_monthly_category_breakdown,
    get_weekday_vs_weekend_analysis,
    get_category_totals,
    detect_spending_anomalies,
)


def generate_spending_insights(df: pd.DataFrame) -> List[Dict[str, str]]:
    """
    Generates structured natural language insights based on spending data:
    Returns a list of dicts with keys:
      - 'type': 'alert' | 'trend' | 'info' | 'positive'
      - 'title': Short punchy headline
      - 'message': Detailed contextual insight
      - 'metric': Key numeric highlight (e.g. '+42%', '₹24,999')
    """
    insights: List[Dict[str, str]] = []

    if df.empty:
        return [
            {
                "type": "info",
                "title": "No Data Available",
                "message": "Upload a transaction CSV or load sample data to see personalized spending insights.",
                "metric": "-",
            }
        ]

    expenses = df[df["type"] == "debit"] if "type" in df.columns else df
    if expenses.empty:
        return [
            {
                "type": "info",
                "title": "No Expense Transactions",
                "message": "No debit/expense records found in the provided transaction dataset.",
                "metric": "-",
            }
        ]

    # 1. Month-over-Month & Monthly Category Comparison Insights
    monthly_cat = get_monthly_category_breakdown(expenses)
    months = sorted(monthly_cat["year_month"].unique())

    if len(months) >= 2:
        latest_month = months[-1]
        prev_months = months[:-1]

        # Calculate average monthly spend per category in historical months
        hist_df = monthly_cat[monthly_cat["year_month"].isin(prev_months)]
        hist_avg = hist_df.groupby("category")["amount"].mean()

        latest_df = monthly_cat[monthly_cat["year_month"] == latest_month]

        for _, row in latest_df.iterrows():
            cat = row["category"]
            curr_amt = row["amount"]
            if cat in hist_avg and hist_avg[cat] > 1000:
                avg_amt = hist_avg[cat]
                diff_pct = ((curr_amt - avg_amt) / avg_amt) * 100

                if diff_pct >= 25.0:
                    insights.append({
                        "type": "alert",
                        "title": f"Surge in {cat}",
                        "message": (
                            f"Your {cat} spend in {latest_month} (₹{curr_amt:,.0f}) is "
                            f"{diff_pct:.0f}% higher than your {len(prev_months)}-month average (₹{avg_amt:,.0f})."
                        ),
                        "metric": f"+{diff_pct:.0f}%",
                    })
                elif diff_pct <= -25.0:
                    insights.append({
                        "type": "positive",
                        "title": f"Reduced {cat} Spending",
                        "message": (
                            f"Great job! Your {cat} spend in {latest_month} (₹{curr_amt:,.0f}) dropped "
                            f"{abs(diff_pct):.0f}% compared to your earlier average."
                        ),
                        "metric": f"-{abs(diff_pct):.0f}%",
                    })

    # 2. Weekend vs Weekday Spending Behavior Insight
    weekend_info = get_weekday_vs_weekend_analysis(expenses)
    weekend_pct = weekend_info["weekend_spend_percentage"]
    weekend_avg_txn = weekend_info["weekend_avg_txn"]
    weekday_avg_txn = weekend_info["weekday_avg_txn"]

    if weekend_pct >= 40.0:
        top_weekend_cats = weekend_info["weekend_top_categories"]
        top_cat_names = ", ".join(top_weekend_cats["category"].head(2).tolist()) if not top_weekend_cats.empty else "Dining & Leisure"
        insights.append({
            "type": "trend",
            "title": "High Weekend Spending Velocity",
            "message": (
                f"Weekend spending represents {weekend_pct:.1f}% of your total budget (average ₹{weekend_avg_txn:,.0f}/transaction "
                f"vs ₹{weekday_avg_txn:,.0f} on weekdays), driven primarily by {top_cat_names}."
            ),
            "metric": f"{weekend_pct:.0f}% on weekends",
        })

    # 3. Anomaly Insight
    anomalies_df = detect_spending_anomalies(expenses, std_dev_threshold=2.0)
    anomalies = anomalies_df[anomalies_df["is_anomaly"]]

    if not anomalies.empty:
        top_anomaly = anomalies.sort_values("amount", ascending=False).iloc[0]
        top_amt = top_anomaly["amount"]
        top_merch = top_anomaly["merchant"]
        top_date = top_anomaly["date"].strftime("%d %b %Y") if hasattr(top_anomaly["date"], "strftime") else str(top_anomaly["date"])
        z_score = top_anomaly["z_score"]

        insights.append({
            "type": "alert",
            "title": f"Flagged {len(anomalies)} Spending Anomalies",
            "message": (
                f"Detected {len(anomalies)} transaction(s) exceeding 2 standard deviations from your rolling average. "
                f"Highest spike: ₹{top_amt:,.0f} at {top_merch} on {top_date} ({z_score:.1f}σ above rolling mean)."
            ),
            "metric": f"{len(anomalies)} flagged",
        })

    # 4. Top Category Share Insight
    cat_totals = get_category_totals(expenses)
    if not cat_totals.empty:
        top_cat = cat_totals.iloc[0]
        insights.append({
            "type": "info",
            "title": f"Top Expense Driver: {top_cat['category']}",
            "message": (
                f"{top_cat['category']} accounts for {top_cat['percentage']}% (₹{top_cat['amount']:,.0f}) "
                f"across {top_cat['count']} transactions in this period."
            ),
            "metric": f"{top_cat['percentage']}%",
        })

    return insights


def format_insights_headline(insights: List[Dict[str, str]]) -> str:
    """
    Returns the most urgent or significant insight formatted as a single banner string.
    """
    if not insights:
        return "Spending patterns are healthy and consistent with historical trends."

    # Priority: alert > trend > positive > info
    priority_order = {"alert": 0, "trend": 1, "positive": 2, "info": 3}
    sorted_insights = sorted(insights, key=lambda x: priority_order.get(x.get("type", "info"), 99))
    top_insight = sorted_insights[0]
    return f"💡 **{top_insight['title']}**: {top_insight['message']}"
