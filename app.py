"""
Personal Spending Pattern Analyzer - Streamlit Application Entrypoint.

Provides an interactive dashboard to ingest bank/UPI CSV transactions,
categorize spending via hybrid Rule + TF-IDF ML classifiers, detect anomalies,
and visualize temporal/category insights.
"""

from __future__ import annotations
import os
import io
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.ingestion import load_and_clean_transactions
from src.categorization import TransactionClassifier
from src.analysis import (
    calculate_summary_kpis,
    get_monthly_category_breakdown,
    get_category_totals,
    get_weekday_vs_weekend_analysis,
    detect_spending_anomalies,
    detect_daily_anomalies,
)
from src.insights import generate_spending_insights, format_insights_headline

# Set Streamlit Page Configuration
st.set_page_config(
    page_title="Personal Spending Pattern Analyzer",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS styling for premium look and feel
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'Outfit', -apple-system, BlinkMacSystemFont, sans-serif;
}

.kpi-card {
    background: linear-gradient(135deg, rgba(30, 41, 59, 0.85), rgba(15, 23, 42, 0.95));
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 12px;
    padding: 18px 20px;
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.25);
    transition: transform 0.2s ease, border-color 0.2s ease;
}
.kpi-card:hover {
    transform: translateY(-2px);
    border-color: rgba(99, 102, 241, 0.4);
}
.kpi-label {
    font-size: 0.82rem;
    font-weight: 500;
    color: #94A3B8;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-bottom: 6px;
}
.kpi-value {
    font-size: 1.65rem;
    font-weight: 700;
    color: #F8FAFC;
    letter-spacing: -0.02em;
}
.kpi-sub {
    font-size: 0.78rem;
    color: #64748B;
    margin-top: 4px;
}

.insight-banner {
    background: linear-gradient(135deg, rgba(99, 102, 241, 0.15), rgba(168, 85, 247, 0.15));
    border-left: 4px solid #6366F1;
    border-radius: 8px;
    padding: 14px 18px;
    margin-bottom: 20px;
}
.insight-badge {
    display: inline-block;
    padding: 3px 8px;
    font-size: 0.72rem;
    font-weight: 700;
    border-radius: 9999px;
    text-transform: uppercase;
    margin-right: 8px;
}
.badge-alert { background: rgba(239, 68, 68, 0.2); color: #FCA5A5; border: 1px solid rgba(239, 68, 68, 0.4); }
.badge-trend { background: rgba(245, 158, 11, 0.2); color: #FCD34D; border: 1px solid rgba(245, 158, 11, 0.4); }
.badge-positive { background: rgba(34, 197, 94, 0.2); color: #86EFAC; border: 1px solid rgba(34, 197, 94, 0.4); }
.badge-info { background: rgba(59, 130, 246, 0.2); color: #93C5FD; border: 1px solid rgba(59, 130, 246, 0.4); }

.tag-ml {
    background: rgba(168, 85, 247, 0.15);
    color: #C084FC;
    padding: 2px 6px;
    border-radius: 4px;
    font-size: 0.75rem;
    font-weight: 600;
}
.tag-rule {
    background: rgba(34, 197, 94, 0.15);
    color: #4ADE80;
    padding: 2px 6px;
    border-radius: 4px;
    font-size: 0.75rem;
    font-weight: 600;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# Color Palette for Plotly Charts
CHART_THEME = "plotly_dark"
COLOR_PALETTE = [
    "#6366F1", "#EC4899", "#10B981", "#F59E0B", "#8B5CF6",
    "#3B82F6", "#14B8A6", "#F43F5E", "#EAB308", "#64748B"
]


@st.cache_resource
def get_classifier() -> TransactionClassifier:
    """Instantiates and caches the ML transaction classifier."""
    return TransactionClassifier(confidence_threshold=0.60)


@st.cache_data
def process_data(source_bytes: bytes, filename: str) -> pd.DataFrame:
    """Loads, cleans, and categorizes transaction data."""
    buffer = io.BytesIO(source_bytes)
    cleaned_df = load_and_clean_transactions(buffer)
    if cleaned_df.empty:
        return cleaned_df
    clf = get_classifier()
    categorized_df = clf.categorize_dataframe(cleaned_df)
    return categorized_df


def load_default_sample() -> pd.DataFrame:
    """Loads pre-generated synthetic dataset."""
    sample_path = os.path.join(os.path.dirname(__file__), "data", "sample_transactions.csv")
    if not os.path.exists(sample_path):
        from data.generate_sample_data import generate_synthetic_transactions
        df = generate_synthetic_transactions(num_days=90)
        os.makedirs(os.path.dirname(sample_path), exist_ok=True)
        df.to_csv(sample_path, index=False)
    
    with open(sample_path, "rb") as f:
        data_bytes = f.read()
    return process_data(data_bytes, "sample_transactions.csv")


# --- SIDEBAR CONTROLS ---
with st.sidebar:
    st.title("💳 Spending Analyzer")
    st.caption("AI-Powered Transaction Intelligence")
    st.markdown("---")

    # Data Source Selection
    st.subheader("📁 Data Source")
    data_source_type = st.radio(
        "Select Source",
        options=["Use Synthetic Sample Data (3 Months)", "Upload Bank / UPI CSV"],
        index=0,
    )

    raw_df = None
    if data_source_type == "Upload Bank / UPI CSV":
        uploaded_file = st.file_uploader(
            "Upload Statement CSV",
            type=["csv"],
            help="Supports standard bank exports, UPI statements, or exports with date, description, amount.",
        )
        if uploaded_file is not None:
            raw_bytes = uploaded_file.read()
            with st.spinner("Cleaning and categorizing transactions..."):
                raw_df = process_data(raw_bytes, uploaded_file.name)
        else:
            st.info("Please upload a CSV file to begin analysis.")
    else:
        with st.spinner("Loading synthetic dataset..."):
            raw_df = load_default_sample()

    st.markdown("---")

    # Filter Controls (Only if data loaded)
    filtered_df = pd.DataFrame()
    anomaly_threshold = 2.0

    if raw_df is not None and not raw_df.empty:
        st.subheader("⚙️ Analysis Settings")

        # Anomaly Sensitivity Slider
        anomaly_threshold = st.slider(
            "Anomaly Sensitivity (σ)",
            min_value=1.5,
            max_value=3.5,
            value=2.0,
            step=0.25,
            help="Number of standard deviations above rolling average to flag a transaction as an anomaly.",
        )

        # Date Filter
        min_date = raw_df["date"].min().date()
        max_date = raw_df["date"].max().date()
        selected_date_range = st.date_input(
            "Date Range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
        )

        if isinstance(selected_date_range, tuple) and len(selected_date_range) == 2:
            start_d, end_d = selected_date_range
            filtered_df = raw_df[
                (raw_df["date"].dt.date >= start_d) & (raw_df["date"].dt.date <= end_d)
            ].copy()
        else:
            filtered_df = raw_df.copy()

        # Category Multi-Select
        all_categories = sorted(raw_df["category"].unique().tolist())
        selected_categories = st.multiselect(
            "Filter Categories",
            options=all_categories,
            default=all_categories,
        )
        if selected_categories:
            filtered_df = filtered_df[filtered_df["category"].isin(selected_categories)]

        # Transaction Type Filter
        type_filter = st.selectbox(
            "Transaction Flow",
            options=["All Expenses & Incomes", "Expenses Only (Debits)", "Income Only (Credits)"],
            index=1,
        )
        if type_filter == "Expenses Only (Debits)":
            filtered_df = filtered_df[filtered_df["type"] == "debit"]
        elif type_filter == "Income Only (Credits)":
            filtered_df = filtered_df[filtered_df["type"] == "credit"]

        st.markdown("---")
        st.caption(f"Showing **{len(filtered_df)}** of **{len(raw_df)}** transactions")


# --- MAIN CONTENT AREA ---
if raw_df is None or raw_df.empty:
    st.title("💳 Personal Spending Pattern Analyzer")
    st.markdown(
        """
        Welcome! This analyzer surfaces hidden patterns, weekend vs. weekday habits,
        and statistical anomalies from messy bank and UPI transaction exports.

        👈 **Select 'Use Synthetic Sample Data'** in the sidebar to explore immediately,
        or upload your own bank CSV export.
        """
    )
    st.stop()

if filtered_df.empty:
    st.warning("No transactions match the selected filters. Please adjust the sidebar controls.")
    st.stop()

# Detect anomalies on filtered dataset
expenses_df = filtered_df[filtered_df["type"] == "debit"] if "type" in filtered_df.columns else filtered_df
analyzed_df = detect_spending_anomalies(filtered_df, std_dev_threshold=anomaly_threshold)
anomalies_only = analyzed_df[analyzed_df["is_anomaly"]]

# Generate Natural Language Insights
insights_list = generate_spending_insights(filtered_df)

# Header Section
st.title("💳 Personal Spending Pattern Analyzer")
st.markdown("AI-driven transaction classification, behavioral analytics & anomaly detection.")

# Top Insight Highlight Banner
if insights_list:
    top_insight = insights_list[0]
    badge_class = f"badge-{top_insight.get('type', 'info')}"
    st.markdown(
        f"""
        <div class="insight-banner">
            <span class="insight-badge {badge_class}">{top_insight.get('type', 'INSIGHT')}</span>
            <strong>{top_insight['title']}</strong>: {top_insight['message']}
        </div>
        """,
        unsafe_allow_html=True,
    )

# --- KPI METRICS ROW ---
kpis = calculate_summary_kpis(filtered_df)
wknd_stats = get_weekday_vs_weekend_analysis(filtered_df)

col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Total Expenses</div>
            <div class="kpi-value">₹{kpis['total_spend']:,.0f}</div>
            <div class="kpi-sub">{kpis['num_transactions']} debit transactions</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col2:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Daily Avg Spend</div>
            <div class="kpi-value">₹{kpis['avg_daily_spend']:,.0f}</div>
            <div class="kpi-sub">Across {kpis['num_days']} active days</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col3:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Weekend Share</div>
            <div class="kpi-value">{wknd_stats['weekend_spend_percentage']}%</div>
            <div class="kpi-sub">₹{wknd_stats['weekend_avg_txn']:,.0f} avg on weekends</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col4:
    anom_count = len(anomalies_only)
    anom_color = "#EF4444" if anom_count > 0 else "#10B981"
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Flagged Anomalies</div>
            <div class="kpi-value" style="color: {anom_color};">{anom_count}</div>
            <div class="kpi-sub">>{anomaly_threshold:.1f}σ above rolling mean</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col5:
    savings = kpis["net_savings"]
    sav_color = "#10B981" if savings >= 0 else "#EF4444"
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Net Cashflow</div>
            <div class="kpi-value" style="color: {sav_color};">₹{savings:,.0f}</div>
            <div class="kpi-sub">Income ₹{kpis['total_income']:,.0f}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("<br>", unsafe_allow_html=True)

# --- DASHBOARD TABS ---
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Spending Breakdown",
    "📈 Timeline & Trends",
    "🗓️ Weekday vs. Weekend",
    "🚨 Anomaly Explorer",
    "🔍 All Transactions & Audit",
])

# ==========================================
# TAB 1: SPENDING BREAKDOWN
# ==========================================
with tab1:
    c_left, c_right = st.columns([1, 1])

    category_totals = get_category_totals(filtered_df)

    with c_left:
        st.subheader("Category Distribution")
        if not category_totals.empty:
            fig_donut = px.pie(
                category_totals,
                names="category",
                values="amount",
                hole=0.55,
                color_discrete_sequence=COLOR_PALETTE,
                template=CHART_THEME,
            )
            fig_donut.update_traces(
                textposition="inside",
                textinfo="percent+label",
                hovertemplate="<b>%{label}</b><br>Total: ₹%{value:,.2f}<br>Share: %{percent}<extra></extra>",
            )
            fig_donut.update_layout(
                showlegend=False,
                margin=dict(t=20, b=20, l=20, r=20),
                height=360,
            )
            st.plotly_chart(fig_donut, use_container_width=True)
        else:
            st.info("No expense data to display.")

    with c_right:
        st.subheader("Spend by Category (Ranked)")
        if not category_totals.empty:
            fig_bar = px.bar(
                category_totals.sort_values("amount", ascending=True),
                x="amount",
                y="category",
                orientation="h",
                text="amount",
                color="amount",
                color_continuous_scale="Viridis",
                template=CHART_THEME,
            )
            fig_bar.update_traces(
                texttemplate="₹%{x:,.0f}",
                textposition="outside",
                hovertemplate="<b>%{y}</b><br>Spend: ₹%{x:,.2f}<extra></extra>",
            )
            fig_bar.update_layout(
                xaxis_title="Total Amount (₹)",
                yaxis_title="",
                coloraxis_showscale=False,
                margin=dict(t=20, b=20, l=20, r=20),
                height=360,
            )
            st.plotly_chart(fig_bar, use_container_width=True)

    # Top Merchants Leaderboard
    st.markdown("---")
    st.subheader("Top 10 Merchants & Outlets")
    if not expenses_df.empty:
        merchant_grp = (
            expenses_df.groupby(["merchant", "category"])
            .agg(total_spend=("amount", "sum"), count=("amount", "count"), avg_spend=("amount", "mean"))
            .reset_index()
            .sort_values("total_spend", ascending=False)
            .head(10)
        )
        merchant_grp["total_spend"] = merchant_grp["total_spend"].apply(lambda v: f"₹{v:,.2f}")
        merchant_grp["avg_spend"] = merchant_grp["avg_spend"].apply(lambda v: f"₹{v:,.2f}")
        merchant_grp.columns = ["Merchant", "Primary Category", "Total Spend", "Transactions", "Avg / Txn"]
        st.dataframe(merchant_grp, use_container_width=True, hide_index=True)


# ==========================================
# TAB 2: TIMELINE & TRENDS
# ==========================================
with tab2:
    st.subheader("Daily Spending & Rolling Trendline")
    
    # Prepare daily aggregate
    daily_df = detect_daily_anomalies(filtered_df, std_dev_threshold=anomaly_threshold)
    if not daily_df.empty:
        fig_time = go.Figure()

        # Daily spending bars
        fig_time.add_trace(go.Bar(
            x=daily_df["date"],
            y=daily_df["total_amount"],
            name="Daily Spend",
            marker_color="#6366F1",
            opacity=0.6,
            hovertemplate="<b>%{x|%d %b %Y}</b><br>Daily Total: ₹%{y:,.2f}<extra></extra>",
        ))

        # 7-day rolling mean line
        fig_time.add_trace(go.Scatter(
            x=daily_df["date"],
            y=daily_df["rolling_mean"],
            name="7-Day Rolling Mean",
            line=dict(color="#38BDF8", width=3),
            hovertemplate="Rolling Mean: ₹%{y:,.2f}<extra></extra>",
        ))

        # Highlight anomalies
        daily_anoms = daily_df[daily_df["is_anomaly"]]
        if not daily_anoms.empty:
            fig_time.add_trace(go.Scatter(
                x=daily_anoms["date"],
                y=daily_anoms["total_amount"],
                mode="markers",
                name="Anomalous Day",
                marker=dict(color="#EF4444", size=11, symbol="circle-open-dot", line=dict(width=2, color="#EF4444")),
                hovertemplate="🚨 <b>Anomalous Day!</b><br>Date: %{x|%d %b %Y}<br>Spend: ₹%{y:,.2f}<br>Z-Score: %{customdata:.1f}σ<extra></extra>",
                customdata=daily_anoms["z_score"],
            ))

        fig_time.update_layout(
            template=CHART_THEME,
            xaxis_title="Date",
            yaxis_title="Spend Amount (₹)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(t=40, b=20, l=20, r=20),
            height=420,
        )
        st.plotly_chart(fig_time, use_container_width=True)

    # Month-over-Month Category Trend
    st.markdown("---")
    st.subheader("Month-over-Month Category Shift")
    monthly_cat = get_monthly_category_breakdown(filtered_df)
    if not monthly_cat.empty:
        fig_monthly = px.bar(
            monthly_cat,
            x="year_month",
            y="amount",
            color="category",
            color_discrete_sequence=COLOR_PALETTE,
            template=CHART_THEME,
            barmode="stack",
        )
        fig_monthly.update_layout(
            xaxis_title="Month",
            yaxis_title="Total Spend (₹)",
            margin=dict(t=20, b=20, l=20, r=20),
            height=380,
        )
        st.plotly_chart(fig_monthly, use_container_width=True)


# ==========================================
# TAB 3: WEEKDAY VS. WEEKEND
# ==========================================
with tab3:
    st.subheader("Weekday vs. Weekend Spending Dynamics")

    w_col1, w_col2 = st.columns([1, 1])

    with w_col1:
        # Comparison metrics
        st.markdown(
            f"""
            <div style="background: rgba(30, 41, 59, 0.6); padding: 16px; border-radius: 8px; border: 1px solid rgba(255,255,255,0.05);">
                <h4 style="margin: 0 0 12px 0;">Spending Velocity Summary</h4>
                <p>🔹 <b>Weekday Spend:</b> ₹{wknd_stats['weekday_spend']:,.2f} (Avg ₹{wknd_stats['weekday_avg_txn']:,.2f}/txn)</p>
                <p>🔹 <b>Weekend Spend:</b> ₹{wknd_stats['weekend_spend']:,.2f} (Avg ₹{wknd_stats['weekend_avg_txn']:,.2f}/txn)</p>
                <p>🔹 <b>Weekend Share:</b> {wknd_stats['weekend_spend_percentage']}% of total expenses occurred on Saturday/Sunday.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("<br>", unsafe_allow_html=True)
        # Average Spend by Day of Week
        day_df = wknd_stats["day_of_week_breakdown"]
        if not day_df.empty:
            colors = ["#6366F1" if d not in ("Saturday", "Sunday") else "#EC4899" for d in day_df["day_name"]]
            fig_dow = px.bar(
                day_df,
                x="day_name",
                y="avg_spend",
                color="day_name",
                color_discrete_sequence=colors,
                template=CHART_THEME,
            )
            fig_dow.update_traces(
                texttemplate="₹%{y:,.0f}",
                textposition="outside",
                hovertemplate="<b>%{x}</b><br>Average Spend: ₹%{y:,.2f}<br>Total Txns: %{customdata}<extra></extra>",
                customdata=day_df["txn_count"],
            )
            fig_dow.update_layout(
                showlegend=False,
                xaxis_title="Day of Week",
                yaxis_title="Average Spend per Txn (₹)",
                margin=dict(t=20, b=20, l=20, r=20),
                height=340,
            )
            st.plotly_chart(fig_dow, use_container_width=True)

    with w_col2:
        st.subheader("Top Weekend Drivers vs. Weekday")
        top_wknd = wknd_stats["weekend_top_categories"]
        top_wkdy = wknd_stats["weekday_top_categories"]

        if not top_wknd.empty and not top_wkdy.empty:
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**🎉 Weekend Top Categories**")
                for _, r in top_wknd.iterrows():
                    st.markdown(f"- **{r['category']}**: ₹{r['amount']:,.0f} ({r['percentage']}%)")
            with c2:
                st.markdown("**💼 Weekday Top Categories**")
                for _, r in top_wkdy.iterrows():
                    st.markdown(f"- **{r['category']}**: ₹{r['amount']:,.0f} ({r['percentage']}%)")


# ==========================================
# TAB 4: ANOMALY EXPLORER
# ==========================================
with tab4:
    st.subheader("Flagged Spending Anomalies")
    st.caption(f"Transactions where amount is > {anomaly_threshold} standard deviations from the rolling average.")

    if not anomalies_only.empty:
        st.error(f"⚠️ {len(anomalies_only)} anomalous transactions detected!")

        # Format anomaly table
        anom_display = anomalies_only[[
            "date", "merchant", "category", "amount", "rolling_mean", "z_score", "anomaly_severity", "anomaly_reason"
        ]].copy()

        anom_display["date"] = anom_display["date"].dt.strftime("%d %b %Y")
        anom_display["amount"] = anom_display["amount"].apply(lambda v: f"₹{v:,.2f}")
        anom_display["rolling_mean"] = anom_display["rolling_mean"].apply(lambda v: f"₹{v:,.2f}")
        anom_display.columns = [
            "Date", "Merchant", "Category", "Amount", "Rolling Avg", "Z-Score (σ)", "Severity", "Explanation"
        ]

        st.dataframe(anom_display, use_container_width=True, hide_index=True)

        # Anomaly scatter visualization
        st.markdown("---")
        st.subheader("Anomaly Distribution Across Spending Timeline")
        fig_anom_scatter = px.scatter(
            analyzed_df,
            x="date",
            y="amount",
            color="is_anomaly",
            color_discrete_map={True: "#EF4444", False: "#6366F1"},
            size="amount",
            hover_data=["merchant", "category", "anomaly_reason"],
            template=CHART_THEME,
            labels={"is_anomaly": "Is Anomaly?"},
        )
        fig_anom_scatter.update_layout(
            xaxis_title="Transaction Date",
            yaxis_title="Amount (₹)",
            margin=dict(t=20, b=20, l=20, r=20),
            height=380,
        )
        st.plotly_chart(fig_anom_scatter, use_container_width=True)
    else:
        st.success(f"✅ No anomalous transactions found above {anomaly_threshold}σ threshold. Spending is consistent.")


# ==========================================
# TAB 5: RAW TRANSACTIONS & AUDIT
# ==========================================
with tab5:
    st.subheader("Transaction Ledger & Model Categorization Audit")

    search_query = st.text_input("🔎 Search Transactions (Merchant or Description)", "")
    display_df = filtered_df.copy()

    if search_query:
        mask = (
            display_df["merchant"].str.contains(search_query, case=False, na=False) |
            display_df["raw_description"].str.contains(search_query, case=False, na=False) |
            display_df["category"].str.contains(search_query, case=False, na=False)
        )
        display_df = display_df[mask]

    # Model Audit Summary Metrics
    if "categorization_source" in display_df.columns:
        source_counts = display_df["categorization_source"].value_counts()
        s_col1, s_col2, s_col3 = st.columns(3)
        with s_col1:
            st.metric("ML Classified", int(source_counts.get("ml_classifier", 0)))
        with s_col2:
            st.metric("Rule Matched", int(source_counts.get("rule_based", 0)))
        with s_col3:
            st.metric("Fallback / Other", int(source_counts.get("ml_fallback", 0) + source_counts.get("unmatched_fallback", 0)))

    # Table display
    table_cols = ["date", "merchant", "raw_description", "category", "amount", "type", "categorization_source", "categorization_confidence"]
    available_cols = [c for c in table_cols if c in display_df.columns]
    
    formatted_table = display_df[available_cols].copy()
    formatted_table["date"] = formatted_table["date"].dt.strftime("%Y-%m-%d")
    formatted_table["amount"] = formatted_table["amount"].apply(lambda v: f"₹{v:,.2f}")

    st.dataframe(formatted_table, use_container_width=True, hide_index=True)

    # Download CSV export
    csv_bytes = display_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="📥 Download Cleaned & Categorized CSV",
        data=csv_bytes,
        file_name="categorized_spending_data.csv",
        mime="text/csv",
    )

# Footer
st.markdown("---")
st.caption("Personal Spending Pattern Analyzer • Built with Python & Streamlit")
