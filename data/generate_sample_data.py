"""
Synthetic Transaction Data Generator for Personal Spending Pattern Analyzer.

Generates realistic, messy transaction datasets (200-300 rows spanning ~3 months)
simulating real-world Indian UPI, Debit Card, NetBanking, and Credit Card statements.
"""

from __future__ import annotations
import random
import os
from datetime import datetime, timedelta
import pandas as pd


# Seed for reproducible realistic generation
random.seed(42)

# Templates for synthetic transactions
DAILY_EXPENSES = [
    # (raw_template, min_amt, max_amt, is_weekend_boost, weight)
    ("UPI/{ref}/SWIGGY/{bank}", 180, 750, 2.5, 12),
    ("UPI/{ref}/ZOMATO/{bank}", 220, 950, 2.0, 10),
    ("POS*STARBUCKS COFFEE #{store}*MUMBAI", 280, 680, 1.8, 6),
    ("UPI/BLINKIT/QUICK/{ref}", 150, 1200, 1.2, 9),
    ("UPI/{ref}/ZEPTO_INSTANT/{bank}", 120, 850, 1.1, 7),
    ("INSTAMART BANGALORE TXN#{ref}", 200, 1400, 1.3, 8),
    ("UBER *TRIP {ref}", 140, 650, 0.8, 11),
    ("OLA CABS RIDE PAYMENT {ref}", 120, 520, 0.8, 8),
    ("CHAAYOS TEA CAFE {store}", 110, 320, 1.0, 6),
    ("BLUE TOKAI COFFEE ROASTERS", 240, 560, 1.5, 4),
    ("SHELL PETROL PUMP FUEL VPA@{bank}", 800, 2800, 1.4, 5),
    ("HPCL AUTO SERVICE STATION", 600, 2400, 1.2, 4),
    ("DELHI METRO SMART CARD RECHARGE", 200, 500, 0.5, 5),
    ("RAPIDO BIKE TAXI RIDE #{ref}", 45, 160, 0.6, 6),
    ("LOCAL KIRANA STORE UPI/PAYTM/{ref}", 50, 450, 1.0, 7),
]

WEEKEND_SURGE_EXPENSES = [
    ("POS*TOIT BREWPUB INDIRANAGAR", 1800, 4200),
    ("BARBEQUE NATION BUFFET DINNER", 1600, 3800),
    ("SOCIAL PUB DINING BANDRA", 1400, 3600),
    ("BOOKMYSHOW PVR CINEMAS TICKETS", 600, 1800),
    ("ZARA RETAIL CLOTHING MALL", 2200, 8500),
    ("H&M HENNES & MAURITZ STORE", 1500, 6200),
    ("DECATHLON SPORTS GEAR", 800, 3900),
    ("AMAZON INDIA SHOPPING ORD#{ref}", 450, 4800),
    ("FLIPKART INTERNET PVT LTD", 550, 3900),
]

MONTHLY_RECURRING_BILLS = [
    # (name, amount, day_range)
    ("HOUSE RENT TRANSFER TO LANDLORD", 32000, (1, 3)),
    ("APARTMENT MAINTENANCE SOCIETY", 4500, (2, 5)),
    ("AIRTEL BROADBAND HIGH SPEED FIBER", 1199, (5, 8)),
    ("JIO POSTPAID MOBILE FAMILY PLAN", 999, (6, 9)),
    ("TATA POWER ELECTRICITY BILL", 2450, (10, 14)),
    ("NETFLIX ENTERTAINMENT MONTHLY", 649, (12, 15)),
    ("SPOTIFY PREMIUM FAMILY PLAN", 179, (15, 18)),
    ("CULT.FIT GYM SUBSCRIPTION", 1850, (1, 4)),
    ("YOUTUBE PREMIUM SUBSCRIPTION", 189, (20, 22)),
    ("ZERODHA MONTHLY SIP MUTUAL FUND", 15000, (5, 7)),
]

SALARY_CREDITS = [
    ("SALARY CREDIT - ACME TECH CORP", 125000),
]

CONTROLLED_ANOMALIES = [
    # (day_offset, description, amount, note)
    (18, "APPLE STORE BKC - IPAD AIR PURCHASE", 54900, "High tech gadget purchase"),
    (42, "MAKEMYTRIP GOA VACATION FLIGHT & RESORT", 26500, "Travel spike"),
    (68, "IKEA HOME LIVING FURNITURE SET", 34200, "Home renovation spike"),
    (81, "CAR ANNUAL MAINTENANCE & TYRE REPLACEMENT", 18900, "Vehicle emergency"),
]

BANKS = ["HDFC", "ICICI", "SBI", "AXIS", "OKAXIS", "PAYTM", "KOTAK", "INDUS"]


def format_messy_amount(amount: float, style: int) -> str:
    """Formats amount with realistic messy currency strings."""
    if style == 0:
        return f"₹ {amount:,.2f}"
    elif style == 1:
        return f"Rs. {amount:,.2f}"
    elif style == 2:
        return f"INR {amount:.2f}"
    elif style == 3:
        return f"{amount:,.2f}"
    elif style == 4:
        return f"₹{amount:.0f}/-"
    elif style == 5:
        return f"({amount:,.2f})"  # Accounting format for debit
    return f"{amount:.2f}"


def format_messy_date(dt: datetime, style: int) -> str:
    """Formats datetime with realistic messy date patterns."""
    if style == 0:
        return dt.strftime("%Y-%m-%d")
    elif style == 1:
        return dt.strftime("%d/%m/%Y")
    elif style == 2:
        return dt.strftime("%d-%m-%Y")
    elif style == 3:
        return dt.strftime("%d-%b-%Y")
    elif style == 4:
        return dt.strftime("%m/%d/%Y")
    return dt.strftime("%Y-%m-%d %H:%M:%S")


def generate_synthetic_transactions(
    start_date: Optional[datetime] = None,
    num_days: int = 90,
    target_count: int = 260,
) -> pd.DataFrame:
    """
    Generates a realistic transaction history over `num_days` with:
    - Daily micro-expenses
    - Weekend dining/shopping surges
    - Monthly recurring bills
    - Salary credits
    - Controlled spending anomalies
    """
    if start_date is None:
        # 3 full months back from today
        start_date = datetime.now() - timedelta(days=num_days)

    records = []

    # 1. Salary Credits (1st of each month in period)
    curr = start_date
    while curr <= start_date + timedelta(days=num_days):
        if curr.day == 1:
            sal_desc, sal_amt = SALARY_CREDITS[0]
            records.append({
                "Date": format_messy_date(curr, random.choice([0, 1, 2, 3])),
                "Description": sal_desc,
                "Amount": format_messy_amount(sal_amt, random.choice([0, 1, 2, 3])),
                "Type": "Credit",
                "_dt": curr,
            })
            # Small investment on salary day
            records.append({
                "Date": format_messy_date(curr + timedelta(days=2), random.choice([0, 1, 2])),
                "Description": "GROWW DIRECT MUTUAL FUND SIP",
                "Amount": format_messy_amount(10000, random.choice([0, 1, 3])),
                "Type": "Debit",
                "_dt": curr + timedelta(days=2),
            })
        curr += timedelta(days=1)

    # 2. Monthly Recurring Bills
    months_seen = set()
    curr = start_date
    while curr <= start_date + timedelta(days=num_days):
        m_key = curr.strftime("%Y-%m")
        if m_key not in months_seen:
            months_seen.add(m_key)
            for bill_name, bill_amt, (d_start, d_end) in MONTHLY_RECURRING_BILLS:
                target_day = min(random.randint(d_start, d_end), 28)
                try:
                    bill_date = curr.replace(day=target_day)
                    if start_date <= bill_date <= start_date + timedelta(days=num_days):
                        records.append({
                            "Date": format_messy_date(bill_date, random.choice([0, 1, 2, 3])),
                            "Description": bill_name,
                            "Amount": format_messy_amount(bill_amt, random.choice([0, 1, 2, 3, 5])),
                            "Type": "Debit",
                            "_dt": bill_date,
                        })
                except ValueError:
                    pass
        curr += timedelta(days=1)

    # 3. Daily Transactions across the 90 days
    for d in range(num_days):
        day_date = start_date + timedelta(days=d)
        is_weekend = day_date.weekday() >= 5  # Sat or Sun

        # 2 to 4 transactions on weekdays, 3 to 6 on weekends
        num_txns = random.randint(3, 6) if is_weekend else random.randint(1, 4)

        for _ in range(num_txns):
            # Select template
            tmpl, min_a, max_a, weekend_boost, weight = random.choices(
                DAILY_EXPENSES,
                weights=[e[4] * (e[3] if is_weekend else 1.0) for e in DAILY_EXPENSES],
                k=1,
            )[0]

            ref = f"{random.randint(100000, 999999)}"
            store = f"{random.randint(101, 999)}"
            bank = random.choice(BANKS)
            raw_desc = tmpl.format(ref=ref, store=store, bank=bank)

            base_amt = random.uniform(min_a, max_a)
            if is_weekend and weekend_boost > 1.0:
                base_amt *= random.uniform(1.0, 1.3)

            records.append({
                "Date": format_messy_date(day_date, random.choice([0, 1, 2, 3, 4])),
                "Description": raw_desc,
                "Amount": format_messy_amount(round(base_amt, 2), random.choice([0, 1, 2, 3, 4])),
                "Type": "Debit",
                "_dt": day_date,
            })

        # Weekend surges
        if is_weekend and random.random() < 0.65:
            surge_tmpl, s_min, s_max = random.choice(WEEKEND_SURGE_EXPENSES)
            ref = f"{random.randint(100000, 999999)}"
            raw_desc = surge_tmpl.format(ref=ref) if "{ref}" in surge_tmpl else surge_tmpl
            surge_amt = random.uniform(s_min, s_max)
            records.append({
                "Date": format_messy_date(day_date, random.choice([0, 1, 2, 3])),
                "Description": raw_desc,
                "Amount": format_messy_amount(round(surge_amt, 2), random.choice([0, 1, 2, 3])),
                "Type": "Debit",
                "_dt": day_date,
            })

    # 4. Injected Controlled Anomalies
    for day_off, anom_desc, anom_amt, _ in CONTROLLED_ANOMALIES:
        anom_date = start_date + timedelta(days=day_off)
        if anom_date <= start_date + timedelta(days=num_days):
            records.append({
                "Date": format_messy_date(anom_date, random.choice([0, 1, 2])),
                "Description": anom_desc,
                "Amount": format_messy_amount(anom_amt, random.choice([0, 1, 2])),
                "Type": "Debit",
                "_dt": anom_date,
            })

    # Convert to DataFrame, sort by datetime, drop helper column
    df = pd.DataFrame(records)
    df = df.sort_values(by="_dt").reset_index(drop=True)
    df = df.drop(columns=["_dt"])

    return df


def main():
    """Generates and saves sample transaction CSV."""
    os.makedirs("data", exist_ok=True)
    out_path = os.path.join("data", "sample_transactions.csv")
    print(f"Generating synthetic transaction dataset (3 months, 250+ records)...")
    df = generate_synthetic_transactions(num_days=90)
    df.to_csv(out_path, index=False)
    print(f"Successfully generated {len(df)} transactions to {out_path}")
    print("\nPreview of first 10 rows:")
    print(df.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
