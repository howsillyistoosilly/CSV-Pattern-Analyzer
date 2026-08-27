"""Unit tests for ingestion and data cleaning module."""

import pytest
import pandas as pd
from src.ingestion import (
    clean_currency_string,
    clean_merchant_name,
    parse_flexible_date,
    detect_column_mapping,
    load_and_clean_transactions,
)


def test_clean_currency_string():
    # Standard numbers
    amt, t = clean_currency_string(100.5)
    assert amt == 100.5
    assert t is None

    # Negative number
    amt, t = clean_currency_string(-250.0)
    assert amt == 250.0
    assert t == "debit"

    # Indian Rupee symbol & comma
    amt, t = clean_currency_string("₹ 1,450.50")
    assert amt == 1450.5
    assert t is None

    # Rs. prefix with suffix /-
    amt, t = clean_currency_string("Rs. 2,999/-")
    assert amt == 2999.0

    # Currency code suffix
    amt, t = clean_currency_string("500.00 INR")
    assert amt == 500.0

    # Accounting parenthesis debit
    amt, t = clean_currency_string("(1,200.00)")
    assert amt == 1200.0
    assert t == "debit"

    # Dollar sign
    amt, t = clean_currency_string("$45.99")
    assert amt == 45.99

    # None and empty
    assert clean_currency_string(None) == (None, None)
    assert clean_currency_string("") == (None, None)


def test_clean_merchant_name():
    # UPI standard pattern
    assert clean_merchant_name("UPI/348291039/Swiggy/HDFC/Paytm") == "Swiggy"
    assert clean_merchant_name("UPI-SWIGGY-19283-@okaxis") == "Swiggy"
    assert clean_merchant_name("UPI/549102/ZOMATO/BARODA") == "Zomato"

    # POS / Card pattern
    assert clean_merchant_name("POS*STARBUCKS COFFEE #402*MUMBAI") == "Starbucks"
    assert clean_merchant_name("SWIGGY*ORDER123") == "Swiggy"
    assert clean_merchant_name("UBER *TRIP 12-OCT") == "Uber"
    assert clean_merchant_name("NETFLIX.COM PAYMENT") == "Netflix"

    # Empty / None
    assert clean_merchant_name(None) == "Unknown"
    assert clean_merchant_name("") == "Unknown"


def test_parse_flexible_date():
    # ISO format
    d1 = parse_flexible_date("2023-10-15")
    assert d1 is not None
    assert d1.year == 2023 and d1.month == 10 and d1.day == 15

    # Day-first format
    d2 = parse_flexible_date("15/10/2023")
    assert d2 is not None
    assert d2.year == 2023 and d2.month == 10 and d2.day == 15

    # Named month
    d3 = parse_flexible_date("15-Oct-2023")
    assert d3 is not None
    assert d3.year == 2023 and d3.month == 10 and d3.day == 15

    # Invalid
    assert parse_flexible_date("invalid_date") is None


def test_detect_column_mapping():
    df = pd.DataFrame({
        "Txn_Date": ["2023-10-01"],
        "Narration": ["Swiggy Order"],
        "Withdrawal": ["₹ 450.00"],
        "Deposit": [""],
    })
    mapping = detect_column_mapping(df)
    assert mapping["date"] == "Txn_Date"
    assert mapping["description"] == "Narration"
    assert mapping["debit_col"] == "Withdrawal"
    assert mapping["credit_col"] == "Deposit"


def test_load_and_clean_transactions(tmp_path):
    csv_content = """Date,Description,Amount,Type
2023-10-01,UPI/382910/SWIGGY/HDFC,₹ 450.00,Debit
2023-10-02,SALARY CREDIT ACME,120000 INR,Credit
15/10/2023,POS*STARBUCKS COFFEE #101,Rs. 320.00,Debit
"""
    csv_file = tmp_path / "test_txns.csv"
    csv_file.write_text(csv_content)

    df = load_and_clean_transactions(str(csv_file))
    assert len(df) == 3
    assert "date" in df.columns
    assert "merchant" in df.columns
    assert "amount" in df.columns
    assert "type" in df.columns
    assert df.iloc[0]["merchant"] == "Swiggy"
    assert df.iloc[0]["amount"] == 450.0
    assert df.iloc[1]["type"] == "credit"
    assert df.iloc[2]["merchant"] == "Starbucks"
