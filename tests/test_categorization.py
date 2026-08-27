"""Unit tests for categorization engine (Rules + ML classifier)."""

import pytest
import pandas as pd
from src.categorization import (
    match_rules,
    TransactionClassifier,
    CATEGORY_RULES,
)


def test_rule_matching():
    # Food
    cat, conf = match_rules("Swiggy Order 4920")
    assert cat == "Food & Dining"
    assert conf > 0.8

    # Groceries
    cat, _ = match_rules("Blinkit instant grocery delivery")
    assert cat == "Groceries"

    # Transportation
    cat, _ = match_rules("Uber Trip Bangalore")
    assert cat == "Transportation & Fuel"

    # Shopping
    cat, _ = match_rules("Amazon India Marketplace")
    assert cat == "Shopping & E-Commerce"

    # Unknown
    cat, _ = match_rules("Unrelated Random XYZ123")
    assert cat is None


def test_transaction_classifier_ml():
    clf = TransactionClassifier(confidence_threshold=0.5)
    
    # Test prediction on seen / similar keywords
    res1 = clf.predict_single("Swiggy Online Food")
    assert res1["category"] == "Food & Dining"
    assert res1["confidence"] > 0.5

    # Test prediction on unseen variations
    res2 = clf.predict_single("Uber Cab Airport Drop")
    assert res2["category"] == "Transportation & Fuel"

    # Test fallback on unknown description
    res3 = clf.predict_single("QXTL79901 RandomStringNonSense")
    assert res3["source"] in ("ml_fallback", "unmatched_fallback")


def test_categorize_dataframe():
    df = pd.DataFrame({
        "raw_description": ["UPI/SWIGGY/123", "AIRTEL BROADBAND BILL", "NETFLIX PAYMENT"],
        "merchant": ["Swiggy", "Airtel", "Netflix"],
        "amount": [350.0, 1199.0, 649.0],
        "type": ["debit", "debit", "debit"],
    })

    clf = TransactionClassifier()
    categorized_df = clf.categorize_dataframe(df)

    assert len(categorized_df) == 3
    assert "category" in categorized_df.columns
    assert "categorization_source" in categorized_df.columns
    assert "categorization_confidence" in categorized_df.columns

    assert categorized_df.iloc[0]["category"] == "Food & Dining"
    assert categorized_df.iloc[1]["category"] == "Bills & Utilities"
    assert categorized_df.iloc[2]["category"] == "Entertainment & Subscriptions"
