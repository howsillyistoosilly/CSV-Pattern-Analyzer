"""
Data Ingestion Module for Personal Spending Pattern Analyzer.

Handles loading, standardizing schema, parsing messy dates,
cleaning currency amounts, and normalizing messy merchant/UPI transaction descriptions.
"""

from __future__ import annotations
import re
from typing import Union, BinaryIO, Optional, Tuple, Dict
import pandas as pd
import numpy as np
from dateutil import parser as date_parser


# Common keywords indicating debit or credit in bank statements
DEBIT_KEYWORDS = {"dr", "debit", "debited", "withdrawal", "payment", "spend", "paid", "expense", "out"}
CREDIT_KEYWORDS = {"cr", "credit", "credited", "deposit", "salary", "refund", "cashback", "in"}

# Common noise patterns in transaction descriptions (UPI, POS, NetBanking, Card codes)
UPI_PATTERN = re.compile(
    r"(?:UPI[/_-]|\bUPI\b|VPA\s*[:/-]?\s*[\w\.\-]+@[a-zA-Z]+|\b[A-Za-z0-9._%+-]+@[a-zA-Z]+\b)",
    re.IGNORECASE,
)
POS_PATTERN = re.compile(r"\b(?:POS|ECOM|IMPS|NEFT|RTGS|ATM|ACH|NACH|INB|WDL|FT|TPT)\b", re.IGNORECASE)
REF_NUM_PATTERN = re.compile(r"[/_-]?[0-9]{4,}[/_-]?", re.IGNORECASE)
ORD_NUM_PATTERN = re.compile(r"(?:ORDER|ORD|TXN|REF|INV|ID)[#:\s_-]*[A-Za-z0-9]+", re.IGNORECASE)
SPECIAL_CHARS = re.compile(r"[*#_/:;\\|~]+")


def clean_currency_string(val: Union[str, int, float, None]) -> Tuple[Optional[float], Optional[str]]:
    """
    Cleans a currency string or numeric value into a positive float and infers type if negative/bracketed.
    Handles:
      - "$1,250.50", "₹ 450.00", "Rs. 1,500/-", "1500.00 INR", "EUR 30.2"
      - Accounting format: "(150.00)" -> (150.0, "debit")
      - Signed values: "-50.00" -> (50.0, "debit"), "+1000.00" -> (1000.0, "credit")
    """
    if val is None or pd.isna(val):
        return None, None

    if isinstance(val, (int, float)):
        if np.isnan(val):
            return None, None
        inferred_type = "debit" if val < 0 else None
        return abs(float(val)), inferred_type

    s = str(val).strip()
    if not s:
        return None, None

    inferred_type = None

    # Check for accounting parentheses e.g. (1,234.50)
    if s.startswith("(") and s.endswith(")"):
        inferred_type = "debit"
        s = s[1:-1].strip()
    elif s.startswith("-"):
        inferred_type = "debit"
        s = s[1:].strip()
    elif s.startswith("+"):
        inferred_type = "credit"
        s = s[1:].strip()

    # Remove currency symbols and notations
    # ₹, $, €, £, ¥, Rs, Rs., INR, USD, EUR, GBP, /-, etc.
    s = re.sub(r"[₹$€£¥]", "", s)
    s = re.sub(r"\b(INR|USD|EUR|GBP|Rs\.?|CAD|AUD)\b", "", s, flags=re.IGNORECASE)
    s = re.sub(r"/-", "", s)
    
    # Remove commas used as thousands separators
    s = s.replace(",", "").strip()

    # Extract first valid decimal number
    match = re.search(r"[-+]?\d*\.?\d+", s)
    if match:
        try:
            amount = float(match.group(0))
            return abs(amount), inferred_type
        except ValueError:
            return None, None
    return None, None


def clean_merchant_name(description: Union[str, None]) -> str:
    """
    Cleans raw transaction narrations into normalized merchant names.
    Examples:
      - 'UPI/3849102/SWIGGY/HDFC' -> 'Swiggy'
      - 'POS*AMAZON PAY*MUMBAI' -> 'Amazon Pay'
      - 'SWIGGY*ORDER123' -> 'Swiggy'
      - 'UBER *TRIP 12-OCT' -> 'Uber'
      - 'STARBUCKS COFFEE #402' -> 'Starbucks Coffee'
      - 'SALARY CREDIT - OCT 2023' -> 'Salary Credit'
    """
    if not description or pd.isna(description):
        return "Unknown"

    text = str(description).strip()

    # If it's a standard UPI format e.g. "UPI/348201/SWIGGY/BARODA/Paytm" or "UPI-SWIGGY-1234"
    if "UPI" in text.upper() or "/" in text:
        parts = [p.strip() for p in re.split(r"[/_-]", text) if p.strip()]
        # Filter out purely numeric tokens, banking codes, and 'UPI'
        candidate_parts = []
        for p in parts:
            p_upper = p.upper()
            if p_upper in {"UPI", "DR", "CR", "IMPS", "NEFT", "RTGS", "PAYTM", "G组织的", "GPAY", "PHONEPE", "AXIS", "HDFC", "ICICI", "SBI", "OKAXIS", "OKHDFCBANK", "YESBANK"}:
                continue
            if re.match(r"^\d+$", p):
                continue
            if re.match(r"^[A-Za-z0-9._%+-]+@[a-zA-Z]+$", p):
                # Clean up email-like UPI IDs e.g. 'swiggy@icici' -> 'swiggy'
                clean_handle = p.split("@")[0]
                if len(clean_handle) > 2:
                    candidate_parts.append(clean_handle)
                continue
            if len(p) >= 2:
                candidate_parts.append(p)
        if candidate_parts:
            text = " ".join(candidate_parts)

    # Remove POS / Banking channel keywords
    text = POS_PATTERN.sub(" ", text)

    # Remove transaction IDs / Order IDs
    text = ORD_NUM_PATTERN.sub(" ", text)

    # Remove reference numbers (long digit sequences)
    text = REF_NUM_PATTERN.sub(" ", text)

    # Remove special punctuation characters (*, #, :, /, etc.)
    text = SPECIAL_CHARS.sub(" ", text)

    # Remove trailing/leading standalone numbers or single characters
    tokens = text.split()
    cleaned_tokens = []
    for t in tokens:
        # Ignore standalone digits or hex-like order hashes
        if re.match(r"^\d+$", t) and len(t) >= 3:
            continue
        if re.match(r"^[0-9a-fA-F]{6,}$", t):
            continue
        cleaned_tokens.append(t)

    cleaned = " ".join(cleaned_tokens).strip()

    if not cleaned:
        # Fallback if over-cleaned
        cleaned = str(description).strip()[:30]

    # Normalize casing: Title Case if all upper or all lower
    if cleaned.isupper() or cleaned.islower():
        cleaned = cleaned.title()

    # Common brand normalization dictionary for consistent aggregation
    brand_map = {
        r"\bswiggy\b": "Swiggy",
        r"\bzomato\b": "Zomato",
        r"\bblinkit\b": "Blinkit",
        r"\bzepto\b": "Zepto",
        r"\binstamart\b": "Instamart",
        r"\bamazon\b": "Amazon",
        r"\bflipkart\b": "Flipkart",
        r"\bmyntra\b": "Myntra",
        r"\buber\b": "Uber",
        r"\bola\b": "Ola",
        r"\bstarbucks\b": "Starbucks",
        r"\bmcdonalds?\b": "McDonald's",
        r"\bnetflix\b": "Netflix",
        r"\bspotify\b": "Spotify",
        r"\bairtel\b": "Airtel",
        r"\bjio\b": "Jio",
        r"\bcult\.?fit\b": "Cult.fit",
        r"\bapollo\b": "Apollo Pharmacy",
        r"\bzerodha\b": "Zerodha",
        r"\bgroww\b": "Groww",
        r"\bshell\b": "Shell",
        r"\bapple\b": "Apple",
        r"\bbookmyshow\b": "BookMyShow",
    }

    for pattern, normalized_brand in brand_map.items():
        if re.search(pattern, cleaned, re.IGNORECASE):
            return normalized_brand

    return cleaned


def parse_flexible_date(val: Union[str, pd.Timestamp, None]) -> Optional[pd.Timestamp]:
    """
    Parses messy date strings with varying formats:
    - '2023-10-15', '15/10/2023', '10/15/2023', '15-Oct-2023', '2023.10.15 14:30:00'
    """
    if val is None or pd.isna(val):
        return None

    if isinstance(val, pd.Timestamp):
        return val

    s = str(val).strip()
    if not s:
        return None

    # Try fast mixed format parse
    try:
        dt = pd.to_datetime(s, format="mixed", dayfirst=True, errors="coerce")
        if not pd.isna(dt):
            return dt
    except Exception:
        pass

    # Fallback to dateutil parser
    try:
        dt = date_parser.parse(s, fuzzy=True, dayfirst=True)
        return pd.Timestamp(dt)
    except Exception:
        return None


def detect_column_mapping(df: pd.DataFrame) -> Dict[str, Optional[str]]:
    """
    Auto-detects semantic roles of columns in raw CSV/DataFrame.
    Returns mapping with keys: 'date', 'description', 'amount', 'type', 'debit_col', 'credit_col'.
    """
    cols = {c: str(c).lower().strip() for c in df.columns}
    mapping: Dict[str, Optional[str]] = {
        "date": None,
        "description": None,
        "amount": None,
        "type": None,
        "debit_col": None,
        "credit_col": None,
    }

    # 1. Date column
    date_candidates = ["date", "txn_date", "transaction_date", "trans_date", "booking_date", "value_date", "timestamp", "time"]
    for cand in date_candidates:
        for orig, low in cols.items():
            if cand == low or cand in low:
                mapping["date"] = orig
                break
        if mapping["date"]:
            break

    # 2. Description / Merchant column
    desc_candidates = ["description", "narration", "merchant", "particulars", "remarks", "payee", "details", "memo", "title", "name"]
    for cand in desc_candidates:
        for orig, low in cols.items():
            if cand == low or cand in low:
                mapping["description"] = orig
                break
        if mapping["description"]:
            break

    # 3. Separate Debit and Credit columns (common in bank statements)
    for orig, low in cols.items():
        if low in {"debit", "dr", "withdrawal", "withdrawals", "debit_amount", "paid_out", "expense"}:
            mapping["debit_col"] = orig
        elif low in {"credit", "cr", "deposit", "deposits", "credit_amount", "paid_in", "income"}:
            mapping["credit_col"] = orig

    # 4. Single Amount column
    if not (mapping["debit_col"] and mapping["credit_col"]):
        amount_candidates = ["amount", "txn_amount", "transaction_amount", "net_amount", "value", "total", "sum"]
        for cand in amount_candidates:
            for orig, low in cols.items():
                if cand == low or cand in low:
                    if orig not in (mapping["debit_col"], mapping["credit_col"]):
                        mapping["amount"] = orig
                        break
            if mapping["amount"]:
                break

    # 5. Type column (Debit / Credit)
    type_candidates = ["type", "txn_type", "transaction_type", "dr_cr", "cr_dr", "flow", "direction", "category_type"]
    for cand in type_candidates:
        for orig, low in cols.items():
            if cand == low or cand in low:
                mapping["type"] = orig
                break
        if mapping["type"]:
            break

    # Fallbacks if columns weren't found by exact name
    if mapping["date"] is None and len(df.columns) > 0:
        # Check first column for datetime
        mapping["date"] = df.columns[0]
    if mapping["description"] is None and len(df.columns) > 1:
        mapping["description"] = df.columns[1]
    if mapping["amount"] is None and not (mapping["debit_col"] and mapping["credit_col"]):
        # Find first numeric-like column
        for col in df.columns:
            if col not in (mapping["date"], mapping["description"], mapping["type"]):
                mapping["amount"] = col
                break

    return mapping


def load_and_clean_transactions(
    source: Union[str, BinaryIO, pd.DataFrame]
) -> pd.DataFrame:
    """
    Ingests transaction data from a file path, file buffer, or existing DataFrame,
    standardizes schema, cleans messy descriptions, amounts, and dates.

    Returns a standardized DataFrame with:
      - date (pd.Timestamp)
      - raw_description (str)
      - merchant (str)
      - amount (float)
      - type ('debit' | 'credit')
      - day_name (str: 'Monday', ...)
      - day_of_week (int: 0=Mon, 6=Sun)
      - is_weekend (bool)
      - year_month (str: 'YYYY-MM')
    """
    if isinstance(source, pd.DataFrame):
        raw_df = source.copy()
    else:
        raw_df = pd.read_csv(source)

    if raw_df.empty:
        return pd.DataFrame(columns=[
            "date", "raw_description", "merchant", "amount", "type",
            "day_name", "day_of_week", "is_weekend", "year_month"
        ])

    mapping = detect_column_mapping(raw_df)

    cleaned_records = []

    # Process row by row for robust handling
    for _, row in raw_df.iterrows():
        # 1. Date
        date_raw = row.get(mapping["date"]) if mapping["date"] else None
        dt = parse_flexible_date(date_raw)
        if dt is None:
            continue

        # 2. Description / Merchant
        raw_desc = str(row.get(mapping["description"], "") or "").strip()
        merchant = clean_merchant_name(raw_desc)

        # 3. Amount & Type
        amount: Optional[float] = None
        txn_type: Optional[str] = None

        if mapping["debit_col"] and mapping["credit_col"]:
            debit_val, _ = clean_currency_string(row.get(mapping["debit_col"]))
            credit_val, _ = clean_currency_string(row.get(mapping["credit_col"]))

            if debit_val and debit_val > 0:
                amount = debit_val
                txn_type = "debit"
            elif credit_val and credit_val > 0:
                amount = credit_val
                txn_type = "credit"
        
        if amount is None and mapping["amount"]:
            amt_val, inferred_type = clean_currency_string(row.get(mapping["amount"]))
            if amt_val is not None:
                amount = amt_val
                if inferred_type:
                    txn_type = inferred_type

        # Check explicit type column
        if txn_type is None and mapping["type"]:
            type_raw = str(row.get(mapping["type"], "")).lower().strip()
            if any(k in type_raw for k in DEBIT_KEYWORDS):
                txn_type = "debit"
            elif any(k in type_raw for k in CREDIT_KEYWORDS):
                txn_type = "credit"

        # Default fallback for type: assume debit unless description implies credit
        if txn_type is None:
            desc_lower = raw_desc.lower()
            if any(k in desc_lower for k in CREDIT_KEYWORDS):
                txn_type = "credit"
            else:
                txn_type = "debit"

        if amount is None or amount <= 0:
            continue

        cleaned_records.append({
            "date": dt,
            "raw_description": raw_desc,
            "merchant": merchant,
            "amount": float(amount),
            "type": txn_type,
            "day_name": dt.strftime("%A"),
            "day_of_week": int(dt.dayofweek),
            "is_weekend": bool(dt.dayofweek >= 5),
            "year_month": dt.strftime("%Y-%m"),
        })

    if not cleaned_records:
        return pd.DataFrame(columns=[
            "date", "raw_description", "merchant", "amount", "type",
            "day_name", "day_of_week", "is_weekend", "year_month"
        ])

    clean_df = pd.DataFrame(cleaned_records)
    clean_df = clean_df.sort_values(by="date", ascending=True).reset_index(drop=True)
    return clean_df
