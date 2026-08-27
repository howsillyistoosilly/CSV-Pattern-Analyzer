# 💳 Personal Spending Pattern Analyzer

An intelligent, modular personal finance intelligence engine and interactive Streamlit dashboard. Ingests messy real-world bank & UPI transaction CSVs, standardizes and normalizes descriptions, categorizes spending using a hybrid **Rule-Based + TF-IDF Machine Learning Classifier** with confidence fallbacks, detects statistical spending anomalies, and generates natural language spending insights.

---

## 🌟 Key Features

- **Messy Data Ingestion & Cleaning**:
  - Automatically detects column schemas (dates, descriptions, amounts, debit/credit flags, or split debit/credit columns).
  - Handles messy date formats (`YYYY-MM-DD`, `DD/MM/YYYY`, `DD-Mon-YYYY`, `MM/DD/YYYY`, timestamps).
  - Cleans UPI metadata (`UPI/348201/SWIGGY/BARODA/Paytm`), POS prefixes (`POS*AMAZON PAY*MUMBAI`), order hashes, and brand variants.
  - Parses currency strings with symbols (`₹`, `$`, `Rs.`, `INR`, `,` thousand separators, and accounting format `(1,200.00)`).
- **Hybrid Categorization Engine**:
  - **Rule-Based Baseline**: Curated regex dictionary covering primary categories (*Food & Dining, Groceries, Transportation & Fuel, Shopping & E-Commerce, Bills & Utilities, Entertainment & Subscriptions, Health & Wellness, Travel, Investments, Income*).
  - **Machine Learning Layer**: TF-IDF (1-2 word n-grams) + calibrated `LogisticRegression` classifier trained on seed data and historical rules, allowing generalization to unseen merchant names.
  - **Confidence-Based Fallback**: High-confidence ML predictions ($\ge 0.60$) are used; low-confidence predictions fall back to rule-based matching, and unmatched items are tagged as *Other / Miscellaneous*.
- **Temporal & Behavioral Spending Analytics**:
  - Monthly spending by category with month-over-month growth calculations.
  - Weekday vs. Weekend spending dynamics (weekend spend %, daily average spend Mon–Sun, top weekend categories).
  - Leaderboard of top merchants and outlets.
- **Statistical Anomaly Detection**:
  - Flags transactions and daily spend spikes where amount is $> 2.0\sigma$ from rolling average.
  - Calculates z-scores, rolling means, deviation percentages, and severity tags (*High* vs. *Moderate*).
- **Auto-Generated Natural Language Insights**:
  - Surfaces actionable observations (e.g., *"Your Food & Dining spend this month is 40% higher than your 3-month average"* or *"Weekend spending accounts for 48% of total expenses"*).
- **Interactive Streamlit Dashboard**:
  - Toggle between pre-packaged realistic synthetic dataset (3 months, 300+ transactions) and custom CSV uploads.
  - Interactive Plotly donut charts, horizontal bar charts, daily timeline with rolling average trendlines and anomaly scatter overlays.
  - Searchable transaction ledger with categorization audit metrics and CSV download.

---

## 📁 Project Structure

```
.
├── data/
│   ├── generate_sample_data.py   # Realistic synthetic transaction generator (200-300+ rows, 3 months)
│   └── sample_transactions.csv   # Out-of-the-box synthetic dataset
├── src/
│   ├── __init__.py
│   ├── ingestion.py              # Schema detection, date parsing, merchant normalization, currency cleaning
│   ├── categorization.py         # Rule-based matcher, TF-IDF + Logistic Regression ML pipeline, fallback logic
│   ├── analysis.py               # Aggregations, weekday vs weekend analysis, rolling z-score anomaly detector
│   └── insights.py               # Auto-generated natural language spending insights
├── tests/
│   ├── __init__.py
│   ├── test_ingestion.py         # Unit tests for messy strings, dates, and amounts
│   ├── test_categorization.py    # Unit tests for rule match, ML training, fallback
│   └── test_analysis.py          # Unit tests for spend stats, weekend ratios, anomaly flags
├── .streamlit/
│   └── config.toml               # Streamlit theme & layout configuration
├── app.py                        # Polished Streamlit dashboard entrypoint
├── requirements.txt              # Project dependencies
└── README.md                     # Documentation & setup instructions
```

---

## 🚀 Quickstart & Setup

### 1. Prerequisites
- Python 3.9+

### 2. Create Virtual Environment & Install Dependencies
```bash
# Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Generate Sample Data (Optional)
A pre-generated sample dataset is already included in `data/sample_transactions.csv`. To re-generate fresh synthetic data:
```bash
python data/generate_sample_data.py
```

### 4. Run Unit Tests
```bash
pytest tests/ -v
```

### 5. Launch the Dashboard
```bash
streamlit run app.py
```
Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## 🧠 Categorization Architecture

```
                       ┌───────────────────────────────┐
                       │ Raw Transaction Description   │
                       └──────────────┬────────────────┘
                                      │
                                      ▼
                       ┌───────────────────────────────┐
                       │ Ingestion & Merchant Cleaner  │
                       │ (Strips UPI/POS noise, IDs)   │
                       └──────────────┬────────────────┘
                                      │
                         Cleaned Merchant & Description
                                      │
                                      ▼
                       ┌───────────────────────────────┐
                       │ TF-IDF + Logistic Regression  │
                       │ Model Confidence Evaluation   │
                       └──────────────┬────────────────┘
                                      │
                  ┌───────────────────┴───────────────────┐
                  ▼                                       ▼
       [Confidence >= 0.60]                    [Confidence < 0.60]
                  │                                       │
                  ▼                                       ▼
       ┌─────────────────────┐                 ┌─────────────────────┐
       │   Use ML Category   │                 │ Rule-Based Matcher  │
       │ (Source: ML Model)  │                 │  (Regex Dictionary) │
       └─────────────────────┘                 └──────────┬──────────┘
                                                          │
                                            ┌─────────────┴─────────────┐
                                            ▼                           ▼
                                      [Rule Matched]             [No Rule Match]
                                            │                           │
                                            ▼                           ▼
                                 ┌─────────────────────┐     ┌─────────────────────┐
                                 │  Use Rule Category  │     │ Other/Miscellaneous │
                                 │(Source: Rule-Based) │     │ (Source: Fallback)  │
                                 └─────────────────────┘     └─────────────────────┘
```

---

## 📊 Dashboard Preview

```
+---------------------------------------------------------------------------------------------+
| 💳 Personal Spending Pattern Analyzer                                                       |
| 💡 Insight: Surge in Food & Dining (+38% higher than 3-month average)                       |
+---------------------------------------------------------------------------------------------+
| [ Total Expenses ]  [ Daily Avg Spend ]  [ Weekend Share ]  [ Anomalies ]  [ Net Cashflow ] |
|     ₹1,48,200           ₹1,646                 42.5%             4             +₹76,800     |
+---------------------------------------------------------------------------------------------+
| [📊 Spending Breakdown] [📈 Timeline & Trends] [🗓️ Weekday vs. Weekend] [🚨 Anomaly Explorer]|
|                                                                                             |
|   🍩 Category Donut Chart         📊 Category Rankings (Bar)                                |
|   ----------------------------    --------------------------                                |
|   Food & Dining    (34%)          Food & Dining   ████████████  ₹50,388                     |
|   Bills & Utility  (24%)          Bills & Utility ████████      ₹35,598                     |
|   Shopping         (18%)          Shopping        ██████        ₹26,676                     |
|   Transportation   (14%)          Transportation  ████          ₹20,748                     |
+---------------------------------------------------------------------------------------------+
```

---

## 🧪 Testing

The repository comes with a full unit test suite covering:
- Currency symbol and negative accounting format extraction
- UPI / POS merchant normalization regexes
- Inconsistent and multi-format date parsing
- Scikit-learn TF-IDF model fitting and inference
- Rule matching and hybrid fallback resolution
- Rolling z-score anomaly calculation and severity tags
- Natural language insight generation logic

To run tests:
```bash
pytest tests/
```
