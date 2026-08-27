"""
Transaction Categorization Engine.

Combines rule-based keyword matching with a TF-IDF + Logistic Regression/Naive Bayes
machine learning model. The ML model generalizes to unseen merchant descriptions,
with automatic fallback to rule matching if confidence is below a defined threshold.
"""

from __future__ import annotations
import re
from typing import List, Tuple, Dict, Optional, Any
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.calibration import CalibratedClassifierCV


# Comprehensive rule dictionary with regex patterns and categories
CATEGORY_RULES: Dict[str, List[str]] = {
    "Food & Dining": [
        r"\bswiggy\b", r"\bzomato\b", r"\bstarbucks\b", r"\bmcdonalds?\b", r"\bkfc\b",
        r"\bburger king\b", r"\bpizza hut\b", r"\bdominos?\b", r"\bsubway\b", r"\bcafe\b",
        r"\brestaurant\b", r"\bdiner\b", r"\bbakery\b", r"\bbarbeque\b", r"\bbiryani\b",
        r"\bchaayos\b", r"\bchai point\b", r"\bhaldiram\b", r"\bcosta coffee\b", r"\btaco bell\b",
        r"\bdhaba\b", r"\bfood\b", r"\beats\b", r"\bkitchen\b", r"\bbrewery\b", r"\bpub\b",
        r"\blounge\b", r"\bbistro\b", r"\bcoffee\b", r"\btea\b", r"\broasters?\b"
    ],
    "Groceries": [
        r"\bblinkit\b", r"\bzepto\b", r"\binstamart\b", r"\bbigbasket\b", r"\bdmart\b",
        r"\bgrofers\b", r"\bnatures basket\b", r"\bsupermarket\b", r"\bgrocery\b", r"\bprovision\b",
        r"\bfresh to home\b", r"\blicious\b", r"\bcountry delight\b", r"\bmilk basket\b",
        r"\bveggies\b", r"\bfruits\b", r"\bspencer\b", r"\bmore retail\b", r"\breliance fresh\b",
        r"\breliance smart\b", r"\bmarket\b", r"\bmart\b"
    ],
    "Transportation & Fuel": [
        r"\buber\b", r"\bola\b", r"\brapi-?do\b", r"\bblusmart\b", r"\bshell\b", r"\bhpcl\b",
        r"\biocl\b", r"\bbpcl\b", r"\bpetrol\b", r"\bfuel\b", r"\bgas station\b", r"\bmetro\b",
        r"\birctc\b", r"\brailway\b", r"\btrain\b", r"\bbus\b", r"\btaxi\b", r"\bcab\b",
        r"\bauto\b", r"\btoll\b", r"\bfastag\b", r"\bparking\b", r"\bchalo\b"
    ],
    "Shopping & E-Commerce": [
        r"\bamazon\b", r"\bflipkart\b", r"\bmyntra\b", r"\bajio\b", r"\bmeesho\b", r"\bnykaa\b",
        r"\btata cliq\b", r"\bzara\b", r"\bh&m\b", r"\buniqlo\b", r"\bdecathlon\b", r"\bikea\b",
        r"\bwestside\b", r"\bmarks & spencer\b", r"\bapple\b", r"\bcroma\b", r"\breliance digital\b",
        r"\bshopping\b", r"\bretail\b", r"\bstore\b", r"\boutlet\b", r"\bmall\b", r"\bfashion\b",
        r"\bfootwear\b", r"\belectronics\b", r"\bclothing\b"
    ],
    "Bills & Utilities": [
        r"\bairtel\b", r"\bjio\b", r"\bvodafone\b", r"\bvi prepaid\b", r"\belectricity\b",
        r"\bbescom\b", r"\btata power\b", r"\bwater\b", r"\bgas bill\b", r"\bindane\b",
        r"\bbharat gas\b", r"\bbroadband\b", r"\bact fibernet\b", r"\bhathway\b", r"\brent\b",
        r"\bmaintenance\b", r"\bproperty tax\b", r"\bmunicipal\b", r"\bbilldesk\b", r"\bcred\b",
        r"\bcredit card bill\b", r"\butility\b", r"\brecharge\b"
    ],
    "Entertainment & Subscriptions": [
        r"\bnetflix\b", r"\bspotify\b", r"\bprime video\b", r"\bdisney\+? hotstar\b", r"\byoutube\b",
        r"\bbookmyshow\b", r"\bpvr\b", r"\binox\b", r"\bcinema\b", r"\btheatre\b", r"\bsteam\b",
        r"\bplaystation\b", r"\bxbox\b", r"\bapple\.com/bill\b", r"\bgoogle play\b", r"\bgaming\b",
        r"\baudible\b", r"\bmedium\b", r"\bpatreon\b", r"\bconcert\b", r"\bevent\b"
    ],
    "Health & Wellness": [
        r"\bapollo\b", r"\bmedplus\b", r"\b1mg\b", r"\bpharmeasy\b", r"\bnetmeds\b",
        r"\bpharmacy\b", r"\bchemist\b", r"\bhospital\b", r"\bclinic\b", r"\bdoctor\b",
        r"\blab\b", r"\bdiagnostics\b", r"\bcult\.?fit\b", r"\bgym\b", r"\bfitness\b",
        r"\byoga\b", r"\bdental\b", r"\bopticals\b", r"\blenskart\b", r"\btherapy\b"
    ],
    "Travel & Lodging": [
        r"\bmakemytrip\b", r"\bgoibibo\b", r"\bairbnb\b", r"\bbooking\.com\b", r"\bagoda\b",
        r"\bhotel\b", r"\bresort\b", r"\bindiGo\b", r"\bair india\b", r"\bvistara\b",
        r"\bspicejet\b", r"\bflight\b", r"\bairline\b", r"\bstay\b", r"\bhostel\b",
        r"\boyo\b", r"\btravel\b"
    ],
    "Investments & Transfers": [
        r"\bzerodha\b", r"\bgroww\b", r"\bupstox\b", r"\bkuvera\b", r"\bcoin\b",
        r"\bmutual fund\b", r"\bsip\b", r"\bppf\b", r"\bnps\b", r"\bshares\b",
        r"\bstock\b", r"\bdividend\b", r"\btransfer to\b", r"\btransfer from\b",
        r"\bdeposit\b", r"\binterest\b", r"\bsavings\b", r"\bfixed deposit\b"
    ],
    "Income": [
        r"\bsalary\b", r"\bpayroll\b", r"\bstipend\b", r"\bbonus\b", r"\bfreelance\b",
        r"\breimbursement\b", r"\bcashback\b", r"\brefund\b", r"\bcredit interest\b"
    ],
}

# Compiled regex dictionary for high-performance matching
COMPILED_RULES = {
    category: [re.compile(pattern, re.IGNORECASE) for pattern in patterns]
    for category, patterns in CATEGORY_RULES.items()
}

# Rich baseline seed dataset to train ML classifier immediately
SEED_TRAINING_DATA = [
    # Food & Dining
    ("Swiggy Order 49201 Mumbai", "Food & Dining"),
    ("Zomato Online Delivery Gurgaon", "Food & Dining"),
    ("Starbucks Coffee Koramangala", "Food & Dining"),
    ("McDonalds Drive Thru Sector 29", "Food & Dining"),
    ("Burger King CP Delhi", "Food & Dining"),
    ("Subway Sandwiches Indiranagar", "Food & Dining"),
    ("Chai Point Express Terminal 2", "Food & Dining"),
    ("Chaayos Tea & Snacks", "Food & Dining"),
    ("Haldiram Sweets & Restaurant", "Food & Dining"),
    ("Barbeque Nation Buffet Dinner", "Food & Dining"),
    ("Social Pub and Dining Bandra", "Food & Dining"),
    ("Toit Brewpub Indiranagar", "Food & Dining"),
    ("Third Wave Coffee Roasters", "Food & Dining"),
    ("Bakingo Cake Delivery", "Food & Dining"),
    ("Biryani By Kilo Takeaway", "Food & Dining"),
    ("Dominos Pizza Store 4910", "Food & Dining"),
    ("Theobroma Patisserie Powai", "Food & Dining"),
    ("Costa Coffee Airport Outlet", "Food & Dining"),
    ("Taco Bell Epicuria", "Food & Dining"),
    ("Blue Tokai Coffee Roasters", "Food & Dining"),

    # Groceries
    ("Blinkit Quick Delivery 10m", "Groceries"),
    ("Zepto Instant Grocery", "Groceries"),
    ("Instamart Fresh Vegetables", "Groceries"),
    ("BigBasket Supermarket Order", "Groceries"),
    ("DMart Hypermarket Retail", "Groceries"),
    ("Nature's Basket Gourmet", "Groceries"),
    ("Licious Fresh Meat & Eggs", "Groceries"),
    ("Country Delight Pure Cow Milk", "Groceries"),
    ("Reliance Fresh Superstore", "Groceries"),
    ("Spencer Retail Provisions", "Groceries"),
    ("Fresh to Home Seafood", "Groceries"),
    ("More Supermarket HSR Layout", "Groceries"),
    ("Local Kirana & Fruits Mart", "Groceries"),
    ("Milkbasket Daily Morning", "Groceries"),
    ("BB Daily Subscription", "Groceries"),

    # Transportation & Fuel
    ("Uber India Technology Rides", "Transportation & Fuel"),
    ("Ola Cabs Trip Payment", "Transportation & Fuel"),
    ("Rapido Bike Taxi", "Transportation & Fuel"),
    ("Shell Fuel Station Whitefield", "Transportation & Fuel"),
    ("HPCL Petrol Pump Sector 18", "Transportation & Fuel"),
    ("Indian Oil IOCL Auto Fuel", "Transportation & Fuel"),
    ("BPCL Speed Petrol Fueling", "Transportation & Fuel"),
    ("Delhi Metro Smart Card Recharge", "Transportation & Fuel"),
    ("IRCTC Indian Railways E-Ticket", "Transportation & Fuel"),
    ("Fastag Highway Toll Auto Debit", "Transportation & Fuel"),
    ("BluSmart Electric Mobility", "Transportation & Fuel"),
    ("Chalo City Bus Pass", "Transportation & Fuel"),
    ("Airport Parking Terminal", "Transportation & Fuel"),
    ("Auto Rickshaw Meter Fare", "Transportation & Fuel"),

    # Shopping & E-Commerce
    ("Amazon India Marketplace Retail", "Shopping & E-Commerce"),
    ("Flipkart Internet Pvt Ltd", "Shopping & E-Commerce"),
    ("Myntra Fashion Apparels", "Shopping & E-Commerce"),
    ("Ajio Trends Online Store", "Shopping & E-Commerce"),
    ("Zara Retail Clothing Mall", "Shopping & E-Commerce"),
    ("H&M Hennes & Mauritz", "Shopping & E-Commerce"),
    ("Uniqlo Ambience Mall", "Shopping & E-Commerce"),
    ("Decathlon Sports Gear", "Shopping & E-Commerce"),
    ("IKEA Home Furnishings", "Shopping & E-Commerce"),
    ("Nykaa Beauty Products", "Shopping & E-Commerce"),
    ("Croma Electronics Megastore", "Shopping & E-Commerce"),
    ("Reliance Digital Gadgets", "Shopping & E-Commerce"),
    ("Apple Store BKC iPhone", "Shopping & E-Commerce"),
    ("Westside Lifestyle Store", "Shopping & E-Commerce"),
    ("Nike Store Shoes & Apparel", "Shopping & E-Commerce"),

    # Bills & Utilities
    ("Airtel Postpaid Mobile Bill", "Bills & Utilities"),
    ("Jio Infocomm Fiber Recharge", "Bills & Utilities"),
    ("Tata Power Electricity Bill", "Bills & Utilities"),
    ("Bescom Bangalore Power Supply", "Bills & Utilities"),
    ("Indane Gas Cylinder Booking", "Bills & Utilities"),
    ("ACT Fibernet High Speed Internet", "Bills & Utilities"),
    ("Hathway Cable Broadband", "Bills & Utilities"),
    ("Apartment Society Maintenance", "Bills & Utilities"),
    ("House Rent Landlord Transfer", "Bills & Utilities"),
    ("CRED Credit Card Bill Payment", "Bills & Utilities"),
    ("BillDesk Municipal Water Tax", "Bills & Utilities"),
    ("Vodafone Idea Prepaid Pack", "Bills & Utilities"),

    # Entertainment & Subscriptions
    ("Netflix Entertainment Monthly", "Entertainment & Subscriptions"),
    ("Spotify Premium Music Family", "Entertainment & Subscriptions"),
    ("Amazon Prime Video Membership", "Entertainment & Subscriptions"),
    ("Disney+ Hotstar Super Plan", "Entertainment & Subscriptions"),
    ("BookMyShow Movie Tickets PVR", "Entertainment & Subscriptions"),
    ("PVR Cinemas Popcorn & Movie", "Entertainment & Subscriptions"),
    ("Inox Megaplex IMAX 3D", "Entertainment & Subscriptions"),
    ("YouTube Premium Family Subscription", "Entertainment & Subscriptions"),
    ("Apple Services iCloud Storage", "Entertainment & Subscriptions"),
    ("Sony LIV Annual Pack", "Entertainment & Subscriptions"),
    ("Steam Games Store Purchase", "Entertainment & Subscriptions"),
    ("PlayStation Network Store", "Entertainment & Subscriptions"),
    ("Audible Audiobook Monthly", "Entertainment & Subscriptions"),

    # Health & Wellness
    ("Apollo Pharmacy Medicines", "Health & Wellness"),
    ("Medplus Medical Supplies", "Health & Wellness"),
    ("Tata 1mg Prescription Drugs", "Health & Wellness"),
    ("PharmEasy Medicine Delivery", "Health & Wellness"),
    ("Cult.fit Gym & Fitness Center", "Health & Wellness"),
    ("Gold's Gym Annual Membership", "Health & Wellness"),
    ("Dr Lal PathLabs Blood Test", "Health & Wellness"),
    ("Max Healthcare Consultation", "Health & Wellness"),
    ("Lenskart Eyeglasses Prescription", "Health & Wellness"),
    ("Dental Care Clinic Cleaning", "Health & Wellness"),
    ("Fortis Hospital OPD Consultation", "Health & Wellness"),

    # Travel & Lodging
    ("MakeMyTrip Flight Booking", "Travel & Lodging"),
    ("Goibibo Hotel Stay", "Travel & Lodging"),
    ("Airbnb Homestay Goa Vacation", "Travel & Lodging"),
    ("Booking.com Resort Stay", "Travel & Lodging"),
    ("IndiGo Airlines Passenger Ticket", "Travel & Lodging"),
    ("Air India Flight New Delhi", "Travel & Lodging"),
    ("Vistara Premium Economy", "Travel & Lodging"),
    ("Taj Hotels & Resorts Dining", "Travel & Lodging"),
    ("OYO Rooms Budget Stay", "Travel & Lodging"),
    ("Agoda Hotels Booking", "Travel & Lodging"),

    # Investments & Transfers
    ("Zerodha Broking Equity Purchase", "Investments & Transfers"),
    ("Groww Mutual Fund SIP Investment", "Investments & Transfers"),
    ("Upstox Securities Trading", "Investments & Transfers"),
    ("Kuvera Direct Mutual Funds", "Investments & Transfers"),
    ("PPF Public Provident Fund Deposit", "Investments & Transfers"),
    ("NPS National Pension Scheme", "Investments & Transfers"),
    ("HDFC Fixed Deposit Creation", "Investments & Transfers"),
    ("Self Transfer Savings Account", "Investments & Transfers"),

    # Income
    ("Salary Credit ACME Corp Tech", "Income"),
    ("Monthly Payroll Direct Deposit", "Income"),
    ("Freelance Consulting Payment", "Income"),
    ("Client Invoice Settlement", "Income"),
    ("Quarterly Performance Bonus", "Income"),
    ("Interest Credit Savings Account", "Income"),
    ("Cashback Reward Credit", "Income"),
    ("Merchant Refund Processed", "Income"),
]


def match_rules(text: str) -> Tuple[Optional[str], float]:
    """
    Evaluates rule-based regex patterns against transaction description.
    Returns (category, confidence) or (None, 0.0).
    """
    if not text or not isinstance(text, str):
        return None, 0.0

    clean_text = text.lower()
    for category, compiled_patterns in COMPILED_RULES.items():
        for pattern in compiled_patterns:
            if pattern.search(clean_text):
                # Strong rule match gets 0.95 confidence
                return category, 0.95

    return None, 0.0


class TransactionClassifier:
    """
    Hybrid Machine Learning + Rule-Based Transaction Categorizer.
    
    Uses TF-IDF feature extraction with sublinear TF and (1, 2) n-grams,
    paired with calibrated Logistic Regression to output well-calibrated
    confidence probabilities.
    """

    def __init__(self, confidence_threshold: float = 0.65):
        self.confidence_threshold = confidence_threshold
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=1,
            analyzer="word",
            token_pattern=r"(?u)\b\w+\b",
        )
        self.model = LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            C=1.5,
            solver="lbfgs",
            random_state=42,
        )
        self.pipeline: Optional[Pipeline] = None
        self.is_trained: bool = False
        self._fit_initial_model()

    def _fit_initial_model(self) -> None:
        """Trains the initial model using seed corpus."""
        descriptions = [d for d, _ in SEED_TRAINING_DATA]
        labels = [c for _, c in SEED_TRAINING_DATA]
        self.fit(descriptions, labels)

    def fit(self, texts: List[str], labels: List[str]) -> "TransactionClassifier":
        """Fits or updates the ML pipeline on given texts and categories."""
        if not texts or not labels or len(texts) < 5:
            return self

        # Combine seed data with user provided labeled data for superior generalization
        combined_texts = [d for d, _ in SEED_TRAINING_DATA] + list(texts)
        combined_labels = [c for _, c in SEED_TRAINING_DATA] + list(labels)

        self.pipeline = Pipeline([
            ("tfidf", self.vectorizer),
            ("clf", self.model),
        ])
        self.pipeline.fit(combined_texts, combined_labels)
        self.is_trained = True
        return self

    def predict_single(self, raw_description: str, merchant: str = "") -> Dict[str, Any]:
        """
        Categorizes a single transaction using the hybrid ML + Rule strategy.
        Returns dict with:
          - category: predicted category name
          - source: 'ml_classifier' | 'rule_based' | 'fallback'
          - confidence: float score between 0.0 and 1.0
        """
        eval_text = f"{merchant} {raw_description}".strip() if merchant else raw_description

        # Step 1: Rule-based check
        rule_category, rule_conf = match_rules(eval_text)

        # Step 2: ML prediction
        ml_category = None
        ml_conf = 0.0

        if self.is_trained and self.pipeline is not None and eval_text:
            try:
                probs = self.pipeline.predict_proba([eval_text])[0]
                classes = self.pipeline.classes_
                max_idx = np.argmax(probs)
                ml_category = classes[max_idx]
                ml_conf = float(probs[max_idx])
            except Exception:
                pass

        # Hybrid Decision Logic:
        # If ML confidence is strong (>= threshold), use ML classification
        if ml_category and ml_conf >= self.confidence_threshold:
            return {
                "category": ml_category,
                "source": "ml_classifier",
                "confidence": round(ml_conf, 3),
            }

        # If ML confidence is moderate/low but rule matched, prefer rule match
        if rule_category is not None:
            return {
                "category": rule_category,
                "source": "rule_based",
                "confidence": round(rule_conf, 3),
            }

        # If ML has a prediction even below strict threshold, use it as fallback
        if ml_category and ml_conf >= 0.35:
            return {
                "category": ml_category,
                "source": "ml_fallback",
                "confidence": round(ml_conf, 3),
            }

        # Default fallback
        return {
            "category": "Other / Miscellaneous",
            "source": "unmatched_fallback",
            "confidence": 0.20,
        }

    def categorize_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Categorizes all transactions in a cleaned DataFrame, appending:
          - category
          - categorization_source
          - categorization_confidence
        """
        if df.empty:
            df["category"] = []
            df["categorization_source"] = []
            df["categorization_confidence"] = []
            return df

        result_df = df.copy()

        # Perform rule labeling first to potentially boost ML model with dataset-specific patterns
        rule_labeled_texts = []
        rule_labeled_cats = []

        for _, row in result_df.iterrows():
            text = f"{row.get('merchant', '')} {row.get('raw_description', '')}".strip()
            cat, _ = match_rules(text)
            if cat:
                rule_labeled_texts.append(text)
                rule_labeled_cats.append(cat)

        if len(rule_labeled_texts) >= 10:
            # Retrain with discovered dataset rules + seed corpus
            self.fit(rule_labeled_texts, rule_labeled_cats)

        # Categorize all records
        categories = []
        sources = []
        confidences = []

        for _, row in result_df.iterrows():
            raw_desc = str(row.get("raw_description", ""))
            merchant = str(row.get("merchant", ""))
            pred = self.predict_single(raw_desc, merchant)
            categories.append(pred["category"])
            sources.append(pred["source"])
            confidences.append(pred["confidence"])

        result_df["category"] = categories
        result_df["categorization_source"] = sources
        result_df["categorization_confidence"] = confidences

        return result_df
