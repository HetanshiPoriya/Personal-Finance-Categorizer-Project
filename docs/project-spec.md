# Personal Finance Categorizer & Spend Predictor

> Upload a bank or UPI statement (PDF/CSV). The app extracts every transaction, **categorizes** it with an ML model, **flags unusual spending**, **detects subscriptions and recurring payments**, and **forecasts next month's spending** by category, all on an interactive dashboard.
> **Stack:** Python · pdfplumber / Camelot · pandas · scikit-learn · DistilBERT / MuRIL (Hugging Face) · Isolation Forest · LightGBM / Prophet · Streamlit · SQLite / DuckDB
> **Estimated time:** 5–6 weeks

---

## 1. What is this project?

Indian bank statements are messy. A single UPI payment looks like:

```
UPI/DR/412345678901/SWIGGY/YESB/swiggy.food@ybl/Payment from Phone
```

Nobody can understand their spending from hundreds of lines like this. This app turns a raw statement into answers:

- "You spent **₹8,450 on food delivery** this month, 32% more than usual."
- "**3 subscriptions** renew every month: Netflix ₹649, Spotify ₹119, Hotstar ₹299."
- "**Unusual:** ₹12,000 at an electronics store on 14 Dec."
- "Next month you'll likely spend **₹24,000 ± 3,000**. Food and travel are trending up."

### What makes it an ML project (not just a script)
1. **Text classification** of noisy merchant narrations, with a model that learns from user corrections
2. **Anomaly detection** on spending patterns
3. **Time-series forecasting** per category
4. **Recurring payment detection** (pattern mining)
5. All wrapped in a usable product with a dashboard

---

## 2. Features

### Core
- [ ] Upload PDF or CSV statements (multiple months, multiple banks)
- [ ] Parse transactions: date, narration, debit/credit, amount, balance
- [ ] Clean narrations and extract **merchant name** and **payment mode** (UPI, card, NEFT, IMPS, ATM, auto-debit)
- [ ] **Categorize** every transaction into ~15 categories
- [ ] User can correct a category, and the model learns (feedback loop)
- [ ] **Dashboard:** monthly totals, category breakdown, trends, top merchants
- [ ] **Anomaly detection:** unusual transactions and unusual months
- [ ] **Recurring payments:** subscriptions, rent, EMIs, SIPs
- [ ] **Forecast** next month's total and per-category spending, with a range
- [ ] **Budgets + alerts:** "Food budget 80% used with 10 days left"

### Nice to have
- [ ] Natural-language questions: "How much did I spend on Uber in November?" (LLM → pandas query)
- [ ] Export a monthly report (PDF)
- [ ] Savings suggestions ("Cancel unused subscriptions to save ₹X/year")
- [ ] Split detection (UPI transfers to friends → "shared expenses")
- [ ] Hindi / Hinglish narration support

---

## 3. Categories

| Category | Example narrations / merchants |
|---|---|
| Food & dining | Swiggy, Zomato, restaurants, cafés |
| Groceries | BigBasket, Blinkit, Zepto, DMart, kirana UPI |
| Transport | Uber, Ola, Rapido, metro recharge, fuel pumps |
| Travel | IRCTC, MakeMyTrip, airlines, hotels |
| Shopping | Amazon, Flipkart, Myntra, Ajio |
| Bills & utilities | Electricity, mobile recharge, broadband, gas |
| Rent & housing | Rent payments, maintenance |
| Subscriptions & entertainment | Netflix, Spotify, Hotstar, YouTube Premium, BookMyShow |
| Health | Pharmacies, hospitals, labs |
| Education | Fees, courses, books |
| EMI & loans | Loan auto-debits, credit card bill payments |
| Investments | SIPs, Zerodha, Groww, mutual funds |
| Transfers (people) | UPI to individuals, NEFT/IMPS to persons |
| Cash | ATM withdrawals |
| Income | Salary, refunds, interest, cashback |
| Other | Anything uncertain |

> Keep the category list in a config file (`categories.yaml`) so it can change without code changes.

---

## 4. Architecture

```
 ┌───────────────────────────────────────────────────────────────────────┐
 │                         STREAMLIT DASHBOARD                           │
 │   Upload · Transactions table (editable) · Insights · Forecast · Alerts│
 └────────────┬──────────────────────────────────────────────▲───────────┘
              │ PDF / CSV                                    │ results
              ▼                                              │
 ┌────────────────────────┐                                  │
 │ 1. INGESTION & PARSING │  bank detection → table extraction│
 │   pdfplumber / Camelot │  → per-bank parser → raw rows    │
 └────────────┬───────────┘                                  │
              ▼                                              │
 ┌────────────────────────┐                                  │
 │ 2. NORMALIZATION       │  dates, amounts, debit/credit,   │
 │                        │  dedupe, unified schema          │
 └────────────┬───────────┘                                  │
              ▼                                              │
 ┌────────────────────────┐                                  │
 │ 3. NARRATION PARSER    │  payment mode, merchant name,    │
 │   (regex + rules)      │  UPI handle, clean text          │
 └────────────┬───────────┘                                  │
              ▼                                              │
 ┌────────────────────────┐   ┌──────────────────────────┐   │
 │ 4. CATEGORIZER         │◄──│ User corrections store   │   │
 │  rules → ML model      │   │ (feedback → retraining)  │   │
 │  (TF-IDF+LR / DistilBERT)  └──────────────────────────┘   │
 └────────────┬───────────┘                                  │
              ▼                                              │
 ┌────────────────────────┐                                  │
 │ 5. ANALYTICS ENGINE    │                                  │
 │  ├─ Recurring detector │                                  │
 │  ├─ Anomaly detector   │                                  │
 │  ├─ Forecaster         │                                  │
 │  └─ Budget / alerts    │                                  │
 └────────────┬───────────┘                                  │
              ▼                                              │
 ┌────────────────────────┐                                  │
 │ 6. STORAGE             │──────────────────────────────────┘
 │  SQLite / DuckDB       │  transactions, corrections, budgets
 └────────────────────────┘

 All processing runs locally. No statement data leaves the machine.
```

---

## 5. Each part in detail

### 5.1 Ingestion and parsing

**Problem:** every bank's PDF looks different (columns, date formats, multi-line narrations, page headers).

**Approach:**
1. **Detect the bank** from text on page 1 (e.g. "HDFC BANK", "State Bank of India", IFSC prefix) → choose a parser.
2. **Extract tables:**
   - `pdfplumber` → `page.extract_tables()` for most text PDFs
   - `Camelot` (lattice/stream modes) for tricky layouts
   - Fallback: `page.extract_words()` with x-coordinates to rebuild columns
3. **Handle multi-line narrations:** a row with no date and no amount is a continuation of the previous row → merge.
4. **Password-protected PDFs** (common for Indian e-statements): ask the user for the password in the UI and open with `pdfplumber.open(path, password=...)`. Never store it.
5. **CSV / Excel:** map columns by fuzzy-matching headers ("Txn Date", "Value Dt", "Withdrawal Amt.", "Deposit Amt.").
6. **Scanned PDFs (bonus):** OCR with Tesseract / PaddleOCR.

**Parser design (one class per bank):**
```python
class StatementParser(ABC):
    bank_name: str
    @abstractmethod
    def can_parse(self, first_page_text: str) -> bool: ...
    @abstractmethod
    def parse(self, pdf) -> pd.DataFrame: ...     # raw rows

PARSERS = [HdfcParser(), SbiParser(), IciciParser(), AxisParser(), KotakParser(), GenericParser()]

def parse_statement(path, password=None):
    with pdfplumber.open(path, password=password) as pdf:
        text = pdf.pages[0].extract_text() or ""
        parser = next(p for p in PARSERS if p.can_parse(text))
        return parser.parse(pdf)
```
Start with **2 banks** (whichever you and friends use) + CSV, then add more.

### 5.2 Normalization (unified schema)

Every parser outputs the same columns:

| Column | Type | Example |
|---|---|---|
| `txn_id` | str | hash of date+amount+narration+balance |
| `date` | date | 2026-12-14 |
| `narration` | str | `UPI/DR/412345678901/SWIGGY/YESB/swiggy.food@ybl/Pay` |
| `amount` | Decimal | 450.00 |
| `direction` | enum | DEBIT / CREDIT |
| `balance` | Decimal | 23,550.00 |
| `bank` | str | HDFC |
| `account_mask` | str | XXXX1234 |

Steps:
- Parse dates in many formats (`14/12/26`, `14-Dec-2026`, `14 Dec 2026`) → `dateutil`
- Amounts: remove commas, `Cr`/`Dr` suffixes; convert to `Decimal`
- **Deduplicate** overlapping statements by `txn_id`
- **Sanity check:** running balance should match `previous balance ± amount`. Flag rows where it doesn't (catches parsing bugs).

### 5.3 Narration parser (feature extraction)

Turn noisy narrations into clean fields with regex rules:

| Raw narration (examples; formats vary by bank) | Mode | Merchant | Handle |
|---|---|---|---|
| `UPI/DR/412345678901/SWIGGY/YESB/swiggy.food@ybl/Pay` | UPI | SWIGGY | swiggy.food@ybl |
| `UPI-ZOMATO LTD-zomato@hdfcbank-HDFC0000001-412345` | UPI | ZOMATO | zomato@hdfcbank |
| `POS 4321XXXX DMART AVENUE SUPERMARKETS` | CARD | DMART | — |
| `ACH D- TP ACH ICICIBANK-LOAN123` | AUTO_DEBIT | ICICI LOAN | — |
| `NEFT-SBIN0001234-RAHUL SHARMA-SALARY` | NEFT | RAHUL SHARMA | — |
| `ATW-512345XXXXXX1234-S1ANMU12-MUMBAI` | ATM | — | — |
| `NETFLIX.COM` | CARD | NETFLIX | — |

**Extracted features:**
- `mode` (UPI / CARD / POS / NEFT / IMPS / ATM / ACH / OTHER)
- `merchant_raw` → `merchant_clean` (uppercase, remove digits, legal suffixes like PVT LTD, extra spaces)
- `upi_handle` and its domain (`@ybl`, `@okaxis`, `@paytm`); company handles often contain the brand
- `is_person`: a UPI handle that looks like a phone number or a personal name → likely a transfer to a person
- Amount, day of week, day of month, round amount (e.g. exactly ₹10,000 → rent or transfer)

**Merchant normalization dictionary** (`merchants.yaml`):
```yaml
SWIGGY: [SWIGGY, SWIGGY INSTAMART, BUNDL TECHNOLOGIES]
ZOMATO: [ZOMATO, ZOMATO LTD, ZOMATO MEDIA]
AMAZON: [AMAZON, AMZN, AMAZON PAY, AMAZONPAY]
UBER:   [UBER, UBER INDIA, UBER RIDES]
```
Use **fuzzy matching** (`rapidfuzz`) to map variants like `SWIGY` → `SWIGGY`.

### 5.4 Categorizer (the main ML part)

A **3-layer approach**: fast, accurate, and it improves over time.

```
Transaction
    │
    ▼
Layer 1: USER RULES      "Anything to rahul@okaxis = Rent"   (always wins)
    │ no match
    ▼
Layer 2: KNOWN MERCHANTS "SWIGGY → Food & dining"             (dictionary lookup)
    │ no match
    ▼
Layer 3: ML MODEL        predicts category + confidence
    │
    ├─ confidence ≥ 0.7 → assign
    └─ confidence < 0.7 → assign but mark "Needs review" in UI
```

#### Training data (the hard part)
There's no public dataset of Indian bank narrations, so build one:
1. **Your own + friends' statements** (with permission; anonymize names/numbers) → label ~500–1,000 transactions manually
2. **Synthetic data generator:** templates for each bank's narration format × a list of real merchant names per category × random IDs/amounts
   ```python
   template = "UPI/DR/{ref}/{merchant}/{bank}/{handle}/{note}"
   ```
   Generate ~10,000–20,000 labeled examples
3. **Weak labeling:** the merchant dictionary auto-labels many examples
4. Keep a **real, hand-labeled test set** (never synthetic) for honest evaluation

#### Models (start simple, then improve)

| Step | Model | Input | Why |
|---|---|---|---|
| Baseline | **TF-IDF (char n-grams 2–5) + Logistic Regression** | cleaned narration + mode | Fast, handles typos/abbreviations, strong baseline |
| Better | **LightGBM** on TF-IDF + numeric features | + amount, day, mode, is_person | Uses amount (rent is big, coffee is small) |
| Best | **Fine-tuned DistilBERT** (or **MuRIL** for Hinglish notes) | narration text | Understands unseen merchant names better |

**Character n-grams** are key: "SWIGGY", "SWIGY", "SWIGGYINSTAMART" share many 3-letter pieces, so the model generalizes.

**Fine-tuning DistilBERT:**
```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments

tok = AutoTokenizer.from_pretrained("distilbert-base-uncased")
model = AutoModelForSequenceClassification.from_pretrained(
    "distilbert-base-uncased", num_labels=len(CATEGORIES))
# input text: f"{mode} | {merchant_clean} | {narration_clean} | amount_bucket={bucket}"
args = TrainingArguments("out", num_train_epochs=4, per_device_train_batch_size=32,
                         learning_rate=3e-5, eval_strategy="epoch")
Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds).train()
```

**Confidence calibration:** check that "80% confident" really means ~80% correct (reliability plot; temperature scaling if needed).

#### Feedback loop (active learning)
- The user edits a category in the table → saved in a `corrections` table
- The correction also becomes a **user rule** for that merchant (instant fix)
- A **"Retrain" button** (or automatic after 50 new corrections) retrains the model including the corrections
- The "Needs review" queue shows **lowest-confidence** transactions first, so each correction teaches the model the most

#### Evaluation
- **Macro-F1** (main metric; small categories matter too), accuracy, per-category precision/recall
- Confusion matrix (e.g. Groceries vs Food confusion)
- Separate scores for **seen vs unseen merchants** (generalization)
- Target: macro-F1 > 0.85 on the real test set

### 5.5 Recurring payment detector

Finds subscriptions, rent, EMIs and SIPs.

**Algorithm:**
1. Group debits by `merchant_clean` (or UPI handle)
2. For each group with ≥ 3 transactions:
   - Compute gaps between dates → median gap
   - Check the gap is close to **7, 14, 30 or 365 days** (± a few days)
   - Check amounts are similar (coefficient of variation < 10%)
3. Mark as recurring with: frequency, typical amount, **next expected date**

```
NETFLIX: 05 Sep ₹649, 05 Oct ₹649, 05 Nov ₹649, 05 Dec ₹649
→ monthly, ₹649, next on 05 Jan
```

**Uses:** subscription list, "upcoming bills this week", known recurring payments fed into the forecast, and "missed payment?" alerts.

### 5.6 Anomaly detection

Two levels:

**A) Unusual single transactions**
- **Rule/statistical:** per category, flag if `amount > median + 3 × MAD` (robust z-score; works with little data)
- **Isolation Forest** on features: amount (log), category, day of week, hour (if available), is_new_merchant, days since last transaction with this merchant
- **New large merchant:** first-ever payment to a merchant above ₹5,000

**B) Unusual months / categories**
- Category spend this month vs its own history: flag if > mean + 2σ, or > 150% of the 3-month average

**Every anomaly gets a human reason:**
> "₹12,000 at CROMA — 6× your usual Shopping transaction (median ₹2,000) and a new merchant."

### 5.7 Spend forecaster

**Goal:** predict next month's total and per-category spending, with a range.

**Challenge:** a person may only have 6–24 months of data, so use simple, robust methods and pick the best per category.

**Approach:**
1. **Separate the predictable part:** recurring payments (rent, EMIs, subscriptions) are added directly from the recurring detector.
2. **Forecast the variable part** per category using **daily or weekly totals** (more data points than monthly):

| Model | When used |
|---|---|
| Moving average of the last 3 months | Baseline, always computed |
| Seasonal naive (same month last year) | If ≥ 13 months of data (Diwali shopping, etc.) |
| **Prophet** | Weekly seasonality + Indian holidays; gives intervals |
| **LightGBM (global model)** | Trained across *all* categories together, using lags, rolling means, month, festival flags; works better when each category alone has little data |

3. **Backtest** on the user's own history (predict each past month using only earlier data) → choose the best model per category by MAE.
4. **Prediction interval:** from Prophet's intervals or quantile LightGBM (P10–P90), e.g. "₹6,000–₹8,500".
5. **Month-to-date pacing:** "You've spent ₹14,000 by the 18th; at this pace you'll reach ₹23,500."

**Evaluation:** MAE and MAPE per category, compared with the moving-average baseline (the model must beat it, or the app uses the baseline).

### 5.8 Budgets and alerts
- User sets monthly budgets per category
- Alerts:
  - "Food: 80% of budget used, 12 days left"
  - "Forecast says you'll exceed Shopping budget by ₹2,000"
  - "Netflix renews in 3 days (₹649)"
  - "Unusual transaction detected"
- Shown as a banner/cards on the dashboard (bonus: email or Telegram bot)

### 5.9 Natural-language questions (bonus)
- "How much did I spend on Swiggy in November?" → LLM generates a **pandas/DuckDB query** over the transactions table → run it → show the answer + the query
- Safety: only allow SELECT queries on a read-only copy; show the query to the user

---

## 6. Dashboard (Streamlit pages)

| Page | Contents |
|---|---|
| **Upload** | Drag-and-drop PDFs/CSVs, password field, bank auto-detected, parsing summary ("312 transactions, Sep–Dec 2026, balance check ✅") |
| **Overview** | This month's spend vs last month, income vs expense, savings rate, top 5 categories (donut), daily spend line |
| **Transactions** | Searchable, filterable table; editable category column; "Needs review" filter; confidence shown |
| **Categories** | Trend per category (stacked bar by month), top merchants per category |
| **Recurring** | Subscriptions, EMIs, rent: amount, frequency, next date, yearly cost |
| **Anomalies** | Flagged transactions with reasons; "This is fine" button (feedback) |
| **Forecast** | Next month total + per category with ranges; pacing for the current month; backtest accuracy |
| **Budgets** | Set budgets; progress bars; alerts |
| **Ask** (bonus) | Natural-language questions |

Charts: Plotly (interactive).

---

## 7. Data model (SQLite / DuckDB)

```sql
CREATE TABLE transactions (
  txn_id          TEXT PRIMARY KEY,
  date            DATE NOT NULL,
  narration       TEXT NOT NULL,
  amount          DECIMAL(12,2) NOT NULL,
  direction       TEXT NOT NULL,        -- DEBIT | CREDIT
  balance         DECIMAL(12,2),
  bank            TEXT,
  account_mask    TEXT,
  mode            TEXT,                 -- UPI | CARD | NEFT | ATM ...
  merchant        TEXT,
  upi_handle      TEXT,
  category        TEXT,
  category_source TEXT,                 -- RULE | MERCHANT | MODEL | USER
  confidence      REAL,
  is_recurring    BOOLEAN DEFAULT FALSE,
  is_anomaly      BOOLEAN DEFAULT FALSE,
  anomaly_reason  TEXT,
  uploaded_at     TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE corrections (
  txn_id       TEXT REFERENCES transactions(txn_id),
  old_category TEXT,
  new_category TEXT NOT NULL,
  corrected_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE user_rules (
  id        INTEGER PRIMARY KEY,
  match_on  TEXT NOT NULL,              -- MERCHANT | UPI_HANDLE | KEYWORD
  pattern   TEXT NOT NULL,
  category  TEXT NOT NULL
);

CREATE TABLE budgets (
  category  TEXT PRIMARY KEY,
  monthly_limit DECIMAL(12,2) NOT NULL
);

CREATE TABLE recurring (
  merchant       TEXT PRIMARY KEY,
  frequency_days INTEGER,
  typical_amount DECIMAL(12,2),
  next_expected  DATE,
  category       TEXT
);
```

---

## 8. Project structure

```
finance-categorizer/
├── README.md
├── pyproject.toml
├── Makefile                      (make train, make app, make test)
├── configs/
│   ├── categories.yaml
│   ├── merchants.yaml            (merchant → aliases, default category)
│   └── settings.yaml             (thresholds, model choice)
├── data/
│   ├── raw/                      (gitignored: real statements NEVER committed)
│   ├── labeled/                  (anonymized, hand-labeled)
│   └── synthetic/
├── src/fincat/
│   ├── parsing/
│   │   ├── base.py               (StatementParser ABC)
│   │   ├── hdfc.py · sbi.py · icici.py · generic.py
│   │   ├── csv_parser.py
│   │   └── normalize.py          (schema, dates, amounts, dedupe, balance check)
│   ├── features/
│   │   ├── narration.py          (regex: mode, merchant, UPI handle)
│   │   └── merchant_normalizer.py (rapidfuzz + aliases)
│   ├── categorize/
│   │   ├── rules.py              (user rules + merchant dictionary)
│   │   ├── synthetic.py          (training data generator)
│   │   ├── train_baseline.py     (TF-IDF + LR / LightGBM)
│   │   ├── train_transformer.py  (DistilBERT fine-tuning)
│   │   ├── predict.py            (layered categorizer)
│   │   └── evaluate.py           (macro-F1, confusion matrix, seen/unseen split)
│   ├── analytics/
│   │   ├── recurring.py
│   │   ├── anomalies.py
│   │   ├── forecast.py
│   │   └── budgets.py
│   ├── storage/db.py
│   └── privacy/anonymize.py      (mask names, phone numbers, account numbers)
├── app/
│   ├── Home.py                   (Streamlit entry)
│   └── pages/
│       ├── 1_Upload.py · 2_Overview.py · 3_Transactions.py · 4_Categories.py
│       ├── 5_Recurring.py · 6_Anomalies.py · 7_Forecast.py · 8_Budgets.py
├── models/                       (saved model files; gitignored or via Git LFS)
├── notebooks/
│   ├── 01_parsing_exploration.ipynb
│   ├── 02_categorizer_experiments.ipynb
│   └── 03_forecast_experiments.ipynb
├── sample_data/                  (FAKE demo statements so anyone can try the app)
└── tests/
    ├── test_parsers.py           (fixtures per bank)
    ├── test_narration.py         (many real-format examples)
    ├── test_recurring.py
    ├── test_anomalies.py
    └── test_forecast.py
```

---

## 9. Privacy and security (important: this is financial data)

- **Runs locally.** No statement data is sent to any server. If you add an LLM feature, use a local model (Ollama) or send only anonymized, aggregated data, and tell the user.
- **Never commit real statements** to GitHub. `.gitignore` covers `data/raw/`; use a pre-commit hook to block PDFs.
- **Anonymize** labeled training data: replace person names, phone numbers, account numbers, UPI IDs of individuals with placeholders.
- **Mask account numbers** in the UI (XXXX1234).
- **Don't store PDF passwords.**
- **Demo mode** uses fully synthetic statements (`sample_data/`), so the public demo has zero real data.

---

## 10. Build plan (5–6 weeks)

### Week 1: Parsing
- [ ] Project setup, configs, SQLite schema
- [ ] Parsers for 2 banks + CSV; password-protected PDFs
- [ ] Normalization + balance check + dedupe
- [ ] Synthetic statement generator (also used for the demo)
- [ ] Tests with fixture files per bank

### Week 2: Narration parsing + training data
- [ ] Regex extraction: mode, merchant, UPI handle, is_person
- [ ] Merchant dictionary + fuzzy normalization
- [ ] Label 500–1,000 real (anonymized) transactions → test set
- [ ] Synthetic labeled data generator (10k+ rows)

### Week 3: Categorizer
- [ ] Rules + merchant layer
- [ ] TF-IDF + Logistic Regression baseline → evaluate
- [ ] LightGBM with numeric features → evaluate
- [ ] Fine-tune DistilBERT (Colab GPU) → evaluate
- [ ] Pick the best; calibrate confidence; save the model
- [ ] Results table: macro-F1 per model, seen vs unseen merchants

### Week 4: Analytics
- [ ] Recurring detector
- [ ] Anomaly detection (robust z-score + Isolation Forest) with reasons
- [ ] Forecaster: baseline + Prophet + global LightGBM, backtest per category, choose best
- [ ] Budgets + alerts logic

### Week 5: Dashboard
- [ ] All Streamlit pages
- [ ] Editable categories → corrections → user rules
- [ ] Retrain button (feedback loop)
- [ ] Polish charts and UX

### Week 6: Finish
- [ ] Bonus: natural-language questions, PDF report export
- [ ] End-to-end test with a full synthetic year
- [ ] Deploy the demo (Streamlit Community Cloud or Hugging Face Spaces) **with synthetic data only**
- [ ] README: screenshots/GIF, architecture diagram, model results table, privacy notes

---

## 11. Testing checklist

| Test | Checks |
|---|---|
| Each bank parser on a fixture PDF → exact expected rows | Parsing correctness |
| Running balance check passes on parsed data | No missed/duplicated rows |
| Overlapping statements → no duplicates | Dedupe |
| 50+ narration examples → correct mode/merchant/handle | Regex extraction |
| `SWIGY`, `SWIGGY INSTAMART` → `SWIGGY` | Merchant normalization |
| User rule overrides the model | Layer order |
| Monthly ₹649 on the 5th → detected as monthly, next date correct | Recurring detector |
| A 10× normal transaction → flagged with a reason | Anomaly detection |
| Forecast backtest MAE ≤ moving-average baseline (or baseline used) | Forecast safety |
| No real data in `sample_data/` or git history | Privacy |

---

## 12. Metrics to report (fill in)

| Metric | Result |
|---|---|
| Parsing accuracy (rows correctly extracted) | ___ % |
| Categorizer macro-F1: TF-IDF + LR | ___ |
| Categorizer macro-F1: LightGBM | ___ |
| Categorizer macro-F1: DistilBERT | ___ |
| Macro-F1 on unseen merchants | ___ |
| Improvement after 50 user corrections | +___ F1 |
| Recurring detection precision / recall | ___ / ___ |
| Forecast MAPE (total monthly spend) vs baseline | ___ % vs ___ % |

---

## 13. Resume bullets (update with real numbers)

**Personal Finance Categorizer & Spend Predictor** | Python, pdfplumber, Hugging Face (DistilBERT), scikit-learn, LightGBM, Prophet, Streamlit | [GitHub] [Live demo]
- Built an end-to-end app that parses Indian bank and UPI statements (multi-bank PDF/CSV) and categorizes transactions into 16 categories using a layered rules + fine-tuned DistilBERT classifier, reaching __ macro-F1 on real hand-labeled data.
- Designed a feedback loop where user corrections become rules and retrain the model, prioritizing low-confidence transactions for review (active learning).
- Implemented recurring-payment detection, explainable anomaly detection (robust z-scores + Isolation Forest) and per-category spend forecasting with LightGBM/Prophet, beating a moving-average baseline by __% MAPE.
- Ensured privacy with fully local processing, data anonymization and a synthetic-data demo deployed on Streamlit Cloud.

---

## 14. Interview questions to prepare

1. How do you parse PDFs from different banks? What breaks, and how did you handle it?
2. Why character n-grams for merchant names? What would word-level TF-IDF miss?
3. No public dataset existed. How did you create training data? What are the risks of synthetic data?
4. Why evaluate on real data only? Why separate seen vs unseen merchants?
5. Why macro-F1 instead of accuracy?
6. Why the rules → dictionary → model layering? Why not just the model?
7. How does your feedback loop work? What is active learning?
8. How did you detect recurring payments? What about payments that vary slightly (electricity bills)?
9. Why robust z-score (median/MAD) instead of mean/std for anomalies?
10. Forecasting with only 12 months of data: how did you make it work? Why a global LightGBM model?
11. How do you know your forecast is better than "average of last 3 months"?
12. How did you protect users' financial data?

---

## 15. Learning resources

- **pdfplumber** and **Camelot** docs: table extraction
- **scikit-learn:** `TfidfVectorizer(analyzer="char_wb", ngram_range=(2,5))`, `LogisticRegression`, `CalibratedClassifierCV`
- **Hugging Face course** (free): chapters on fine-tuning text classification
- **rapidfuzz** docs: fuzzy string matching
- **Isolation Forest:** scikit-learn user guide (outlier detection)
- **Forecasting: Principles and Practice** (Hyndman), free online: chapters on simple methods and evaluation
- **Prophet** docs (holidays, intervals); **MLForecast** docs (global LightGBM models)
- **Streamlit** docs: `st.data_editor` (editable tables), multipage apps, caching

---

## 16. Rules for this project

1. **Never commit real financial data.** Demo with synthetic data only.
2. Always compare ML models with a **simple baseline** (rules, moving average).
3. Evaluate on **real, hand-labeled** data, not synthetic.
4. Every anomaly and alert must show a **human-readable reason**.
5. Before it goes on my resume, I must be able to answer every question in section 14.
