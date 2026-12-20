# Personal Finance Categorizer & Spend Predictor

Upload a bank or UPI statement (PDF/CSV). The app extracts every transaction,
**categorizes** it with an ML model, **flags unusual spending**, **detects
subscriptions and recurring payments**, and **forecasts next month's spending**
by category — all on an interactive dashboard.

Everything runs locally. No statement data leaves the machine.

---

## The problem

Indian bank statements are unreadable. A single UPI payment looks like this:

```
UPI/DR/412345678901/SWIGGY/YESB/swiggy.food@ybl/Payment from Phone
```

Nobody understands their spending from hundreds of lines like that. This app
turns a raw statement into answers:

- You spent **₹8,450 on food delivery** this month, 32% more than usual.
- **3 subscriptions** renew every month: Netflix ₹649, Spotify ₹119, Hotstar ₹299.
- **Unusual:** ₹12,000 at an electronics store on 14 Dec.
- Next month you'll likely spend **₹24,000 ± 3,000**. Food and travel are trending up.

---

## Pipeline

```
PDF / CSV
   │
   ▼
1. Ingestion & parsing      bank detection → table extraction → per-bank parser
   │
   ▼
2. Normalization            dates, amounts, direction, dedupe, balance check
   │
   ▼
3. Narration parsing        payment mode, merchant, UPI handle, is_person
   │
   ▼
4. Categorizer              user rules → merchant dictionary → ML model
   │                        (corrections feed back into both)
   ▼
5. Analytics                recurring · anomalies · forecast · budgets
   │
   ▼
6. Storage (SQLite)         transactions, corrections, rules, budgets
   │
   ▼
   Streamlit dashboard
```

---

## Status

Built in phases; this table tracks what actually works.

| Phase | Scope | Status |
|---|---|---|
| 0 | Project scaffolding, config system, unified schema | ✅ done |
| 1 | Parsing: CSV + bank PDFs, normalization, balance check, dedupe | 🔜 |
| 2 | Narration parsing, merchant normalization, training data | 🔜 |
| 3 | Categorizer: rules + TF-IDF/LR + LightGBM, evaluation | 🔜 |
| 4 | Analytics: recurring, anomalies, forecasting, budgets | 🔜 |
| 5 | Streamlit dashboard | 🔜 |
| 6 | Report export, end-to-end tests, demo deployment | 🔜 |

---

## Categories

16 categories, defined in [`configs/categories.yaml`](configs/categories.yaml):
Food & dining · Groceries · Transport · Travel · Shopping · Bills & utilities ·
Rent & housing · Subscriptions & entertainment · Health · Education ·
EMI & loans · Investments · Transfers (people) · Cash · Income · Other

Each category is tagged `EXPENSE`, `INCOME` or `TRANSFER` so that money moved to
an investment account or sent to a friend is not counted as consumption.

---

## Configuration

Behaviour is driven by YAML, not code:

| File | Contents |
|---|---|
| `configs/categories.yaml` | Category taxonomy and kinds |
| `configs/merchants.yaml` | Merchant → aliases → default category, plus narration keyword rules |
| `configs/settings.yaml` | Thresholds for parsing, matching, anomalies, forecasting, budgets |

---

## Install

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[app,dev]"
```

Optional extras: `ml` (LightGBM), `forecast` (Prophet).

## Run

```bash
streamlit run app/Home.py      # dashboard
pytest                         # tests
ruff check .                   # lint
```

---

## Privacy

This is financial data, so the rules are strict:

- **Local only.** No statement data is sent to any server.
- **Real statements are never committed.** `.gitignore` blocks `data/raw/` and
  all `*.pdf` outside the test fixtures and sample data.
- **Sample data is synthetic.** The public demo contains zero real transactions.
- **PDF passwords are never stored** — they are used to open the file and dropped.
- **Account numbers are masked** in the UI (`XXXX1234`).

---

## License

MIT
