# Personal Finance Categorizer & Spend Predictor

[![CI](https://github.com/HetanshiPoriya/Personal-Finance-Categorizer-Project/actions/workflows/ci.yml/badge.svg)](https://github.com/HetanshiPoriya/Personal-Finance-Categorizer-Project/actions/workflows/ci.yml)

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
   │                        (a user correction is never overwritten)
   ▼
7. Outputs                  dashboard · PDF report · questions
```

Every stage is addressable on its own: the parsers take a file and return a
frame, the categorizer takes a frame and returns a frame, and the analytics
take a frame and return plain dataclasses. The dashboard, the PDF report and
the question answering all read those same objects, so there is one definition
of "last month's spending" rather than three that drift apart.

---

## Status

Built in phases; this table tracks what actually works.

| Phase | Scope | Status |
|---|---|---|
| 0 | Project scaffolding, config system, unified schema | ✅ done |
| 1 | Parsing: CSV + 5 bank PDFs, normalization, balance check, dedupe | ✅ done |
| 2 | Narration parsing, merchant normalization, training data | ✅ done |
| 3 | Categorizer: rules + TF-IDF/LR, evaluation, feedback loop | ✅ done |
| 4 | Analytics: recurring, anomalies, forecasting, budgets | ✅ done |
| 5 | Streamlit dashboard | ✅ done |
| 6 | PDF report export, natural-language questions | ✅ done |

---

## Categorizer results

Three layers, in order: **user rules → merchant dictionary → ML model**. Each
layer exists because the one below it is the wrong tool for that case.

Measured with `python scripts/train_categorizer.py`, holding out **whole
merchants** so none of the test merchants appear in training:

| Held-out set | Macro-F1 | What it measures |
|---|---|---|
| Unseen small businesses | **0.98** | The model's actual job |
| Unseen brand names | 0.52 | Nothing the model can do — see below |
| Training merchants | 1.00 | Memorisation check |
| All held-out combined | 0.85 | The two above, mixed |

**Why the two held-out sets are reported separately.** An unseen brand name
(`ZEPTO`, `CROMA`) is arbitrary: there is no signal in the string to generalise
from, so a low score is expected and is not a model defect — that case belongs
to the merchant dictionary, which answers it exactly and instantly. An unseen
small business (`SHREE GANESH MEDICAL STORE`) *does* carry signal, in the words.
That is the case the model exists for, and the only one where its score reflects
something the rule layers cannot already do. Averaging the two produces a number
that means nothing.

This distinction was not obvious up front. The first trained model scored **0.30**
on held-out merchants, because the training set was dominated by brand names and
the model had simply memorised them — exactly what the seen/unseen split is for.
Rebuilding the training data around compositional small-business names (a
vocabulary of category head nouns: `PHARMACY`, `KIRANA`, `PETROL PUMP`,
`COACHING CLASSES`) took it to 0.98, with a generalisation gap of 0.02.

**Other measurements**

- On a full synthetic year, **>80% of transactions are settled by the rule
  layers** and never reach the model, which is the intended division of labour.
- **Review queue:** at a 0.70 confidence threshold it flags ~30% of rows and
  catches ~96% of the errors. Error rate below the threshold is ~47% versus
  ~1% above it, so the queue genuinely sorts.
- **Calibration:** expected calibration error ~0.11, which is slightly worse
  than the 0.10 target. The ranking is reliable enough for the review queue, but
  the absolute confidences are a little overconfident and are worth revisiting.

**Measuring it on your own statements.** The figures above are measured on
synthetic data, which is the project's one real gap. The tooling to close it is
in the repository:

```bash
python scripts/make_label_set.py --n 300        # build a labelling sheet
# fill in the true_category column, then:
python scripts/evaluate_real.py data/labeled/label-set-*.csv
```

The sheet is stratified rather than random - every category represented,
low-confidence rows over-sampled because that is where the errors are, confident
rows kept because a sheet of only hard cases measures the hard cases rather than
the system. The evaluator scores each layer separately (a dictionary settling
80% of rows at 99% hides the model's contribution in any combined figure),
re-weights the strata back to the real distribution, and prints the gap against
the synthetic number.

Building it immediately earned its keep: the first run surfaced two real bugs -
a narration keyword overriding the person signal, so "Rent share" sent to a
flatmate became a rent payment, and a fuzzy subset match in the wrong direction,
so a bare `SBI` matched `SBI CARD`, `SBI MUTUAL FUND` and `SBI FUNDS`
simultaneously. Both are described in
[`docs/design-decisions.md`](docs/design-decisions.md).

Why **macro-F1** and not accuracy: the class distribution is extremely skewed —
food and transport dominate, while Education may be a handful of rows. Accuracy
is maximised by ignoring the small categories, which is precisely the failure a
budgeting app must not have.

---

## Answering questions

The spec for this project called for sending the question to an LLM and having
it write a pandas query. It is built with an explicit grammar instead, and the
trade is deliberate.

Against the grammar: it understands a narrower range of questions - a category,
a merchant, a period, and one of five measures.

For it:

- **The data stays here.** Sending narrations to an API to work out that "food
  in October" means `category == 'Food & dining'` would trade the whole premise
  of the project for a convenience.
- **A wrong answer is visible.** A generated query can quietly sum credits into
  a spend total or count an SIP as consumption, and the person reading the
  number has no way to tell. Here, a question that cannot be read is refused,
  with a list of what does work.
- **It is testable.** Every question shape has a test asserting the figure it
  returns against a frame with known totals. A model's output does not support
  that.

Every answer shows the filter it ran and the rows it matched, so the figure can
be checked rather than trusted. "Spending" means consumption, matching the rest
of the dashboard, so an investment or a transfer to savings is excluded - unless
the question names that category, in which case it is what was asked for.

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

Optional extra: `ml` (LightGBM), for comparing the categorizer against a gradient-boosted model.

## Run

```bash
streamlit run app/Home.py      # dashboard
python scripts/make_report.py  # monthly PDF report
pytest                         # tests
ruff check .                   # lint
```

CI runs the lint and the full suite on Python 3.10 and 3.13, exercises the
pipeline end to end from the command line (generate, train, import, report),
and fails the build if a database, a raw statement or a PDF outside
`tests/fixtures/` and `sample_data/` is ever tracked — the one mistake in this
project that cannot be undone.

With no statements imported, start on the **Upload** page and load one of the
synthetic demo statements from `sample_data/`.

### The dashboard

| Page | What it answers |
|---|---|
| Overview | What did I spend this month, is anything wrong, what is coming |
| Upload | Read a PDF or CSV, with the balance check shown rather than hidden |
| Transactions | Browse, filter and correct; corrections feed the next training run |
| Categories | Where the money goes, against last month and against your own average |
| Recurring | Subscriptions, what they cost per year, what is due, what did not arrive |
| Anomalies | What looks unusual, each with the reason it was flagged |
| Forecast | Next month's likely spend, its range, and how the method beat the baseline |
| Budgets | Monthly limits, progress, and the projected overrun |
| Model | How the three layers divide the work; retrain; manage rules |
| Ask | Questions in plain English, each answer showing the query behind it |
| Report | Export a month as a PDF |

Every page is covered by a smoke test that runs it against both an empty
database and a full synthetic year (`tests/test_app_pages.py`). Dashboard code
fails in ways unit tests never reach - a column computed in the pipeline but
never stored, a renamed dataclass field - and those only surface when the page
is actually executed.

---

## Deploying

[`docs/deployment.md`](docs/deployment.md) covers Streamlit Community Cloud,
Docker and the local route, and the one decision that shapes all of them: **a
public instance must never be able to see a real statement.** Set
`FINCAT_PUBLIC_INSTANCE=true` on a hosted deployment and the Upload page says
so before it accepts anything.

The trained model is 22 MB and is not in git - a binary rewritten on every
retrain does not belong in version history - so a fresh deployment trains one on
first load, which takes about 15 seconds and is cached for the life of the
process.

---

## Design decisions

[`docs/design-decisions.md`](docs/design-decisions.md) works through the
reasoning behind each choice: what broke in PDF parsing and how, why the
training data had to be rebuilt after the first model scored 0.30 on unseen
merchants, why the forecast baseline is kept for most categories, and where the
project's own stated rules are not yet met. The open gap is stated there
plainly: every number measured so far comes from synthetic data, and a
hand-labelled set of real transactions is still needed before any accuracy claim
about real statements.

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

**All rights reserved.** This repository is public so the work can be read and
reviewed, but no licence to use, copy, modify or redistribute it is granted.

If you want to use any of it, ask. A permissive licence may be added later;
the reverse is not possible once one is published, which is why none is
granted by default.

## No warranty

This software is provided as is, without warranty of any kind, express or
implied. It parses and summarises financial statements for your own review; it
is not financial advice, and its categorizations, anomaly flags and forecasts
are estimates that can be wrong. Check anything that matters against your
actual statement.
