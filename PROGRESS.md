# Progress notes

Where the build has reached, and what to pick up next. Updated 21 December 2026.

## Repository

`https://github.com/HetanshiPoriya/Personal-Finance-Categorizer-Project`, branch `main`.

Phases 0 through 5 are committed and pushed. Phase 6 has not been started.

## Verification at the last full run

- `python -m pytest -q` - **669 passing, 0 failing**
- `python -m ruff check .` - **All checks passed**

Both were run after the Phase 5 commit, with every dashboard page included.

## What is done

### Phase 0 - scaffolding
`pyproject.toml`, `.gitignore`, `.gitattributes`, the three YAML config files
(`configs/categories.yaml` with 16 categories, `configs/merchants.yaml` with
~140 Indian merchants and keyword rules, `configs/settings.yaml` with every
threshold), `src/fincat/config.py` (cached loaders, validates that every
merchant's category exists) and `src/fincat/schema.py` (the unified transaction
contract and the deterministic `txn_id`).

### Phase 1 - parsing
CSV parsing with fuzzy header matching, PDF parsing for HDFC, SBI, ICICI, Axis
and Kotak plus a generic fallback, date/amount/direction normalization, running
balance verification, deduplication, and a synthetic statement generator that
writes both CSV and PDF with ground-truth columns. Sample data lives in
`sample_data/`.

### Phase 2 - narration parsing
Merchant normalization with fuzzy alias matching, payment mode detection, UPI
handle extraction, person-versus-business classification, and the labelled
dataset builder with merchant-disjoint splits.

### Phase 3 - the categorizer
TF-IDF (char + word) into a calibrated logistic regression, the three-layer
`Categorizer` (user rules, then the merchant dictionary, then the model),
evaluation with macro-F1, seen-versus-unseen merchant splits and calibration
error, the correction and review-queue plumbing, and `scripts/train_categorizer.py`.

Measured: unseen small businesses **0.983 macro-F1**, generalisation gap
**0.017**. The first attempt scored 0.304 on unseen merchants because the model
had memorised brand names; the fix was to generate composed, word-bearing
merchant names so the training text carries generalisable signal.

### Phase 4 - analytics and storage
- **Recurring**: grouped by resolved merchant rather than UPI handle, amount
  clustering before the schedule search, regular-subsequence detection, price
  rise reporting, upcoming and missed payments, yearly cost.
- **Anomalies**: robust median/MAD z-scores per category on log amounts,
  Isolation Forest for the multivariate view, new-merchant and monthly-total
  checks, every anomaly carrying a human-readable reason.
- **Forecast**: six methods backtested walk-forward against a moving-average
  baseline, which is only replaced on a 5% margin; per-category forecasts with
  intervals; month-to-date pacing; recurring payments added rather than
  forecast.
- **Budgets and alerts**: budget status, forecast overruns, missed and repriced
  subscriptions, anomaly alerts, ranked by severity then by rupee impact.
- **Storage**: SQLite with an upsert keyed on `txn_id` that preserves a
  category the user corrected by hand, a timestamped correction log, and user
  rules that are skipped rather than fatal when their category no longer
  exists.

### Phase 5 - the dashboard

Nine pages, all of them executed by the smoke tests in
`tests/test_app_pages.py` against both an empty database and a full synthetic
year.

| File | What it does |
| --- | --- |
| `app/state.py` | Caching, the `Analytics` bundle, sidebar, formatting, tolerant page links |
| `app/Home.py` | Alerts first, then this month's metrics, category donut, daily bar, monthly trend, forecast teaser |
| `app/pages/1_Upload.py` | Upload, password-protected PDFs, demo data, parsing summary with the balance check, start-over |
| `app/pages/2_Transactions.py` | Filters, editable category column, correction saving, optional rule creation, CSV export |
| `app/pages/3_Categories.py` | Month picker, breakdown against the previous month, per-category trend, merchant drill-down |
| `app/pages/4_Recurring.py` | Yearly commitment, due soon, missed, price changes, per-payment evidence |
| `app/pages/5_Anomalies.py` | Each flag with its reason, detector and numbers; monthly totals charted against the usual level |
| `app/pages/6_Forecast.py` | Forecast with its interval, the method chosen, and the backtest against the baseline |
| `app/pages/7_Budgets.py` | Set limits, suggested from your own median month; progress and projected overrun |
| `app/pages/8_Model.py` | How the three layers divide the work, retraining, rules, correction history |

Two real bugs were caught by running the pages rather than by inspection:
`st.page_link` resolves against the entrypoint, so every page crashed when
launched on its own, and `Home.py` linked to `pages/7_Forecast.py`, which does
not exist. Both are fixed; the link now degrades to a caption rather than
taking the page down.

## Phase 6 - not started

- PDF report export - a monthly summary a person could actually send to
  someone.
- Natural-language questions over the transactions (the bonus feature in the
  spec): "how much did I spend on food in October".
- A demo deployment.
- README screenshots and an architecture diagram.

The end-to-end test over a full synthetic year is already covered by
`tests/test_app_pages.py`, which runs the generator through normalize,
features, categorization and the analytics into every page.

## Notes for whoever picks this up

- **Commit messages must stay clean.** No mention of any AI model or tool in
  commits, pull requests, code comments or docs.
- The path contains an `&`, which breaks bash heredocs. Use the Write tool for
  file creation and PowerShell for git. Long commit messages go to a scratchpad
  file and are passed with `git commit -F`.
- `python -I` cannot import `fincat`: the editable install lives in the user
  site-packages that `-I` disables. Run `python script.py` without `-I`.
- `ruff` and `pytest` are not on PATH - use `python -m ruff` and
  `python -m pytest`.
- `needs_review` is **not** a stored column. It is derived in the UI from
  `confidence` against `categorizer.confidence_threshold`, so lowering the
  threshold shrinks the review queue immediately instead of needing every row
  re-categorized.
- `Database.in_memory()` is not usable in tests: every method opens its own
  connection, so an in-memory database is discarded between calls. The storage
  tests use a `tmp_path` file.
- Never commit real financial data. The demo data in `sample_data/` is fully
  synthetic and the generator is in `src/fincat/synthetic/`.
