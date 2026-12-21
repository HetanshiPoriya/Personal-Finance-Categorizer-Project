# Progress notes

Where the build has reached, and what to pick up next. Updated 21 December 2026.

## Repository

`https://github.com/HetanshiPoriya/Personal-Finance-Categorizer-Project`, branch `main`.

Phases 0 through 6 are committed and pushed.

## Verification at the last full run

- `python -m pytest -q` - **773 passing, 0 failing**
- CI green on Python 3.10 and 3.13, all four jobs
- `python -m ruff check .` - **All checks passed**

Both were run after the Phase 6 commit, with every dashboard page included.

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

### Phase 6 - report export and questions

- **PDF report** (`src/fincat/report/monthly.py`): a month on one or two pages -
  summary against the previous month, category breakdown, top merchants,
  flagged activity with reasons, recurring commitments with their yearly cost,
  and the forecast with its range. Built from the same analytics objects the
  dashboard uses, so the figures agree; the tests assert that the report's
  spend total matches consumption rather than all debits. Also available as
  `python scripts/make_report.py`.
- **Questions** (`src/fincat/ask/query.py`): plain-English questions over the
  transactions, answered by an explicit grammar rather than an LLM. Handles a
  category, a merchant, a period and five measures; refuses anything outside
  that rather than answering a misreading. Every answer carries the filter and
  the matching rows.
- Two new pages: `app/pages/9_Ask.py` and `app/pages/10_Report.py`, both
  covered by the page smoke tests.

Two analytics bugs were found by reading the generated report rather than by
testing:

- The recurring detector ranked candidate runs by length first, so a run that
  was one payment longer because it had swallowed an unrelated Rs 330 charge
  beat the clean run of monthly Rs 1,400 electricity bills - and then reported
  the bill as having dropped 80 percent. Runs are now scored by length divided
  by variation.
- `amount_changed` fired on any move over 5 percent, which made it a false
  positive on every variable utility bill. It now also has to exceed twice the
  payment's own normal variation, so Netflix's 649 to 699 rise is reported and
  an electricity bill coming in 20 percent low is not.

### Section 14 - design decisions

`docs/design-decisions.md` answers all twelve questions from the spec against
what was actually built, with the measured numbers re-verified rather than
quoted from memory, and says where the build departs from the spec: no global
LightGBM forecaster (12 months is 12 points per category, so it would fit
noise), and no real hand-labelled evaluation set yet.

### Real-data evaluation tooling

The project's open gap was that every figure came from synthetic data.
`scripts/make_label_set.py` builds a stratified labelling sheet from your own
statements and `scripts/evaluate_real.py` scores a filled-in one, reporting each
layer separately, re-weighting the strata back to the real distribution, and
comparing against the synthetic figure.

**Running it against the demo ground truth immediately found two real
categorizer bugs**, which is the argument for having built it:

- A narration keyword was overriding the person signal, so "Rent share" sent to
  a flatmate became Rent & housing rather than a transfer. Nine of ten mistakes
  on the first run were this pattern; Rent & housing precision was 0.47.
- `token_set_ratio` scores a perfect 100 on a subset match in *either*
  direction, so a bare `SBI` matched `SBI CARD`, `SBI MUTUAL FUND` and
  `SBI FUNDS` at once and the winner was list order. Fuzzy matches now require
  the alias's tokens to be covered by the probe.

All three have regression tests. The third - a bare bank token matching a
one-character-different alias (`HDFC` against `HDFCL`) - was fixed where it
belonged, in the vocabulary rather than the matcher: a bank name on its own is
the payment rail, not the payee, and `UPI-VIKRAM SINGH-...-SBIN0000001-...-Paytm`
names three banks and no merchant. `BANK_WORDS` is checked only after the exact
lookups and only when the bank name is the *whole* candidate, so `HDFC ERGO`,
`SBI CARD` and the listed `HDFCL` abbreviation all still resolve.

### Continuous integration

`.github/workflows/ci.yml`. Tests that only run when someone remembers to run
them stop being run.

- **test**: lint and the full suite on Python 3.10 and 3.13. The floor is tested
  because pyproject claims it, and an untested claim is a guess - no 3.11-only
  feature is used anywhere, but a dependency can drop a version without the
  code changing.
- **pipeline**: generate sample data, train, import a statement, build a report,
  all from the command line. The unit tests exercise these in pieces but never
  as a whole.
- **no-financial-data**: fails if a database, a raw statement, a labelling sheet
  or a PDF outside `tests/fixtures/` and `sample_data/` is tracked. Cheap to
  run, and the cost of being wrong is permanent.

Every step was run locally before committing, except the 3.10 leg, which cannot
be checked without that interpreter.

**CI failed on its first run, which is the whole point.** Three jobs went red
from one cause and a fourth from another, and neither was findable locally:

- **`LogisticRegression` no longer accepts `n_jobs`.** It was being passed as
  `None`, which is the default, so it did nothing except create a
  compatibility surface - and a newer scikit-learn than the local install has
  removed it. That broke the training script, the pipeline job that runs it,
  and every page test at once, because a fresh checkout has no model file and
  the first-run bootstrap trains one. The local install was simply older.
- **Password detection was matching the exception message.** pdfplumber wraps
  what pdfminer raised, and what survives differs by version: `str(exc)` is
  `"PDFPasswordIncorrect"` on the newer one and empty on the older one that
  3.10 resolves to. A protected statement was being reported as a corrupt file,
  which is worse than a vague error because it sends the user to re-download
  something that was never broken. The exception type names carry the signal on
  every version, so the whole cause chain is inspected now.

Both have regression tests. Because job logs need repository admin rights, the
test and training steps emit failures as annotations, which anyone who can see
the repository can read - that is how the above was diagnosed at all.

### Deployment

`docs/deployment.md`, `.streamlit/config.toml` and `requirements.txt` are in
place, along with two things that came out of writing the guide:

- **A public-instance notice.** `FINCAT_PUBLIC_INSTANCE=true`, or
  `privacy.public_instance` in settings, makes the Upload page say plainly that
  a real statement should not be uploaded to a shared server. Arguing for it in
  a document and not implementing it would have been the wrong way round.
- **Model bootstrap.** The trained model is 22 MB and stays out of git, so a
  fresh deployment has none. `get_model()` trains one on first load (about 15
  seconds, cached per process) rather than leaving every unlisted merchant
  falling to the fallback category. Saving is best effort, since a hosted
  filesystem is often read only.

Verified by running the app for real, not only through AppTest: all eleven
routes return 200 over HTTP with nothing in the server log.

### Spreadsheet uploads

Running coverage for the first time put `csv_parser.py` at the bottom of the
list, and the uncovered lines turned out to be the whole Excel branch. Pulling
on that found two real faults behind an advertised feature.

The Upload page offered `.xls` and `.xlsx` in its file picker, but `openpyxl`
was never a declared dependency and was not installed, so `pd.read_excel` would
have raised `ImportError` on the first spreadsheet anyone uploaded. Worse, the
branch was selected by `Path(source).suffix`, and an upload arrives as a
file-like object with no path at all - so a spreadsheet fell through to the CSV
branch, where its zip bytes were decoded as UTF-8 text. The feature could not
have worked from the app under any circumstances; only a direct call with a
path would have reached the Excel code, and that would then have failed on the
missing dependency.

Both are fixed:

- `openpyxl>=3.1` is declared in `pyproject.toml` and `requirements.txt`.
- The format is detected from the **leading bytes**, not the extension, so
  paths, raw bytes and streams all take the same route. A CSV misnamed
  `.xlsx` is still read as a CSV, because content wins over the extension.
- `.xls` is no longer offered anywhere. Reading the obsolete OLE2 format needs
  `xlrd`, and the ".xls" files Indian banks actually export are usually HTML in
  disguise that `xlrd` cannot read either. A file whose bytes match the OLE2
  signature now gets an error telling the reader to re-save it as `.xlsx` or
  CSV, rather than a confusing parse failure.
- A missing `openpyxl` is caught and reported as a sentence about installing
  it, rather than a raw `ImportError` reaching the page.

Seven tests cover it: a path, a stream, raw bytes, a preamble above the header,
the misnamed-CSV case, the `.xls` message, and the fact that `.xls` is gone
from the accepted suffixes. The lesson worth keeping is that the test suite
only ever exercised the file types it was written for - the file picker had
quietly promised a third one for weeks, and nothing failed, because nothing
asked.

### Auditing for promises the code does not keep

The spreadsheet bug suggested a class worth hunting deliberately: a promise made
in configuration, packaging or the UI that no code honours. Each half works on
its own, so no unit test fails. Six more turned up.

**1. `pip install` created a command that crashed.** `pyproject.toml` declared
`[project.scripts] fincat = "fincat.cli:main"`, and `src/fincat/cli.py` has
never existed. Anyone installing the package got a `fincat` executable that
died with `ModuleNotFoundError`; it was verified by running the installed
`fincat.exe`. The spec asks for no CLI and the `scripts/` directory already
covers every workflow, so the stanza was removed rather than a CLI invented to
justify it.

**2. An extra that installed a heavy dependency and changed nothing.** The
`forecast` extra pulled in Prophet, which nothing imports - the forecaster
deliberately uses six simple methods instead, for reasons set out at length in
`docs/design-decisions.md`. The README advertised it too. Both removed.

**3. A privacy setting that did nothing.** `privacy.anonymize_on_export: true`
had sat unread since the scaffolding while all three exports - the transactions
CSV, the anomalies CSV and the PDF - carried the raw bank narration, which is
the most identifying field in the table. A setting that claims to anonymize and
does not is worse than no setting, because it invites someone to share a file
believing it was scrubbed. Now implemented in `src/fincat/privacy.py` and wired
to a "Remove identifying details" checkbox on both CSV exports, defaulting from
the setting. Measured against the generator's ground truth: no genuine
person-to-person row survived the scrub across 3,393 transactions, with 64
businesses over-flagged, which errs the safe way.

**4. Two more privacy settings nothing read.** `mask_account_numbers` and
`store_pdf_passwords` described behaviour that is in fact unconditional -
account numbers are always cut to four digits at parse time, passwords are
never written anywhere. Replaced by a comment stating the invariant, because a
toggle that cannot be toggled is a lie about what is configurable.

**5. `categorizer.model` was never read, and advertised something unbuilt.**
Its comment offered `tfidf_lr | lightgbm | distilbert`; there is no DistilBERT
anywhere in the project. The key is now the default for
`scripts/train_categorizer.py --model`, and the comment names only what exists.

**6. The forecaster was quietly running at half strength.** This is the one with
a measurable cost. `forecast.models` listed three of the six implemented
methods plus a `lightgbm` entry that is not a forecast method here and was
filtered out in silence, so three competed where the docs claimed six. On 96
category series from eight synthetic profiles, the three disabled methods win
outright on 33 of them - median 17, last value 11, damped trend 5 - and turning
them back on cut mean backtest MAE 3.1% below the shipped configuration. All
six now compete.

Also: `forecast.horizon_months` and `forecast.interval_quantiles` were dead
(the horizon is always one month, and intervals come from backtest MAE rather
than quantiles), and `min_months_for_seasonal_naive: 13` disagreed with the
hardcoded 12 in the code, which is the correct figure - predicting month 13
needs 12 months of history, not 13.

**The guard matters more than the fixes.** `tests/test_project_claims.py`
compares what the project advertises against what it implements: every
configured forecast method exists and every implemented one is configured,
every console script resolves to a real module, every optional extra is
imported by something, every declared dependency covers what is imported,
`requirements.txt` covers the runtime dependencies, every file type the Upload
page offers can actually be parsed, and no setting in `settings.yaml` goes
unread. Each of the six gaps was re-injected one at a time to confirm the
matching test fails with a message that names the problem; a guard that passes
vacuously is worth nothing. One honest note recorded in that file: the
dependency test would *not* have caught the openpyxl gap, because pandas loads
it as a backend and it appears in no import statement. Only round-tripping a
real spreadsheet catches that, which is why `tests/test_csv_parser.py` does.

### A seventh gap: the licence

Asked why the README said MIT, the honest answer was that nobody chose it. It
went into `pyproject.toml` and `README.md` in the very first commit, `e088266`,
as scaffolding convention - `license` is a standard slot in a `pyproject.toml`
and it was filled with the most common value. The spec says nothing about
licensing and it was never requested.

It was also never made true: no LICENSE file was ever added. MIT requires its
text to travel with the code, so for sixteen commits the repository named a
licence it did not grant, while unlicensed work defaults to all rights
reserved. The audit that found the other six missed this one, because it
checked configuration, packaging and the UI but never the repository's legal
metadata.

Resolved in the direction that keeps the most options open: the MIT claim is
gone from both files, the README states all rights reserved plainly, and a
separate no-warranty section carries the disclaimer that was the one genuinely
useful part of MIT here. Licensing is a one-way door - adding a permissive
licence later is one commit, whereas a published grant cannot be withdrawn from
copies already distributed under it. The README's License section now states
only the current grant; the earlier draft explained the history there too,
which tripped the new guard, correctly, by making the section ambiguous about
what is actually granted.

`TestLicenseClaims` in `tests/test_project_claims.py` now fails if the README
names a licence whose text the repository does not ship, if `pyproject.toml`
and the README disagree, or if an unlicensed repository stays silent about it
rather than saying so. Re-injecting the original state - MIT in both files, no
LICENSE - makes two of the three fail with messages naming the problem.

## Still open

- **Pressing the button on a deployment.** Everything needed is committed, but
  creating the app on Streamlit Community Cloud needs the repository owner's
  account.
- **README screenshots.** The pages render and serve correctly, but capturing
  images needs a browser, which the session that built this did not have. They
  have to be taken by hand.
- **Labelling your own transactions.** The tooling is built and tested
  (`scripts/make_label_set.py` and `scripts/evaluate_real.py`); what remains is
  sitting down with a sheet of 300 rows and filling in the `true_category`
  column. That is the last thing standing between the current synthetic figures
  and a real accuracy claim, and it cannot be automated - it is the labelling.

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
- Spreadsheets are detected by their **leading bytes**, not their extension,
  because an upload is a stream with no path. If you add a format, add it to
  `CsvStatementParser.SUFFIXES`, to the `st.file_uploader` list on the Upload
  page, and to a test - all three, or the picker will promise something the
  parser cannot deliver.
- Never commit real financial data. The demo data in `sample_data/` is fully
  synthetic and the generator is in `src/fincat/synthetic/`.
