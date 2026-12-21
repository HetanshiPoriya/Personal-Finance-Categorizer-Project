# Design decisions

The twelve questions from section 14 of the project spec, answered against what
was actually built. Where the build differs from the spec, or where something is
not done, that is said plainly rather than worked around - a gap you can name is
worth more in a conversation than one that gets found for you.

---

## 1. How do you parse PDFs from different banks? What breaks, and how did you handle it?

Bank detection first, then a per-bank column map, then a generic fallback.
`detect_parser()` reads the masthead and matches it against each parser's
identifying strings; HDFC, SBI, ICICI, Axis and Kotak have their own column
maps, and anything else falls through to `GenericPdfParser`, which infers the
layout from the shape of the rows.

Table extraction uses pdfplumber with three strategies tried in order (lines,
then text alignment, then a loosened text mode), because no single strategy
handles both ruled and unruled statements.

**What actually broke, in the order it was found:**

- **Bank detection read the whole first page.** An Axis statement whose UPI
  handles happened to mention `hdfcbank` and an `SBIN0001234` IFSC was parsed
  with the HDFC column map - the amount column was wrong and the total came out
  at 16.5 million instead of 549 thousand. Fixed with `header_text()`, which
  cuts the masthead at the first line that looks like a transaction, so handles
  inside the body cannot vote on which bank it is.
- **ICICI puts its narration in column 4, not column 1.** Wrapped narration
  lines merged into the wrong field. Fixed per-parser rather than by guessing.
- **Repeated page headers became transactions.** Anchored noise regexes missed
  them because the header text shifted between pages. Replaced with a
  vocabulary-based `is_header_row()`: a row is a header if enough of its cells
  are header words, wherever they sit.
- **Dates parsed as amounts.** `01/12/2026` becomes `1122026` once separators
  are stripped, which corrupted column inference. Fixed by rejecting any
  candidate containing `/` before it reaches the amount parser.
- **Negative balances lost their sign**, so an overdrawn account appeared to be
  climbing while it fell - 44 of 164 rows failed the balance check on one seed.
  Amounts are now unsigned with a separate direction, and the balance column
  goes through its own `parse_balance()` that keeps the sign.

**The check that catches the rest.** Table extraction fails *silently*: a
dropped row looks exactly like a row that was never there. Every parse verifies
the running balance - each row's balance should equal the previous one plus or
minus the amount - and any mismatch is reported to the upload page rather than
logged. That is the only signal a user has that an import was complete, so it is
shown prominently instead of being buried.

---

## 2. Why character n-grams for merchant names? What would word-level TF-IDF miss?

Both are used: a `FeatureUnion` of `char_wb` 2-5 grams and word 1-2 grams.

Character n-grams handle what word-level tokenisation cannot:

- **Run-together and truncated strings.** Bank narrations are
  `UPI-SWIGGYLTD-swiggy@hdfcbank` or `SWIGGY*ORDER`, not clean words. A word
  tokeniser sees one unknown token; character n-grams still see `swig`, `wigg`,
  `iggy`.
- **Misspellings and variants.** `SWIGY`, `SWIGGYY`, `SWIGGY INDIA PVT LTD`
  share most of their character n-grams and almost none of their word tokens.
- **Morphology in Indian merchant names.** `MEDICALS`, `MEDICAL`, `MEDICOS`,
  `MEDIPLUS` all point at Health, and character n-grams pick up `medic`
  regardless of the suffix.

Word n-grams contribute the thing characters miss: **multi-word category
signal.** `PETROL PUMP`, `COACHING CLASSES`, `KIRANA STORE`, `MEDICAL STORE`
are phrases whose meaning is in the pair, and the bigram carries it. Dropping
word features costs most on exactly the compositional small-business names the
model exists to classify.

The character range is `char_wb` rather than `char`, so n-grams do not span word
boundaries - that keeps the features interpretable as "parts of words" rather
than accidental cross-word fragments.

---

## 3. No public dataset existed. How did you create training data? What are the risks of synthetic data?

A generator in `src/fincat/synthetic/` builds statements from a profile: a
salary, a set of category spending specs with realistic amount distributions, a
list of recurring payments with their days of the month, a festival-season
boost, a yearly spending trend and a handful of injected anomalies. Narrations
are rendered through per-bank templates (5 banks x 8 payment modes), with
randomly generated UPI handles. Every row carries ground-truth columns -
`true_category`, `true_merchant`, `true_mode`, `true_recurring`,
`true_anomaly`, `true_is_person` - which is what lets the tests measure quality
rather than just assert that the code runs.

**The risks, and which ones bit:**

- **The model learns the generator, not the problem.** This one happened, and
  badly. The first training run scored 0.999 macro-F1 on seen merchants and
  **0.304 on unseen** ones. The training set was ~140 brand names rendered 14
  ways each, so the cheapest way to fit it was to memorise brand strings.
  Nothing about the pipeline was wrong; the data taught the wrong thing. The fix
  was to generate compositional names from a vocabulary of category head nouns
  (`PHARMACY`, `KIRANA`, `PETROL PUMP`) with prefixes and suffixes, and to make
  those outnumber the brands 5000 to ~2000. Unseen small businesses went to
  **0.983**, with a generalisation gap of 0.017.
- **Narration templates are cleaner than reality.** Real statements have
  truncation, inconsistent spacing and encoding noise that templates do not
  reproduce. The character n-grams help, but this is an untested assumption.
- **The amount distributions are my guesses.** If real Food spending is
  bimodal where the generator makes it lognormal, the per-category anomaly
  thresholds are tuned to the wrong shape.
- **Ground truth is circular.** The generator assigns the category *and* the
  narration, so it can never disagree with itself the way a real merchant does
  when it sells both groceries and electronics.

**What this means for the measured numbers.** They demonstrate that the
pipeline works and that the generalisation gap is closed. They are not evidence
of real-world accuracy, and the next paragraph is about why.

**The labelling tooling now exists**, which is the part that was blocking the
real measurement. `scripts/make_label_set.py` builds a stratified sheet from
your own statements - every category represented, low-confidence rows
over-sampled because that is where the errors are, but confident rows included
too, since a sheet of only hard cases measures the hard cases rather than the
system. `scripts/evaluate_real.py` scores a filled-in sheet, reports each layer
separately, re-weights the strata back to the real distribution, and prints the
gap against the synthetic figure. What is still missing is the labelling
itself.

---

## 4. Why evaluate on real data only? Why separate seen vs unseen merchants?

**On real data: this is the project's open gap, and it should be stated first.**
Rule 3 of the spec says to evaluate on real, hand-labelled data. That has not
been done - every number reported here is measured on synthetic data. The
reason is that the only real statements available are my own, and the privacy
rule forbids committing them, so a hand-labelled set cannot live in the
repository. The honest position is that the current numbers prove the pipeline
and the generalisation behaviour, and a few hundred hand-labelled real
transactions are still needed before any accuracy claim is made about real
statements. The infrastructure for it exists: `dataset_from_transactions()`
takes labelled real rows, and the correction log is already the collection
mechanism.

**On seen versus unseen merchants: because a random row split flatters the
model badly.** With every merchant appearing in both halves, the model scores
brilliantly by memorising brand names and then collapses on the first shop it
has not seen - which is the only case that needs a model at all, because a known
brand is already answered exactly by the dictionary.
`split_by_merchant()` holds out whole merchants, so the test set asks the
question that matters: given a narration from a shop in no dictionary, can the
category be inferred from the words?

The two held-out sets are reported **separately**, and averaging them is
meaningless:

| Held-out set | Macro-F1 | What it measures |
|---|---|---|
| Unseen small businesses | 0.98 | The model's actual job |
| Unseen brand names | 0.52 | Nothing the model can do |
| Training merchants | 1.00 | Memorisation check |

An unseen brand name like `ZEPTO` is arbitrary - there is no signal in the
string to generalise from, so a low score is correct behaviour, not a defect,
and that case belongs to the dictionary. An unseen small business like
`SHREE GANESH MEDICAL STORE` does carry signal, in the words. Mixing the two
gives 0.85, a number that describes neither.

---

## 5. Why macro-F1 instead of accuracy?

The class distribution is extremely skewed. Food and Transport are hundreds of
transactions a year; Education might be three.

Accuracy is maximised by ignoring the small categories. A model that never
predicts Education loses almost nothing on accuracy and is useless for the
thing a budgeting app is for - telling you about the spending you have not
noticed. Macro-F1 averages per-category F1 with equal weight, so getting
Education wrong costs exactly as much as getting Food wrong.

F1 rather than per-category accuracy because both error directions matter and
differently: a missed Health transaction understates a category the user cares
about, while a false Health prediction puts someone else's spending in it.
Precision and recall are both relevant, so their harmonic mean is the right
summary.

Macro-F1 is also reported alongside **weighted F1 and plain accuracy** in
`EvaluationResult`, so the gap between them is visible - a large gap is itself
the diagnosis that the small categories are being neglected.

---

## 6. Why the rules → dictionary → model layering? Why not just the model?

Because for most transactions the model is the wrong tool, and using it anyway
is worse on every axis at once.

- **Layer 1, user rules.** The user's own decision. If someone says their gym
  membership is Health and not Subscriptions, no model should be allowed to
  overrule that. It is checked first and it always wins.
- **Layer 2, the merchant dictionary.** For a known brand, the answer is a
  lookup: exact, instant, and never wrong in a way that needs explaining. A
  model asked the same question gives a probabilistic answer to a question that
  has a certain one. Fuzzy alias matching (rapidfuzz `token_set_ratio`) extends
  this to variants without extending it to guesses.
- **Layer 3, the model.** Only reaches the cases the first two cannot answer:
  an unlisted shop whose category has to be inferred from its name.

On a full synthetic year, **over 80% of transactions are settled before the
model is consulted**. That is the intended division of labour, and it produces
three things a model-only design does not: an explanation the user can read for
most rows, exact answers where exactness is available, and a correction
mechanism that takes effect immediately - a new rule changes the next
transaction, where a retrain changes nothing until it runs.

The model-only alternative also fails the thing users actually complain about:
one wrong category on a merchant they use weekly, appearing again every week
until the next training run.

**Two bugs in this layering were found by running the evaluation harness, not by
reading the code**, which is the argument for building it:

- **A keyword was overriding the person signal.** "Rent share" sent to
  `meera977@oksbi` was categorized as Rent & housing. A keyword says what the
  money was *for*; it does not say who it went to. Splitting rent with a
  flatmate is a transfer between individuals, and the distinction matters
  because transfers are deliberately excluded from consumption - so the bug
  both inflated rent and hid the transfers. Nine of ten mistakes on the first
  run were this one pattern, and Rent & housing precision was 0.47. The guard
  is narrowed to expense keywords, because the person signal is only "consumer
  PSP handle and nothing says business" - too weak to route every payment on,
  strong enough to stop a keyword overriding it. Someone whose landlord is an
  individual wants the other answer, and the user-rule layer already provides
  it.
- **A subset match in the wrong direction.** `token_set_ratio` returns a perfect
  100 whenever one string's tokens are a subset of the other's, *in either
  direction*, and only one direction means anything. Extra words in the probe
  are fine - `SWIGGY INSTAMART` is Swiggy. Extra words in the alias are not:
  `PAYTM` is not `PAYTM FASTAG`. Unchecked, a bare `SBI` scored 100 against
  `SBI CARD`, `SBI MUTUAL FUND` and `SBI FUNDS` at once - three different
  categories - and the winner was whichever the library returned first. A
  person's UPI narration ending in `Paytm` was being categorized as Transport.
  Fuzzy matches now require the alias's tokens to be covered by the probe, with
  the alias cleaned the same way the probe was so that generic store words
  (`MORE RETAIL` to `MORE`) are not held against it.

A **known gap** is recorded as a strict `xfail` rather than left to be
rediscovered: a bare bank token still matches a one-character-different alias
(`HDFC` against `HDFCL`) through single-token character similarity, which the
coverage guard cannot see. The fix belongs in the merchant dictionary rather
than in the matcher.

---

## 7. How does your feedback loop work? What is active learning?

**The loop.** A correction in the Transactions page does three things: it writes
the new category with `category_source = USER`, it appends to a timestamped
correction log, and it optionally creates a merchant rule so the whole series is
fixed rather than one row. The upsert in `save_transactions()` is built around
this - re-importing an overlapping statement refreshes every field *except* a
category whose source is USER. Losing a correction silently is worse than losing
the import, because the user cannot tell it happened.

`corrections_since_training()` compares the log against the model's
`trained_at`, which drives the "retrain now" prompt: the model is stale in
proportion to the corrections it has not seen. Retraining folds the corrected
rows in as real-labelled examples alongside the synthetic set.

**Active learning** is choosing *which* examples to get labelled, instead of
labelling at random. Labelling is the expensive resource here - it is the user's
attention - so the queue should spend it where it buys the most.

`review_queue()` orders by model confidence, lowest first. The rows the model is
least sure about are the ones where a label carries the most information: a row
predicted at 0.99 teaches almost nothing, while one at 0.35 sits near a decision
boundary and moves it.

Measured on a synthetic year, at a 0.70 confidence threshold the queue flags
about 30% of rows and catches about **96% of the errors**. The error rate below
the threshold is ~47% against ~1% above it, so the ordering genuinely sorts
rather than just shuffling. Correcting 30% of rows fixes nearly everything
wrong, which is the whole point.

---

## 8. How did you detect recurring payments? What about payments that vary slightly?

Group by resolved merchant, then look for a regular run inside each group.

**Grouping by merchant, not by UPI handle.** This was the first real bug. Several
providers generate a fresh handle for every payment, so grouping on the handle
split one subscription into a dozen unrelated charges and most real
subscriptions were missed entirely. A resolved canonical merchant is the
grouping key, falling back to the handle only when the merchant is unknown.

**Finding the run, not testing the group.** A merchant can be both a
subscription and an occasional purchase - a Jio recharge and a Jio handset are
the same payee. Requiring the whole group to be regular finds nothing, so
`_monthly_subsequences()` looks for the longest *subsequence* of payments
landing on roughly the same day of consecutive months (±3 days, with 28-31
treated as month-end), or at a steady 7, 14, 30, 90 or 365 day gap.

**Clustering by amount first.** A Rs 828 purchase on the same day as a Rs 130
subscription would be picked as that month's payment by any date-based
tie-break, and one contaminated point pushes the run's variation past the limit
and rejects everything. `_amount_clusters()` splits the amounts where
consecutive values differ by more than 1.4x - loose enough to keep a 649-to-699
price rise together, tight enough to separate a subscription from a larger
purchase. Runs are searched inside each cluster, with the ungrouped series also
tried so a genuinely variable bill is not lost to clustering.

**Payments that vary - the electricity bill case.** This is the hard part, and
two separate fixes came out of it:

- Acceptance is on the **coefficient of variation**, not on exact amounts, with
  a looser limit for categories that are expected to vary (utilities) than for
  categories that should not (subscriptions). The minimum of the whole-series CV
  and the recent-window CV is used, so a subscription whose price went up is
  still recognised as recurring.
- Candidate runs were originally ranked by **length first**, which turned out to
  be wrong in a way that only showed up when reading a generated report. A run
  that was one payment longer because it had swallowed an unrelated Rs 330
  charge beat the clean run of monthly Rs 1,400 electricity bills - and then
  reported the bill as having *dropped 80 percent*. Runs are now scored by
  length divided by variation, so a payment gained at the cost of regularity is
  not a gain.
- **Reporting a price change** cannot be done from the series spread: a rise
  from 649 to 699 barely moves it. It compares the latest amount against the
  median of the earlier ones, and requires the move to exceed both 5% *and*
  twice the payment's own normal variation. Without that second condition the
  flag fired on every variable utility bill - an electricity bill coming in 20%
  low on a series that naturally swings 17% is not a reprice, and saying so
  would make the alert worthless on exactly the payments people watch.

---

## 9. Why robust z-score (median/MAD) instead of mean/std for anomalies?

Because the standard deviation is inflated by the very outlier being looked for.

One Rs 74,000 transaction in a category that normally sees Rs 2,000 pulls the
mean up and inflates the standard deviation enough that the *next* large
transaction falls inside two sigma and is not flagged. The outlier raises the
bar that is supposed to catch it - the masking problem. With a handful of
transactions per category per month, one contaminated point is a large share of
the sample.

The median and the median absolute deviation have a breakdown point of 50%:
nearly half the data has to be contaminated before they move materially. The
score is `0.6745 x (x - median) / MAD`, where the constant makes it comparable
to a normal z-score so a familiar threshold still means what it usually means.

Two further choices around it:

- **Log amounts.** Spending is multiplicative, not additive. A Rs 2,000
  restaurant bill is unusual in a way a Rs 2,000 rent payment is not, and
  comparing on a log scale makes "three times the usual" mean the same thing in
  every category.
- **Per category, and expense categories only.** A rent payment is not an
  anomaly for being larger than a coffee.

An **Isolation Forest** runs alongside it over amount, category, hour, day of
week and payment mode, catching transactions that are unremarkable on every
single axis but odd taken together. It needs at least 50 rows and is skipped
below that rather than run on too little data.

Every anomaly carries a human-readable reason, and where several detectors flag
the same transaction the reasons are merged. That is rule 4 of the spec, and it
is not decoration: an alert the user cannot check is one they learn to ignore.

---

## 10. Forecasting with only 12 months of data: how did you make it work? Why a global LightGBM model?

**The spec's answer and this build's answer differ, and the spec's framing is
the part worth pushing back on.** Twelve months is twelve data points per
category. A global LightGBM model across categories is a reasonable idea when
there are many series and enough history for lag features to mean something,
but with 12 points and 13 categories it would be fitting noise, and the
honest-looking improvement would come from the model memorising which
categories are large.

So the build uses **six simple methods, backtested, with a baseline that has to
be beaten**: moving average (the baseline), last value, median, damped trend,
linear trend, and seasonal naive.

That claim was true of the code and false of the shipped configuration for most
of the build. `forecast.models` in `configs/settings.yaml` listed only three of
the six, plus a `lightgbm` entry that is not a method in this module and was
filtered out in silence - so in practice three competed, not six. Measured on
96 category series from eight synthetic profiles, the three that were switched
off win outright on 33 of them (median 17, last value 11, damped trend 5), and
restoring them cut mean backtest MAE by 3.1% against the shipped config. The
list now contains exactly the six, and a test fails if a method is implemented
but left out of the config, or configured but not implemented - which is what
let the mismatch survive.

What makes it work with so little data:

- **Walk-forward backtesting.** Predict each month using only the months before
  it, then compare with what happened. With 12 points this gives about 4 honest
  evaluation folds - few, but real.
- **Per-category method selection.** Rent is flat, Travel is spiky, Shopping is
  seasonal. One method for all of them is worse than letting each series pick.
- **Recurring payments are added, not forecast.** Rent and subscriptions have a
  known amount on a known date; predicting them from their own history throws
  away information. Removing them from the series also stops them dominating
  the fit.
- **Prediction intervals, always.** A point forecast with no range invites being
  read as a promise. Category intervals are combined in quadrature rather than
  summed, because categories do not all overshoot in the same month - adding
  them would produce a band so wide it says nothing.
- **A stated caveat.** With under a year of history the forecast says so, on the
  page and in the PDF, because seasonal effects such as festival months cannot
  yet be accounted for.

LightGBM remains available as an extra for the categorizer, where there are
thousands of examples and it can earn its place.

---

## 11. How do you know your forecast is better than "average of last 3 months"?

Because that is the baseline, it is measured on every category, and it is kept
when nothing beats it.

`choose_method()` runs all six methods through the same walk-forward backtest
and compares mean absolute error. A method replaces the moving-average baseline
only when it beats it by at least **5%** - a margin, not a tie-break, because
with four evaluation folds a 1% difference is noise and adopting a more
complicated method on that basis is how forecasting code acquires complexity
that does nothing.

The result is reported honestly on the Forecast page: each category's chosen
method, its error, the baseline's error, the improvement, and a tick where the
baseline was kept. On a typical synthetic year the baseline survives for most
categories, and **that is the finding**, not an embarrassment - for spending
that is essentially flat plus noise, the average of recent months is genuinely
hard to improve on, and a fancier method would only fit the noise.

This is rule 2 of the spec, and the reason it is a rule is that "my model
predicts next month's spending" is unfalsifiable without it. The comparison is
what turns it into a claim.

---

## Bonus: what CI caught that local runs could not

Worth having an answer to, because "the tests pass" is a claim about one
machine until CI exists.

The first CI run went red on three of four jobs. `LogisticRegression` no longer
accepts `n_jobs`, which was being passed as `None` - the default, so it did
nothing except create a compatibility surface. That one argument broke the
training script, the end-to-end pipeline job, and every dashboard page test
simultaneously, because a fresh checkout has no model file and the first-run
bootstrap trains one. The local install was an older scikit-learn that still
accepted it; no amount of local testing would have found this.

The second, on the Python 3.10 leg: password detection matched the text of
pdfplumber's exception, and what survives into that wrapper differs by version -
`"PDFPasswordIncorrect"` on the newer one, the empty string on the older one
3.10 resolves to. A password-protected statement was reported as a corrupt
file. That is worse than a vague error: it sends someone to re-download a
statement that was never broken. Detection now walks the exception's cause
chain, whose type names carry the signal on every version tried.

Both are the same shape of bug - an assumption about a dependency that held on
one machine - and both are the reason the floor version is in the matrix at
all. Dependency ranges are deliberately unpinned at the top end, so the test
job records what they resolved to, since an unpinned range is only useful if
you can see what it chose when something breaks.

---

## 12. How did you protect users' financial data?

The design rule is that financial data never leaves the machine, and the
decisions follow from it rather than being bolted on:

- **Nothing is committed.** `.gitignore` blocks `data/raw/`, every PDF except
  test fixtures and the synthetic samples, every `*.db`, and `reports/`. The
  demo data is fully synthetic - fabricated merchants, handles, names and
  amounts - and is generated by code in the repository, so the project can be
  demonstrated without a real statement existing anywhere near it.
- **Account numbers are reduced on parse.** `extract_account_mask()` keeps only
  the last four digits; the full number never enters the schema, so it cannot
  leak from the database, the export or the report.
- **No network calls at all.** Parsing, categorization and the analytics are
  local. This is also the reason the question answering uses an explicit grammar
  rather than an LLM: sending narrations to an API to work out that "food in
  October" means `category == 'Food & dining'` would trade the premise of the
  project for a convenience. The trade is narrower question coverage, which is
  the right way round.
- **PDF passwords are used and discarded.** They open the file and are never
  stored.
- **The report is written for forwarding.** It is the document most likely to be
  sent to an accountant or a landlord, so it carries the masked last four digits
  and no running balance - what is needed to understand the month, and nothing
  that would matter if it ended up somewhere unintended.
- **Deleting means deleting.** "Start over" clears transactions *and* their
  corrections, so a correction does not outlive the transaction it describes.
- **Exports can be scrubbed, and by default are.** A CSV export carries the raw
  bank narration, which is the most identifying field in the table: it names
  counterparties. Both CSV exports offer "Remove identifying details", on by
  default, which removes the narration for person-to-person transfers, masks
  the local part of personal UPI handles, replaces people's names with stable
  pseudonyms, and clears reference numbers and the account mask. Amounts, dates
  and categories survive, because they are what the export is for and none of
  them names anybody. Businesses are left alone: `NETFLIX.COM` identifies a
  company, and removing it would make the file useless for checking a
  categorization.

  **This was a real bug, not a feature plan.** `privacy.anonymize_on_export:
  true` sat in `configs/settings.yaml` from the scaffolding onward and nothing
  ever read it, so every export left with full narrations while the config said
  otherwise. A privacy setting that does nothing is worse than no setting,
  because it invites someone to share a file believing it was scrubbed. It was
  found by auditing declared settings against the settings the code actually
  reads, and `tests/test_project_claims.py` now fails if any setting goes dead
  again.

**What this does not cover.** The SQLite database is unencrypted on disk, so the
protection is the operating system's file permissions and nothing more. Full-disk
encryption is the realistic mitigation for a local-only app; database-level
encryption would be the next step if it were ever to run anywhere shared.

The export scrub is also only as good as the `is_person` signal it keys off. On
the synthetic data it missed none of 206 genuine person-to-person rows across
3,393 transactions, and over-flagged 64 businesses - which errs in the safe
direction, costing some usefulness rather than privacy. But that signal was
built against this generator's notion of a person, so it is the same circularity
that keeps rule 3 open: it shows the wiring is right, not that coverage holds on
a real statement. Anyone sharing an export of their own data should read it
first.
