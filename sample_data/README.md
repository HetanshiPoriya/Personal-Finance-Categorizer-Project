# Sample data

Every file here is **synthetic**. The transactions, merchants, UPI handles,
account numbers and person names are all fabricated by
`scripts/make_sample_data.py`; none of it comes from a real account.

| File | What it is |
|---|---|
| `demo_hdfc_statement.csv` | 14 months in HDFC CSV export format |
| `demo_hdfc_statement.pdf` | The same data as a ruled, multi-page PDF |
| `demo_sbi_statement.pdf` | 4 overlapping months from a second bank, for merge/dedupe |
| `demo_ground_truth.csv` | True category and merchant per transaction, for evaluation |

Regenerate with:

```bash
python scripts/make_sample_data.py
```

The profile is a salaried urban Indian spender: a monthly salary, rent, four
subscriptions, an EMI, a SIP, everyday food/transport/grocery spending, a
festival-season bump in October and November, and a handful of deliberate
outliers so anomaly detection has known positives.
