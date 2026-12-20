"""Generate the synthetic demo statements shipped in ``sample_data/``.

These are the only statements that may be committed: every value is fabricated,
so the public demo carries no real financial data.

    python scripts/make_sample_data.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

from fincat.config import load_settings, project_root
from fincat.synthetic.pdf_writer import write_pdf
from fincat.synthetic.statements import SyntheticProfile, generate_statement, write_csv


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output directory (default: sample_data/ in the project root).",
    )
    parser.add_argument("--months", type=int, default=14)
    parser.add_argument("--seed", type=int, default=20261220)
    parser.add_argument(
        "--no-pdf", action="store_true", help="Skip the PDF, write only the CSV."
    )
    args = parser.parse_args()

    out_dir = args.out or load_settings().path("sample_dir")
    out_dir.mkdir(parents=True, exist_ok=True)

    profile = SyntheticProfile(months=args.months, seed=args.seed)
    df = generate_statement(profile)

    csv_path = write_csv(df, out_dir / "demo_hdfc_statement.csv", bank_style="HDFC")
    written = [csv_path]

    if not args.no_pdf:
        written.append(
            write_pdf(df, out_dir / "demo_hdfc_statement.pdf", bank_style="HDFC")
        )
        # A second bank, so the demo shows multi-bank merging and dedupe.
        short = generate_statement(SyntheticProfile(months=4, seed=args.seed + 1, bank="SBI"))
        written.append(write_pdf(short, out_dir / "demo_sbi_statement.pdf", bank_style="SBI"))

    # Ground truth for evaluation; the app never reads this.
    truth = df[["date", "narration", "amount", "direction", "true_category", "true_merchant"]]
    truth_path = out_dir / "demo_ground_truth.csv"
    truth.to_csv(truth_path, index=False)
    written.append(truth_path)

    root = project_root()
    print(f"{len(df)} transactions, {df['date'].min():%b %Y} to {df['date'].max():%b %Y}")
    for path in written:
        try:
            shown = path.relative_to(root)
        except ValueError:
            shown = path
        print(f"  wrote {shown}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
