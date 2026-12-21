"""CSV parsing: fuzzy header matching and real-world export quirks."""

from __future__ import annotations

import io

import pandas as pd
import pytest

from fincat.parsing.base import ParseError
from fincat.parsing.csv_parser import (
    CsvStatementParser,
    match_headers,
    normalize_header,
    parse_csv,
)
from fincat.parsing.loader import load_statement
from fincat.schema import CREDIT, DEBIT

HDFC_CSV = """HDFC BANK LIMITED - Statement of Account
Account Number,XXXXXXXX4321
Statement Period,01-12-2026 to 31-12-2026

Date,Narration,Chq/Ref No,Value Dt,Withdrawal Amt.,Deposit Amt.,Closing Balance
01/12/2026,NEFT-SBIN0001234-ACME CORP-SALARY DEC,REF001,01/12/2026,,"92,000.00","1,40,000.00"
03/12/2026,UPI-SWIGGY-swiggy.food@ybl-YESB0000001-412345-Pay,REF002,03/12/2026,450.00,,"1,39,550.00"
05/12/2026,NETFLIX.COM,REF003,05/12/2026,649.00,,"1,38,901.00"
07/12/2026,POS 4321XXXXXX1234 DMART AVENUE SUPERMARKETS MUMBAI,REF004,07/12/2026,"2,310.50",,"1,36,590.50"

,Closing Balance,,,,,"1,36,590.50"
"""

SBI_CSV = """Txn Date,Description,Ref No./Cheque No.,Debit,Credit,Balance
01-12-2026,TO TRANSFER-UPI/DR/412345/ZOMATO/HDFC/zomato@hdfcbank/Pay,412345,320.00,,24180.00
02-12-2026,BY TRANSFER-NEFT*SBIN0001234*998877*ACME CORP,998877,,92000.00,116180.00
"""

SINGLE_AMOUNT_CSV = """Transaction Date,Transaction Remarks,Amount,Dr / Cr,Balance
01/12/2026,UPI/412345/Pay/UBER INDIA/ICIC/uber.pay@icici,245.50,DR,23754.50
02/12/2026,SALARY CREDIT ACME CORP,92000.00,CR,115754.50
"""

SIGNED_AMOUNT_CSV = """Date,Particulars,Amount,Balance
01/12/2026,UPI/P2M/412345/BLINKIT/blinkit@ybl,-845.00,23155.00
02/12/2026,NEFT/HDFC0000001/ACME CORP/998877,92000.00,115155.00
"""


def _write(tmp_path, name, content):
    path = tmp_path / name
    path.write_text(content, encoding="utf-8")
    return path


class TestHeaderMatching:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("Withdrawal Amt.", "withdrawal amt"),
            ("Deposit Amount (INR)", "deposit amount"),
            ("Txn_Date", "txn date"),
            ("  BALANCE  ", "balance"),
        ],
    )
    def test_normalize_header(self, raw, expected):
        assert normalize_header(raw) == expected

    def test_maps_hdfc_headers(self):
        mapping = match_headers(
            ["Date", "Narration", "Chq/Ref No", "Value Dt", "Withdrawal Amt.", "Deposit Amt.", "Closing Balance"]
        )
        assert mapping["date"] in {"Date", "Value Dt"}
        assert mapping["narration"] == "Narration"
        assert mapping["withdrawal"] == "Withdrawal Amt."
        assert mapping["deposit"] == "Deposit Amt."
        assert mapping["balance"] == "Closing Balance"

    def test_maps_sbi_headers(self):
        mapping = match_headers(["Txn Date", "Description", "Ref No./Cheque No.", "Debit", "Credit", "Balance"])
        assert mapping["withdrawal"] == "Debit"
        assert mapping["deposit"] == "Credit"
        assert mapping["narration"] == "Description"

    def test_debit_and_credit_are_not_both_claimed(self):
        """Greedy assignment must not map both money columns to one field."""
        mapping = match_headers(["Date", "Particulars", "Debit", "Credit", "Balance"])
        assert mapping["withdrawal"] != mapping["deposit"]

    def test_unknown_headers_are_ignored(self):
        mapping = match_headers(["Foo", "Bar", "Baz"])
        assert mapping == {}

    def test_handles_inr_suffixed_headers(self):
        mapping = match_headers(["Transaction Date", "Withdrawal Amount (INR)", "Balance (INR)"])
        assert "withdrawal" in mapping
        assert "balance" in mapping


class TestParseCsv:
    def test_skips_the_preamble_and_finds_the_header(self, tmp_path):
        result = parse_csv(_write(tmp_path, "hdfc.csv", HDFC_CSV))
        assert result.n_transactions == 4

    def test_reads_amounts_and_directions(self, tmp_path):
        df = parse_csv(_write(tmp_path, "hdfc.csv", HDFC_CSV)).transactions
        salary = df[df["narration"].str.contains("SALARY")].iloc[0]
        assert salary["amount"] == pytest.approx(92000.0)
        assert salary["direction"] == CREDIT

        swiggy = df[df["narration"].str.contains("SWIGGY")].iloc[0]
        assert swiggy["amount"] == pytest.approx(450.0)
        assert swiggy["direction"] == DEBIT

    def test_indian_digit_grouping_in_balance(self, tmp_path):
        df = parse_csv(_write(tmp_path, "hdfc.csv", HDFC_CSV)).transactions
        assert df["balance"].iloc[0] == pytest.approx(140000.0)

    def test_footer_row_is_dropped(self, tmp_path):
        df = parse_csv(_write(tmp_path, "hdfc.csv", HDFC_CSV)).transactions
        assert not df["narration"].str.fullmatch("Closing Balance").any()

    def test_balance_check_passes(self, tmp_path):
        result = parse_csv(_write(tmp_path, "hdfc.csv", HDFC_CSV))
        assert not any("Balance check failed" in w for w in result.warnings)

    def test_sbi_style_headers(self, tmp_path):
        df = parse_csv(_write(tmp_path, "sbi.csv", SBI_CSV)).transactions
        assert len(df) == 2
        assert df.loc[df["narration"].str.contains("ZOMATO"), "direction"].iloc[0] == DEBIT
        assert df.loc[df["narration"].str.contains("ACME"), "direction"].iloc[0] == CREDIT

    def test_single_amount_column_with_dr_cr_indicator(self, tmp_path):
        df = parse_csv(_write(tmp_path, "icici.csv", SINGLE_AMOUNT_CSV)).transactions
        assert len(df) == 2
        assert df.loc[df["narration"].str.contains("UBER"), "direction"].iloc[0] == DEBIT
        assert df.loc[df["narration"].str.contains("SALARY"), "direction"].iloc[0] == CREDIT

    def test_signed_amount_column(self, tmp_path):
        df = parse_csv(_write(tmp_path, "axis.csv", SIGNED_AMOUNT_CSV)).transactions
        blinkit = df[df["narration"].str.contains("BLINKIT")].iloc[0]
        assert blinkit["amount"] == pytest.approx(845.0)
        assert blinkit["direction"] == DEBIT

    def test_reference_is_appended_to_narration(self, tmp_path):
        df = parse_csv(_write(tmp_path, "hdfc.csv", HDFC_CSV)).transactions
        assert "REF002" in df[df["narration"].str.contains("SWIGGY")]["narration"].iloc[0]

    def test_semicolon_delimiter(self, tmp_path):
        content = SBI_CSV.replace(",", ";")
        df = parse_csv(_write(tmp_path, "semi.csv", content)).transactions
        assert len(df) == 2

    def test_tab_delimiter(self, tmp_path):
        content = SBI_CSV.replace(",", "\t")
        df = parse_csv(_write(tmp_path, "tabs.tsv", content)).transactions
        assert len(df) == 2

    def test_summary_line(self, tmp_path):
        result = parse_csv(_write(tmp_path, "hdfc.csv", HDFC_CSV))
        summary = result.summary()
        assert "4 transactions" in summary
        assert "Dec 2026" in summary

    def test_rejects_a_file_without_a_date_column(self, tmp_path):
        bad = "Foo,Bar\n1,2\n"
        with pytest.raises(ParseError, match="No date column"):
            parse_csv(_write(tmp_path, "bad.csv", bad))

    def test_rejects_an_empty_file(self, tmp_path):
        with pytest.raises(ParseError, match="empty"):
            parse_csv(_write(tmp_path, "empty.csv", "   "))

    def test_accepts_bytes_with_a_filename(self):
        result = load_statement(SBI_CSV.encode("utf-8"), filename="statement.csv")
        assert result.n_transactions == 2


class TestLoader:
    def test_dispatches_csv_by_extension(self, tmp_path):
        result = load_statement(_write(tmp_path, "hdfc.csv", HDFC_CSV))
        assert result.n_transactions == 4

    def test_rejects_unknown_extensions(self, tmp_path):
        path = _write(tmp_path, "notes.docx", "x")
        with pytest.raises(ParseError, match="Unsupported file type"):
            load_statement(path)

    def test_requires_a_filename_for_raw_bytes(self):
        with pytest.raises(ParseError, match="filename"):
            load_statement(b"some,bytes")

    def test_load_many_merges_and_deduplicates(self, tmp_path):
        from fincat.parsing.loader import load_many

        first = _write(tmp_path, "a.csv", HDFC_CSV)
        second = _write(tmp_path, "b.csv", HDFC_CSV)  # the same month again
        merged, results, errors = load_many([first, second])
        assert len(results) == 2
        assert len(merged) == 4, "overlapping uploads must not double the rows"
        assert any("counted once" in e for e in errors)

    def test_load_many_survives_one_bad_file(self, tmp_path):
        from fincat.parsing.loader import load_many

        good = _write(tmp_path, "good.csv", HDFC_CSV)
        bad = _write(tmp_path, "bad.csv", "Foo,Bar\n1,2\n")
        merged, results, errors = load_many([good, bad])
        assert len(merged) == 4
        assert len(results) == 1
        assert any("bad.csv" in e for e in errors)

    def test_load_many_with_no_readable_files(self, tmp_path):
        from fincat.parsing.loader import load_many

        bad = _write(tmp_path, "bad.csv", "Foo,Bar\n1,2\n")
        merged, results, errors = load_many([bad])
        assert merged.empty
        assert results == []
        assert len(errors) == 1


def test_parsed_statement_date_range(tmp_path):
    result = parse_csv(_write(tmp_path, "hdfc.csv", HDFC_CSV))
    start, end = result.date_range
    assert start == pd.Timestamp("2026-12-01")
    assert end == pd.Timestamp("2026-12-07")


class TestExcel:
    """The Upload page offers .xlsx, so it has to actually work.

    Excel is detected by content, not by extension: an upload arrives as a
    stream with no path, and dispatching on the suffix alone used to send a
    spreadsheet down the CSV branch, where zip bytes were decoded as text.
    """

    @staticmethod
    def _xlsx_bytes(preamble_rows: int = 0) -> bytes:
        """Build a spreadsheet statement, optionally with junk rows on top."""
        rows = [["HDFC BANK LIMITED - Statement of Account", "", "", "", ""]][
            :preamble_rows
        ]
        rows += [
            ["Date", "Narration", "Withdrawal Amt.", "Deposit Amt.", "Closing Balance"],
            ["01/12/2026", "NEFT-SBIN0001234-ACME CORP-SALARY DEC", "", "92000.00", "140000.00"],
            ["03/12/2026", "UPI-SWIGGY-swiggy.food@ybl-YESB0000001-412345-Pay", "450.00", "", "139550.00"],
            ["05/12/2026", "NETFLIX.COM", "649.00", "", "138901.00"],
        ]
        buffer = io.BytesIO()
        pd.DataFrame(rows).to_excel(buffer, header=False, index=False)
        return buffer.getvalue()

    def test_reads_an_xlsx_from_a_path(self, tmp_path):
        path = tmp_path / "statement.xlsx"
        path.write_bytes(self._xlsx_bytes())

        result = load_statement(path)

        assert result.n_transactions == 3
        assert result.transactions["narration"].iloc[2] == "NETFLIX.COM"
        assert result.transactions["amount"].iloc[0] == pytest.approx(92000.00)
        assert result.transactions["direction"].iloc[0] == CREDIT
        assert result.transactions["direction"].iloc[1] == DEBIT

    def test_reads_an_xlsx_from_a_stream(self):
        """This is the upload path: a file-like object with no path at all."""
        stream = io.BytesIO(self._xlsx_bytes())

        result = load_statement(stream, filename="statement.xlsx")

        assert result.n_transactions == 3
        assert result.transactions["amount"].iloc[1] == pytest.approx(450.00)

    def test_reads_an_xlsx_from_bytes(self):
        result = load_statement(self._xlsx_bytes(), filename="statement.xlsx")

        assert result.n_transactions == 3

    def test_skips_preamble_rows_above_the_header(self):
        result = load_statement(self._xlsx_bytes(preamble_rows=1), filename="s.xlsx")

        assert result.n_transactions == 3
        assert "Narration" not in result.transactions["narration"].tolist()

    def test_a_misnamed_csv_is_still_read_as_csv(self, tmp_path):
        """Content wins over extension, so a CSV named .xlsx still parses."""
        path = tmp_path / "actually_csv.xlsx"
        path.write_text(SBI_CSV, encoding="utf-8")

        result = load_statement(path)

        assert result.n_transactions == 2

    def test_old_format_xls_says_what_to_do_about_it(self, tmp_path):
        """No declared dependency reads OLE2 .xls, so say so plainly."""
        path = tmp_path / "statement.csv"  # suffix the loader accepts
        path.write_bytes(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\x00" * 64)

        with pytest.raises(ParseError, match="save it as .xlsx or .csv"):
            load_statement(path)

    def test_xls_is_no_longer_advertised(self):
        """Dropped from the accepted suffixes, because it cannot be read."""
        assert ".xls" not in CsvStatementParser.SUFFIXES
        assert ".xlsx" in CsvStatementParser.SUFFIXES

        with pytest.raises(ParseError, match="Unsupported file type"):
            load_statement(b"anything", filename="statement.xls")
