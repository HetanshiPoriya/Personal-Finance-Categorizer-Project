"""PDF parsing, tested against generated statements in each bank's layout.

Real statements cannot be committed, so every fixture here is written by
``fincat.synthetic.pdf_writer`` at test time. That keeps the whole PDF path -
table extraction, wrapped-narration stitching, per-bank column maps, the
password path - under test without any real financial data.
"""

from __future__ import annotations

import pandas as pd
import pytest

from fincat.parsing.banks import (
    AxisParser,
    GenericPdfParser,
    HdfcParser,
    IciciParser,
    KotakParser,
    SbiParser,
    detect_parser,
)
from fincat.parsing.base import ParseError, PasswordRequiredError
from fincat.parsing.loader import load_statement
from fincat.parsing.pdf_base import (
    _is_password_error,
    has_amount,
    is_noise,
    looks_like_date,
    merge_wrapped_rows,
)
from fincat.synthetic.pdf_writer import write_pdf
from fincat.synthetic.statements import SyntheticProfile, generate_statement

pytest.importorskip("pdfplumber")
pytest.importorskip("reportlab")


@pytest.fixture(scope="module")
def small_statement() -> pd.DataFrame:
    """Two months is enough to span pages without slowing the suite down."""
    return generate_statement(SyntheticProfile(months=2, seed=31))


class TestBankDetection:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("HDFC BANK LIMITED\nStatement of Account", HdfcParser),
            ("STATE BANK OF INDIA\nAccount Statement", SbiParser),
            ("ICICI BANK LIMITED", IciciParser),
            ("AXIS BANK LIMITED", AxisParser),
            ("KOTAK MAHINDRA BANK LIMITED", KotakParser),
        ],
    )
    def test_detects_by_bank_name(self, text, expected):
        assert isinstance(detect_parser(text), expected)

    @pytest.mark.parametrize(
        ("ifsc", "expected"),
        [
            ("IFSC: HDFC0000123", HdfcParser),
            ("IFSC: SBIN0001234", SbiParser),
            ("IFSC: ICIC0000456", IciciParser),
            ("IFSC: UTIB0000789", AxisParser),
            ("IFSC: KKBK0000321", KotakParser),
        ],
    )
    def test_detects_by_ifsc_prefix(self, ifsc, expected):
        assert isinstance(detect_parser(ifsc), expected)

    def test_falls_back_to_generic(self):
        assert isinstance(detect_parser("SOME COOPERATIVE BANK LTD"), GenericPdfParser)

    def test_empty_text_falls_back_to_generic(self):
        assert isinstance(detect_parser(""), GenericPdfParser)

    def test_detection_ignores_whitespace_and_case(self):
        assert isinstance(detect_parser("hdfc    bank"), HdfcParser)

    def test_narrations_do_not_decide_the_bank(self):
        """An Axis statement is full of other banks' codes in its UPI handles;
        detection must read only the masthead or the wrong column map is used."""
        page = (
            "AXIS BANK LIMITED\n"
            "Statement of Account\n"
            "Account Number: XXXXXXXX4321\n"
            "Tran Date Chq No Particulars Debit Credit Balance\n"
            "01/11/2026 UPI-SWIGGY-swiggy.food@hdfcbank-SBIN0001234-41234 450.00 23,550.00\n"
            "02/11/2026 NEFT DR-HDFC0000001-ACME CORP-998877 1,200.00 22,350.00\n"
        )
        assert isinstance(detect_parser(page), AxisParser)

    def test_serial_numbered_rows_do_not_decide_the_bank(self):
        """ICICI prints a serial number before the date, so the transaction
        rows must still be recognised as rows and excluded from the masthead."""
        page = (
            "ICICI BANK LIMITED\n"
            "Statement of Account\n"
            "S No Value Date Txn Date Cheque No Transaction Remarks Withdrawal Deposit Balance\n"
            "1 01/11/2026 01/11/2026 UPI/41234/Pay/SWIGGY/SBIN/swiggy@hdfcbank 450.00 23,550.00\n"
        )
        assert isinstance(detect_parser(page), IciciParser)

    def test_header_text_stops_at_the_first_transaction(self):
        from fincat.parsing.banks import header_text

        page = "AXIS BANK LIMITED\nStatement of Account\n01/11/2026 SBIN0001234 450.00\n"
        assert "SBIN0001234" not in header_text(page)


class TestAccountMask:
    @pytest.mark.parametrize(
        "text",
        [
            "Account Number: 50100123454321",
            "A/C NO : 5010 0123 4543 21",
            "Account No. XXXXXXXX4321",
        ],
    )
    def test_extracts_last_four_digits(self, text):
        assert HdfcParser().extract_account_mask(text) == "XXXX4321"

    def test_returns_blank_when_absent(self):
        assert HdfcParser().extract_account_mask("no account here") == ""

    def test_never_keeps_the_full_number(self):
        """Only the last four digits may survive - the rest is not stored."""
        mask = HdfcParser().extract_account_mask("Account Number: 50100123454321")
        assert "5010" not in mask
        assert mask.startswith("XXXX")


class TestRowHelpers:
    @pytest.mark.parametrize(
        "line",
        [
            "Page 1 of 4",
            "Statement of Account",
            "This is a computer generated statement",
            "Opening Balance",
            "Closing Balance",
            "Date Narration Chq/Ref No",
            "IFSC: HDFC0000123",
            "   ",
        ],
    )
    def test_recognises_page_furniture(self, line):
        assert is_noise(line)

    def test_a_transaction_line_is_not_noise(self):
        assert not is_noise("01/12/2026 UPI-SWIGGY-swiggy@ybl 450.00 1,39,550.00")

    @pytest.mark.parametrize("cell", ["01/12/2026", "14-Dec-2026", "2026-12-14", "14.12.2026"])
    def test_date_cells(self, cell):
        assert looks_like_date(cell)

    @pytest.mark.parametrize("cell", ["", "Narration", "450.00", "REF001", None])
    def test_non_date_cells(self, cell):
        assert not looks_like_date(cell)

    def test_has_amount(self):
        assert has_amount(["01/12/2026", "SWIGGY", "450.00"])

    def test_a_date_is_not_an_amount(self):
        """Stripping separators would turn 01/12/2026 into 1122026, making the
        date cell of every row look like money and misleading column inference."""
        assert not has_amount(["01/12/2026", "SWIGGY", ""])
        assert not has_amount(["14-Dec-2026"])

    @pytest.mark.parametrize(
        "cells",
        [
            ["Date", "Narration", "Chq/Ref No", "Withdrawal Amt.", "Deposit Amt.", "Closing Balance"],
            ["S No", "Value Date", "Txn Date", "Cheque No", "Transaction Remarks", "Withdrawal", "Deposit", "Balance"],
            ["Tran Date", "Chq No", "Particulars", "Debit", "Credit", "Balance"],
        ],
    )
    def test_repeated_column_headers_are_recognised(self, cells):
        from fincat.parsing.pdf_base import is_header_row

        assert is_header_row(cells)

    def test_a_transaction_row_is_not_a_header(self):
        from fincat.parsing.pdf_base import is_header_row

        assert not is_header_row(["01/12/2026", "UPI-SWIGGY-swiggy@ybl", "", "450.00", "23550.00"])

    def test_a_short_row_is_not_a_header(self):
        from fincat.parsing.pdf_base import is_header_row

        assert not is_header_row(["Date", "Balance"])


class TestWrappedRows:
    def test_stitches_a_continuation_onto_the_row_above(self):
        rows = [
            ["01/12/2026", "UPI-SWIGGY-swiggy.food@ybl", "", "450.00", "23550.00"],
            ["", "YESB0000001-412345-Payment", "", "", ""],
            ["03/12/2026", "NETFLIX.COM", "", "649.00", "22901.00"],
        ]
        merged = merge_wrapped_rows(rows)
        assert len(merged) == 2
        assert "412345-Payment" in merged[0][1]
        assert merged[1][1] == "NETFLIX.COM"

    def test_handles_several_continuations(self):
        rows = [
            ["01/12/2026", "UPI-SWIGGY", "", "450.00", "23550.00"],
            ["", "part two", "", "", ""],
            ["", "part three", "", "", ""],
        ]
        merged = merge_wrapped_rows(rows)
        assert merged[0][1] == "UPI-SWIGGY part two part three"

    def test_drops_header_junk_before_the_first_transaction(self):
        rows = [
            ["Account Holder", "A N Other", "", "", ""],
            ["01/12/2026", "NETFLIX.COM", "", "649.00", "22901.00"],
        ]
        merged = merge_wrapped_rows(rows)
        assert len(merged) == 1

    def test_blank_continuations_are_ignored(self):
        rows = [
            ["01/12/2026", "NETFLIX.COM", "", "649.00", "22901.00"],
            ["", "", "", "", ""],
        ]
        assert len(merge_wrapped_rows(rows)) == 1

    def test_respects_a_shifted_date_column(self):
        """ICICI prints a serial number first, so the date is in column 2."""
        rows = [
            ["1", "01/12/2026", "01/12/2026", "", "NETFLIX.COM", "649.00", "", "22901.00"],
            ["", "", "", "", "subscription renewal", "", "", ""],
        ]
        merged = merge_wrapped_rows(rows, date_column=2, narration_column=4)
        assert len(merged) == 1
        assert "subscription renewal" in merged[0][4]

    def test_empty_input(self):
        assert merge_wrapped_rows([]) == []


class TestPdfRoundTrip:
    """Write a statement as a PDF, read it back, and require the numbers to match."""

    @pytest.mark.parametrize("style", ["HDFC", "SBI", "ICICI", "AXIS", "KOTAK"])
    def test_recovers_every_transaction(self, tmp_path, small_statement, style):
        path = write_pdf(small_statement, tmp_path / f"{style}.pdf", bank_style=style)
        result = load_statement(path)

        assert result.n_transactions == len(small_statement), (
            f"{style}: parsed {result.n_transactions} of {len(small_statement)}; "
            f"warnings: {result.warnings}"
        )

    @pytest.mark.parametrize("style", ["HDFC", "SBI", "ICICI", "AXIS", "KOTAK"])
    def test_amounts_and_directions_match(self, tmp_path, small_statement, style):
        path = write_pdf(small_statement, tmp_path / f"{style}.pdf", bank_style=style)
        parsed = load_statement(path).transactions

        assert parsed["amount"].sum() == pytest.approx(
            small_statement["amount"].sum(), rel=1e-6
        )
        assert (
            parsed["direction"].value_counts().to_dict()
            == small_statement["direction"].value_counts().to_dict()
        )

    @pytest.mark.parametrize("style", ["HDFC", "SBI", "ICICI", "AXIS"])
    def test_balance_check_passes(self, tmp_path, small_statement, style):
        """The strongest signal that no row was dropped or duplicated."""
        path = write_pdf(small_statement, tmp_path / f"{style}.pdf", bank_style=style)
        result = load_statement(path)
        assert not any("Balance check failed" in w for w in result.warnings), result.warnings

    def test_detects_the_right_bank(self, tmp_path, small_statement):
        path = write_pdf(small_statement, tmp_path / "sbi.pdf", bank_style="SBI")
        result = load_statement(path)
        assert result.bank == "SBI"
        assert result.parser_name == "SbiParser"

    def test_extracts_the_account_mask(self, tmp_path, small_statement):
        path = write_pdf(
            small_statement, tmp_path / "hdfc.pdf", bank_style="HDFC", account_mask="XXXX9876"
        )
        result = load_statement(path)
        assert result.account_mask == "XXXX9876"

    def test_spans_multiple_pages(self, tmp_path, small_statement):
        path = write_pdf(
            small_statement, tmp_path / "hdfc.pdf", bank_style="HDFC", rows_per_page=15
        )
        result = load_statement(path)
        assert result.meta["pages"] > 1
        assert result.n_transactions == len(small_statement)

    def test_repeated_page_headers_do_not_become_rows(self, tmp_path, small_statement):
        path = write_pdf(
            small_statement, tmp_path / "hdfc.pdf", bank_style="HDFC", rows_per_page=10
        )
        parsed = load_statement(path).transactions
        assert not parsed["narration"].str.contains("Narration", case=False).any()
        assert not parsed["narration"].str.contains("Closing Balance", case=False).any()

    def test_long_narrations_survive(self, tmp_path, small_statement):
        """Narrations wrap across lines in the PDF and must be stitched back."""
        path = write_pdf(small_statement, tmp_path / "hdfc.pdf", bank_style="HDFC")
        parsed = load_statement(path).transactions
        longest_source = small_statement["narration"].str.len().max()
        assert parsed["narration"].str.len().max() >= longest_source * 0.9

    def test_reupload_is_deduplicated(self, tmp_path, small_statement):
        from fincat.parsing.loader import load_many

        first = write_pdf(small_statement, tmp_path / "a.pdf", bank_style="HDFC")
        second = write_pdf(small_statement, tmp_path / "b.pdf", bank_style="HDFC")
        merged, results, _ = load_many([first, second])
        assert len(results) == 2
        assert len(merged) == len(small_statement)


class TestPasswordProtected:
    def test_opens_with_the_right_password(self, tmp_path, small_statement):
        path = write_pdf(
            small_statement, tmp_path / "locked.pdf", bank_style="HDFC", password="test1234"
        )
        result = load_statement(path, password="test1234")
        assert result.n_transactions == len(small_statement)
        assert result.meta["password_protected"] is True

    def test_raises_a_clear_error_without_a_password(self, tmp_path, small_statement):
        path = write_pdf(
            small_statement, tmp_path / "locked.pdf", bank_style="HDFC", password="test1234"
        )
        with pytest.raises(PasswordRequiredError, match="password protected"):
            load_statement(path)

    def test_raises_on_a_wrong_password(self, tmp_path, small_statement):
        path = write_pdf(
            small_statement, tmp_path / "locked.pdf", bank_style="HDFC", password="test1234"
        )
        with pytest.raises(PasswordRequiredError):
            load_statement(path, password="wrong")

    def test_the_password_is_not_retained(self, tmp_path, small_statement):
        """It opens the file and is dropped; nothing stores it."""
        path = write_pdf(
            small_statement, tmp_path / "locked.pdf", bank_style="HDFC", password="test1234"
        )
        result = load_statement(path, password="test1234")
        assert "test1234" not in repr(result.meta)
        assert "password" not in {k.lower() for k in result.meta} - {"password_protected"}


class TestGenericFallback:
    def test_reads_an_unrecognised_layout(self, tmp_path, small_statement):
        """A bank with no dedicated parser still yields usable rows."""
        path = write_pdf(small_statement, tmp_path / "unknown.pdf", bank_style="AXIS")

        import pdfplumber

        with pdfplumber.open(path) as pdf:
            rows = GenericPdfParser().parse(pdf)

        assert len(rows) == len(small_statement)
        assert rows["amount"].notna().all()

    def test_warns_when_the_bank_is_unknown(self, tmp_path, small_statement, monkeypatch):
        path = write_pdf(small_statement, tmp_path / "x.pdf", bank_style="HDFC")
        monkeypatch.setattr(
            "fincat.parsing.loader.detect_parser", lambda _text: GenericPdfParser()
        )
        result = load_statement(path)
        assert any("not recognised" in w for w in result.warnings)


class TestPdfErrors:
    def test_rejects_a_file_that_is_not_a_pdf(self, tmp_path):
        path = tmp_path / "fake.pdf"
        path.write_text("this is not a pdf", encoding="utf-8")
        with pytest.raises(ParseError):
            load_statement(path)

    def test_rejects_a_pdf_with_no_tables(self, tmp_path):
        from reportlab.pdfgen import canvas

        path = tmp_path / "prose.pdf"
        c = canvas.Canvas(str(path))
        c.drawString(72, 720, "Dear customer, your statement will follow shortly.")
        c.save()

        with pytest.raises(ParseError):
            load_statement(path)


class TestPasswordErrorDetection:
    """Password detection must not depend on the wrapper's message text.

    pdfplumber wraps whatever pdfminer raised, and what survives into the
    wrapper differs by version. On the version developed against, ``str(exc)``
    is ``"PDFPasswordIncorrect"``; on the older one that Python 3.10 resolves
    to, it is the empty string. Matching the message alone silently turned
    "this file needs a password" into "this file is corrupt", which sends the
    user off to re-download a statement that was never broken. Found by CI on
    the 3.10 leg, which is the reason for testing the claimed floor.
    """

    class _Wrapper(Exception):
        pass

    class _PDFPasswordIncorrect(Exception):
        pass

    def test_the_message_carries_it(self):
        assert _is_password_error(self._Wrapper("PDFPasswordIncorrect"))

    def test_an_empty_message_with_a_naming_cause(self):
        try:
            try:
                raise self._PDFPasswordIncorrect("")
            except self._PDFPasswordIncorrect as inner:
                raise self._Wrapper("") from inner
        except self._Wrapper as exc:
            assert _is_password_error(exc)

    def test_an_encrypted_wording_also_counts(self):
        assert _is_password_error(self._Wrapper("file has been encrypted"))

    def test_a_corrupt_file_is_not_a_password_problem(self):
        # Reporting the wrong cause is worse than reporting a vague one: it
        # tells the user to go and find a password that does not exist.
        assert not _is_password_error(
            self._Wrapper("No /Root object! - Is this really a PDF?")
        )

    def test_a_cycle_in_the_cause_chain_terminates(self):
        first = self._Wrapper("one")
        second = self._Wrapper("two")
        first.__cause__ = second
        second.__cause__ = first
        assert _is_password_error(first) is False
