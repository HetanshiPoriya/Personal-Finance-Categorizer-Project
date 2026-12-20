"""Render a synthetic statement as a bank-style PDF.

Without this the PDF parsers could only be tested against real statements, which
must never enter the repository. Writing fake statements in each bank's layout
means the table extraction, the wrapped-narration stitching and the per-bank
column maps are all covered by tests that ship with the code.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

#: Column headers and widths (in points) per bank layout.
LAYOUTS: dict[str, dict[str, object]] = {
    "HDFC": {
        "headers": ["Date", "Narration", "Chq/Ref No", "Value Dt", "Withdrawal Amt.", "Deposit Amt.", "Closing Balance"],
        "widths": [52, 230, 52, 52, 62, 62, 66],
        "title": "HDFC BANK LIMITED",
    },
    "SBI": {
        "headers": ["Txn Date", "Value Date", "Description", "Ref No.", "Debit", "Credit", "Balance"],
        "widths": [52, 52, 200, 52, 62, 62, 66],
        "title": "STATE BANK OF INDIA",
    },
    "ICICI": {
        "headers": ["S No", "Value Date", "Txn Date", "Cheque No", "Transaction Remarks", "Withdrawal", "Deposit", "Balance"],
        "widths": [28, 52, 52, 48, 170, 58, 58, 62],
        "title": "ICICI BANK LIMITED",
    },
    "AXIS": {
        "headers": ["Tran Date", "Chq No", "Particulars", "Debit", "Credit", "Balance"],
        "widths": [55, 50, 240, 64, 64, 70],
        "title": "AXIS BANK LIMITED",
    },
    "KOTAK": {
        "headers": ["Date", "Narration", "Chq/Ref No", "Amount", "Balance"],
        "widths": [55, 250, 60, 80, 80],
        "title": "KOTAK MAHINDRA BANK LIMITED",
    },
}


def _row_cells(row: pd.Series, style: str, serial: int) -> list[str]:
    """Lay one transaction out in the given bank's column order."""
    date = row["date"].strftime("%d/%m/%Y")
    debit = f"{row['amount']:,.2f}" if row["direction"] == "DEBIT" else ""
    credit = f"{row['amount']:,.2f}" if row["direction"] == "CREDIT" else ""
    balance = f"{row['balance']:,.2f}"
    narration = str(row["narration"])

    if style == "HDFC":
        return [date, narration, "", date, debit, credit, balance]
    if style == "SBI":
        return [date, date, narration, "", debit, credit, balance]
    if style == "ICICI":
        return [str(serial), date, date, "", narration, debit, credit, balance]
    if style == "AXIS":
        return [date, "", narration, debit, credit, balance]
    if style == "KOTAK":
        suffix = "Dr" if row["direction"] == "DEBIT" else "Cr"
        return [date, narration, "", f"{row['amount']:,.2f} {suffix}", balance]
    raise ValueError(f"Unknown layout: {style}")


def write_pdf(
    df: pd.DataFrame,
    path: str | Path,
    *,
    bank_style: str = "HDFC",
    account_mask: str = "XXXX4321",
    password: str | None = None,
    rows_per_page: int = 28,
) -> Path:
    """Write ``df`` as a ruled, bank-style PDF statement.

    ``password`` encrypts the file, which is how Indian e-statements arrive and
    what the password path in the loader needs to be tested against.
    """
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import (
        PageBreak,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )

    style = bank_style.upper()
    layout = LAYOUTS.get(style)
    if layout is None:
        raise ValueError(f"Unknown bank style {bank_style!r}. Known: {sorted(LAYOUTS)}")

    headers: list[str] = list(layout["headers"])  # type: ignore[arg-type]
    widths: list[int] = list(layout["widths"])  # type: ignore[arg-type]

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    doc_kwargs = {
        "pagesize": landscape(A4),
        "leftMargin": 10 * mm,
        "rightMargin": 10 * mm,
        "topMargin": 12 * mm,
        "bottomMargin": 12 * mm,
    }
    if password:
        from reportlab.lib.pdfencrypt import StandardEncryption

        doc_kwargs["encrypt"] = StandardEncryption(password, canPrint=1)

    doc = SimpleDocTemplate(str(path), **doc_kwargs)

    heading = ParagraphStyle("heading", fontName="Helvetica-Bold", fontSize=11, leading=14)
    sub = ParagraphStyle("sub", fontName="Helvetica", fontSize=7.5, leading=10)
    cell = ParagraphStyle("cell", fontName="Helvetica", fontSize=6.2, leading=7.4)

    start, end = df["date"].min(), df["date"].max()
    story: list[object] = [
        Paragraph(str(layout["title"]), heading),
        Paragraph("Statement of Account", sub),
        Paragraph(f"Account Number: XXXXXXXX{account_mask[-4:]}", sub),
        Paragraph(f"Statement Period: {start:%d-%m-%Y} to {end:%d-%m-%Y}", sub),
        Paragraph("This is a computer generated statement and does not require a signature.", sub),
        Spacer(1, 6 * mm),
    ]

    table_style = TableStyle(
        [
            ("GRID", (0, 0), (-1, -1), 0.4, colors.black),
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DDDDDD")),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, 0), 6.5),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 2),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
        ]
    )

    rows = [_row_cells(row, style, i + 1) for i, (_, row) in enumerate(df.iterrows())]

    for page_start in range(0, len(rows), rows_per_page):
        chunk = rows[page_start : page_start + rows_per_page]
        # Long narrations are wrapped by Paragraph, which is exactly the
        # multi-line-cell case the extractor has to stitch back together.
        data = [headers] + [[Paragraph(c, cell) if c else "" for c in r] for r in chunk]
        table = Table(data, colWidths=widths, repeatRows=1)
        table.setStyle(table_style)
        story.append(table)
        if page_start + rows_per_page < len(rows):
            story.append(PageBreak())

    story.append(Spacer(1, 4 * mm))
    story.append(Paragraph(f"Closing Balance: {df['balance'].iloc[-1]:,.2f}", sub))

    doc.build(story)
    return path


__all__ = ["LAYOUTS", "write_pdf"]
