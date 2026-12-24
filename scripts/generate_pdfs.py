"""Generate the three PDF documents in the Kettlebrook corpus.

Run from the repo root:  python scripts/generate_pdfs.py
Requires: pip install reportlab
"""
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "corpus" / "products"
styles = getSampleStyleSheet()


def table(rows, col_widths=None):
    t = Table(rows, colWidths=col_widths, hAlign="LEFT")
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E6E1D8")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return t


def build(filename, story):
    doc = SimpleDocTemplate(str(OUT / filename), pagesize=letter, leftMargin=inch, rightMargin=inch)
    doc.build(story)
    print("wrote", filename)


def h1(t):
    return Paragraph(t, styles["Title"])


def h2(t):
    return Paragraph(t, styles["Heading2"])


def p(t):
    return Paragraph(t, styles["BodyText"])


def sp(h=10):
    return Spacer(1, h)


# 1. Product specification sheet (table lookups)
build(
    "spec-sheet.pdf",
    [
        h1("Kettlebrook Product Specifications"),
        p("Prices as of December 2026. Prices are in US dollars."),
        sp(),
        table(
            [
                ["Specification", "Aurora X2", "Tide G1", "KB1 Kettle"],
                ["Product type", "Espresso machine", "Burr grinder", "Electric kettle"],
                ["Price", "$649", "$229", "$89"],
                ["Power", "1450 W", "150 W", "1200 W"],
                ["Voltage", "120 V", "120 V", "120 V"],
                ["Capacity", "1.8 L water tank", "250 g hopper", "1.0 L"],
                ["Weight", "9.2 kg", "2.4 kg", "1.1 kg"],
                ["Colors", "Matte Black, Copper", "Black, White", "Black, Sage"],
                ["Standard warranty", "2 years", "1 year", "1 year"],
            ],
            [1.5 * inch, 1.6 * inch, 1.5 * inch, 1.5 * inch],
        ),
        sp(),
        p("Specifications may change without notice. Sale prices are shown on the product page."),
    ],
)

# 2. KB1 kettle manual (prose + table)
build(
    "kb1-kettle-manual.pdf",
    [
        h1("KB1 Electric Kettle - Owner's Manual"),
        h2("Overview"),
        p("The KB1 is a 1.0 L gooseneck kettle with variable temperature control. It is rated at 1200 W."),
        h2("Temperature presets"),
        p("The KB1 has five temperature presets. Press the temperature button to cycle through them."),
        table(
            [
                ["Preset", "Temperature", "Suggested use"],
                ["1", "80 degrees C", "Green tea"],
                ["2", "85 degrees C", "White tea"],
                ["3", "90 degrees C", "Oolong, light roast French press"],
                ["4", "95 degrees C", "Pour-over coffee"],
                ["5", "100 degrees C", "Black tea, herbal tea"],
            ],
            [0.8 * inch, 1.5 * inch, 3.2 * inch],
        ),
        sp(),
        h2("Keep warm"),
        p("After boiling, the kettle can hold the selected temperature for 30 minutes and then switches itself off."),
        h2("Safety features"),
        p("Boil-dry protection switches the kettle off automatically if there is not enough water. "
          "If the water-drop icon blinks, add water and press the power button again."),
        h2("Care"),
        p("Descale the kettle on the schedule in the Descaling Guide. Never immerse the base in water."),
    ],
)

# 3. Filter compatibility chart (table lookups)
build(
    "filter-compatibility.pdf",
    [
        h1("Paper Filter Compatibility Chart"),
        p("Find the Kettlebrook filter that fits your brewer. Each pack contains 100 filters."),
        sp(),
        table(
            [
                ["Filter", "Fits", "Price (pack of 100)"],
                ["F1", "Brook Dripper S, V60 size 01 cone drippers", "$6"],
                ["F2", "Brook Dripper L, V60 size 02 cone drippers", "$7"],
                ["F3", "Chemex 6-cup and 8-cup", "$11"],
                ["F4", "Flat-bottom baskets for 8-12 cup drip machines", "$5"],
            ],
            [0.8 * inch, 3.8 * inch, 1.5 * inch],
        ),
        sp(),
        p("Filters are accessories and are covered by the 90 day accessory warranty."),
    ],
)
