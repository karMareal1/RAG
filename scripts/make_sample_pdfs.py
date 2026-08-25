"""Generate the demo corpus in data/samples/.

Three documents, chosen to exercise different parts of the pipeline:

* ``acme_employee_handbook.pdf``      digital text, doc_type -> policy
* ``northwind_q3_financials.pdf``     digital text, doc_type -> financial_report
* ``orbit_t9_thermostat_manual.pdf``  image-only pages, doc_type -> technical_manual
                                      (there is no text layer, so ingestion must
                                      fall back to OCR)

Run:  python scripts/make_sample_pdfs.py
"""

from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate

OUT = Path(__file__).resolve().parent.parent / "data" / "samples"

# ---------------------------------------------------------------------------
# 1. Policy document (digital)
# ---------------------------------------------------------------------------

HANDBOOK = [
    ("h1", "Acme Robotics — Employee Handbook"),
    ("h2", "1. Purpose and Scope"),
    ("p", "This handbook states the policy of Acme Robotics, Inc. for all full-time "
          "and part-time employees in the United States. Where a written employment "
          "agreement conflicts with this handbook, the employment agreement controls. "
          "The handbook was last revised on 14 March 2025."),
    ("h2", "2. Paid Time Off"),
    ("p", "Full-time employees accrue paid time off (PTO) at a rate of 1.75 days per "
          "month, for a total of 21 days per calendar year. Employees in their first "
          "90 days of employment accrue PTO but are not eligible to use it. Unused PTO "
          "carries over to the following year up to a maximum of 10 days; any balance "
          "above 10 days is forfeited on 31 December."),
    ("p", "Requests for more than five consecutive PTO days must be submitted to the "
          "employee's manager at least 21 calendar days in advance. Requests of five "
          "days or fewer require seven days' notice."),
    ("h2", "3. Remote and Hybrid Work"),
    ("p", "Acme Robotics operates a hybrid model. Employees assigned to an office "
          "location are expected on site on Tuesday, Wednesday and Thursday. Monday "
          "and Friday may be worked remotely. Fully remote arrangements require "
          "written approval from a Vice President and are reviewed every 12 months."),
    ("p", "Employees working remotely must maintain a broadband connection of at "
          "least 50 Mbps downstream and must not access customer data from public "
          "wireless networks."),
    ("h2", "4. Travel and Expense Reimbursement"),
    ("p", "Employees are reimbursed for reasonable business travel. Air travel must "
          "be booked in economy class for flights under six hours. The daily meal "
          "allowance is 65 US dollars in domestic locations and 90 US dollars "
          "internationally. Receipts are required for any single expense above 25 "
          "dollars. Expense reports must be filed within 30 days of the trip's end; "
          "reports filed after 60 days will not be reimbursed."),
    ("p", "Personal vehicle mileage is reimbursed at the current IRS standard rate. "
          "Parking and tolls are reimbursable with receipts. Traffic fines, upgrades "
          "and in-flight entertainment are not reimbursable."),
    ("h2", "5. Code of Conduct"),
    ("p", "Employees must not accept gifts from suppliers valued above 100 dollars "
          "without disclosing them to the Compliance Office. Employees shall report "
          "suspected violations through the anonymous ethics line within five business "
          "days of becoming aware of them. Retaliation against a good-faith reporter "
          "is grounds for termination."),
    ("h2", "6. Equipment and Security"),
    ("p", "Each employee is issued a company laptop. Full-disk encryption and the "
          "managed endpoint agent must remain enabled at all times. Lost or stolen "
          "equipment must be reported to the Security Operations Center within 24 "
          "hours. Personal use of company equipment is permitted but must not "
          "interfere with work duties."),
]

# ---------------------------------------------------------------------------
# 2. Financial report (digital)
# ---------------------------------------------------------------------------

FINANCIALS = [
    ("h1", "Northwind Analytics, Inc."),
    ("h1", "Third Quarter Fiscal 2025 Financial Results"),
    ("h2", "Summary"),
    ("p", "Northwind Analytics reported total revenue of 148.2 million dollars for the "
          "third quarter of fiscal 2025, an increase of 27 percent year-over-year from "
          "116.7 million dollars in Q3 fiscal 2024. Subscription revenue was 131.4 "
          "million dollars, or 89 percent of total revenue."),
    ("h2", "Profitability"),
    ("p", "Gross margin for the quarter was 78.4 percent, compared with 74.9 percent in "
          "the prior-year quarter. Operating income was 12.6 million dollars, giving an "
          "operating margin of 8.5 percent. Net income was 9.1 million dollars, or 0.21 "
          "dollars per diluted share. Adjusted EBITDA was 24.3 million dollars."),
    ("h2", "Operating Expenses"),
    ("p", "Research and development expense was 41.0 million dollars, or 27.7 percent of "
          "revenue. Sales and marketing expense was 48.5 million dollars. General and "
          "administrative expense was 14.1 million dollars. Total operating expenses "
          "were 103.6 million dollars, up 19 percent year-over-year."),
    ("h2", "Balance Sheet and Cash Flow"),
    ("p", "Cash, cash equivalents and short-term investments totalled 312.8 million "
          "dollars as of 30 September 2025. Cash flow from operations was 28.9 million "
          "dollars for the quarter and free cash flow was 21.4 million dollars. The "
          "company has no outstanding long-term debt."),
    ("h2", "Customers"),
    ("p", "Northwind ended the quarter with 4,120 customers, up from 3,505 a year "
          "earlier. Customers with annual recurring revenue above 100,000 dollars grew "
          "to 612, an increase of 34 percent. Net revenue retention was 118 percent. "
          "The average contract value rose to 47,900 dollars."),
    ("h2", "Guidance"),
    ("p", "For the fourth quarter of fiscal 2025 the company expects revenue between "
          "155 million and 158 million dollars, and full-year revenue between 573 "
          "million and 576 million dollars. The company expects full-year operating "
          "margin of approximately 9 percent."),
    ("h2", "Risk Factors"),
    ("p", "Results may differ materially from this guidance because of competitive "
          "pressure in the analytics market, longer enterprise sales cycles, and "
          "foreign currency movement. Approximately 31 percent of revenue is billed "
          "outside the United States."),
]

# ---------------------------------------------------------------------------
# 3. Technical manual (rendered as images -> requires OCR)
# ---------------------------------------------------------------------------

MANUAL_PAGES = [
    [
        "ORBIT T9 SMART THERMOSTAT",
        "Installation and Operating Manual",
        "",
        "1. SPECIFICATIONS",
        "",
        "Operating voltage:      24 VAC (nominal), 20-30 VAC",
        "Current draw:           140 mA maximum",
        "Operating temperature:  0 to 45 degrees Celsius",
        "Humidity range:         5 to 90 percent, non-condensing",
        "Wireless:               802.11 b/g/n, 2.4 GHz only",
        "Display:                3.5 inch colour touchscreen",
        "Dimensions:             112 x 112 x 26 millimetres",
        "",
        "2. INSTALLATION",
        "",
        "Step 1. Switch off power to the heating and cooling system",
        "        at the breaker panel before removing the old",
        "        thermostat.",
        "Step 2. Photograph the existing wiring before disconnecting",
        "        any wire.",
        "Step 3. Mount the T9 base plate. The unit requires a common",
        "        wire, labelled C. If no C wire is present, install",
        "        the supplied power extender kit at the furnace",
        "        control board.",
        "Step 4. Restore power and follow the on-screen setup wizard.",
        "        Setup takes about ten minutes.",
    ],
    [
        "ORBIT T9 SMART THERMOSTAT - Page 2",
        "",
        "3. TROUBLESHOOTING",
        "",
        "Error code E1  No C wire detected. Install the power",
        "               extender kit or connect a common wire.",
        "Error code E2  Wi-Fi connection lost. Confirm the network",
        "               is 2.4 GHz. The T9 does not join 5 GHz",
        "               networks.",
        "Error code E4  Internal temperature sensor fault. Return",
        "               the unit for service.",
        "Error code E7  Furnace not responding. Check the 3 amp",
        "               fuse on the furnace control board.",
        "",
        "Blank screen:  Verify 24 VAC across the R and C terminals.",
        "               A reading below 20 VAC indicates a",
        "               transformer problem.",
        "",
        "4. MAINTENANCE",
        "",
        "Clean the touchscreen with a dry microfibre cloth. Do not",
        "use solvents. Replace the air filter every 90 days; the",
        "T9 displays a filter reminder based on run time.",
        "",
        "5. WARRANTY",
        "",
        "The Orbit T9 carries a limited warranty of 3 years from",
        "the date of purchase, covering defects in materials and",
        "workmanship. The warranty does not cover damage caused by",
        "improper installation or by voltage above 30 VAC.",
    ],
]


def _styles():
    base = getSampleStyleSheet()
    return {
        "h1": ParagraphStyle("h1", parent=base["Title"], fontSize=17, spaceAfter=14),
        "h2": ParagraphStyle("h2", parent=base["Heading2"], fontSize=12.5, spaceBefore=12,
                             spaceAfter=6),
        "p": ParagraphStyle("p", parent=base["BodyText"], fontSize=10.5, leading=15.5,
                            spaceAfter=8),
    }


def build_digital_pdf(blocks, path: Path, title: str) -> None:
    styles = _styles()
    doc = SimpleDocTemplate(
        str(path), pagesize=LETTER, title=title,
        leftMargin=0.9 * inch, rightMargin=0.9 * inch,
        topMargin=0.9 * inch, bottomMargin=0.9 * inch,
    )
    flow = [Paragraph(text, styles[kind]) for kind, text in blocks]
    doc.build(flow)


def _font(size: int):
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
        "C:/Windows/Fonts/consola.ttf",
        "/System/Library/Fonts/Menlo.ttc",
    ):
        if Path(candidate).exists():
            try:
                return ImageFont.truetype(candidate, size)
            except Exception:
                continue
    return ImageFont.load_default()


def build_scanned_pdf(pages, path: Path) -> None:
    """Render text to bitmaps so the PDF has no extractable text layer.

    Each page is a flate-compressed bitmap drawn onto a US Letter canvas, which
    is exactly what a scanner or a phone-camera "scan" produces.  pypdf will
    extract zero characters from it, which is what forces the OCR branch.
    """
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfgen import canvas as rl_canvas

    font = _font(26)
    width, height = LETTER
    c = rl_canvas.Canvas(str(path), pagesize=LETTER)
    for lines in pages:
        img = Image.new("RGB", (1700, 2200), "white")
        draw = ImageDraw.Draw(img)
        y = 110
        for line in lines:
            draw.text((120, y), line, fill=(15, 15, 15), font=font)
            y += 44
        # A faint scan artefact so the page looks like a real photocopy.
        draw.line([(0, 2160), (1700, 2168)], fill=(205, 205, 205), width=3)
        c.drawImage(ImageReader(img), 0, 0, width=width, height=height)
        c.showPage()
    c.save()


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    build_digital_pdf(HANDBOOK, OUT / "acme_employee_handbook.pdf",
                      "Acme Robotics Employee Handbook")
    build_digital_pdf(FINANCIALS, OUT / "northwind_q3_financials.pdf",
                      "Northwind Analytics Q3 FY2025 Results")
    build_scanned_pdf(MANUAL_PAGES, OUT / "orbit_t9_thermostat_manual.pdf")
    for p in sorted(OUT.glob("*.pdf")):
        print(f"  wrote {p.name}  ({p.stat().st_size / 1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
