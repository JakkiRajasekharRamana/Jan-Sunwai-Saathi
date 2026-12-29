"""Generate samples/synthetic_demo_report.pdf using PyMuPDF (offline, reproducible)."""

from pathlib import Path

import pymupdf

OUTPUT_PATH = Path(__file__).resolve().parent / "synthetic_demo_report.pdf"
BANNER_TEXT = "SYNTHETIC TEST DOCUMENT - NOT A REAL EIA REPORT"


def _add_page_banner(page: pymupdf.Page) -> float:
    rect = pymupdf.Rect(40, 32, page.rect.width - 40, 74)
    page.draw_rect(rect, color=(0.55, 0.12, 0.12), fill=(0.99, 0.94, 0.94), width=1.2)
    page.insert_textbox(
        pymupdf.Rect(48, 42, page.rect.width - 48, 70),
        BANNER_TEXT,
        fontsize=15,
        fontname="helv",
        color=(0.55, 0.12, 0.12),
        align=pymupdf.TEXT_ALIGN_CENTER,
    )
    return 96.0


def build_synthetic_demo_pdf(output_path: Path = OUTPUT_PATH) -> Path:
    """Create the two-page synthetic demo PDF with selectable text."""
    doc = pymupdf.open()

    # Page 1
    p1 = doc.new_page()
    y = _add_page_banner(p1)

    p1.insert_text(
        (50, y + 18),
        "Environmental Impact Assessment - Fictional Demo Project",
        fontsize=16,
        fontname="helv",
    )
    y += 42

    intro_paragraphs = [
        (
            "Notice: This is a completely fictional demonstration document created strictly to "
            "test automated geographical proximity verification. The project described here does "
            "not exist, and this document does not represent or reference any real company, "
            "consultant, government agency, or environmental clearance application."
        ),
        (
            "The Fictional Demo Project describes an illustrative small-scale industrial facility "
            "used to demonstrate how verbatim PDF quotes, explicit WGS84 site coordinates, and "
            "independent OpenStreetMap point features are compared to produce transparent, "
            "auditable verification results during public consultation."
        ),
    ]
    for para in intro_paragraphs:
        rect = pymupdf.Rect(50, y, p1.rect.width - 50, y + 84)
        p1.insert_textbox(rect, para, fontsize=11, fontname="helv")
        y += 88

    p1.insert_text((50, y + 12), "Project location", fontsize=14, fontname="helv")
    y += 28

    location_para = (
        "The project site is located at Latitude 23.519167 N and Longitude 87.265556 E "
        "(Datum: WGS84)."
    )
    p1.insert_textbox(
        pymupdf.Rect(50, y, p1.rect.width - 50, y + 60),
        location_para,
        fontsize=11,
        fontname="helv",
    )

    # Page 2
    p2 = doc.new_page()
    y2 = _add_page_banner(p2)

    p2.insert_text((50, y2 + 16), "Distances from the project site", fontsize=14, fontname="helv")
    y2 += 40

    distance_paragraphs = [
        "Durgapur Railway Station is located at an aerial distance of about 6 km from the project site.",
        "Waria Railway Station is located at an aerial distance of about 1 km from the project site.",
        "No National Park is located within 10 km of the project site.",
    ]
    for para in distance_paragraphs:
        p2.insert_textbox(
            pymupdf.Rect(50, y2, p2.rect.width - 50, y2 + 52),
            para,
            fontsize=11,
            fontname="helv",
        )
        y2 += 56

    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(output_path))
    doc.close()
    return output_path


if __name__ == "__main__":
    out = build_synthetic_demo_pdf()
    print(f"Generated {out}")
