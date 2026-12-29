"""Offline tests for Block 9I: Last Screen Fixes."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = PROJECT_ROOT / "app" / "static"


def test_9i_01_map_rendered_after_show_view_with_stroke_outline_and_area_avoidance() -> None:
    """Overview is shown before drawing map; white text outline and label placement live in mapview.css/mapview.js."""
    app_js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    mapview_js = (STATIC_DIR / "mapview.js").read_text(encoding="utf-8")
    mapview_css = (STATIC_DIR / "mapview.css").read_text(encoding="utf-8")

    show_pos = app_js.index('showView("overview");\n    renderOverviewScreen(data);')
    assert show_pos > 0
    assert "paint-order: stroke" in mapview_css
    assert "stroke-linejoin: round" in mapview_css
    assert "getBBox()" in mapview_js


def test_9i_02_none_within_none_found_wording_and_count_group() -> None:
    """NONE_WITHIN with successful empty lookup shows 'None found' and counts as 'not found on the map either.'"""
    app_js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")

    assert "function claimIsNoneWithinNoneFound(claim)" in app_js
    assert '"None found"' in app_js
    assert '" not found on the map either."' in app_js
    assert '" km, none found"' in app_js


def test_9i_03_phone_header_labels_start_page_order_and_singular_quote_traced() -> None:
    """Phone header uses Overview/Questions/New report; Hyderabad button first when both exist; '1 quote traced'; empty-claims & all-agree text."""
    index_html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    styles_css = (STATIC_DIR / "styles.css").read_text(encoding="utf-8")
    app_js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")

    # Phone header labels
    assert '<span class="lbl-phone">Questions</span>' in index_html
    assert '<span class="lbl-phone">New report</span>' in index_html
    assert ".lbl-phone" in styles_css and ".lbl-desktop" in styles_css

    # Start page dual/triple-recording ordering
    assert "function updateDemoButtonStyles(hasSelectedFile)" in app_js
    assert 'id="watch-hyderabad-btn"' in index_html
    assert index_html.index('id="watch-hyderabad-btn"') < index_html.index('id="watch-demo-btn"')

    # No claims found & all-agree questions wording + hide Questions button when 0 questions
    assert "function countAvailableQuestions()" in app_js
    assert "Try a report that gives distances to rivers, forests, schools or roads." in app_js
    assert "No questions. Every distance we checked agrees with the map." in app_js

    # Singular "1 quote traced"
    assert 'quotesVerifiedCount === 1 ? "quote traced" : "quotes traced"' in app_js
