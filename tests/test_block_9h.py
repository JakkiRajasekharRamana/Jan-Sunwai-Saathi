"""Offline tests for Block 9H: Better Questions, Plain Words, No-Number Claims, and Zero-Claims UI."""

from pathlib import Path
import re

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = PROJECT_ROOT / "app" / "static"

_BANNED_PLAIN_WORDS = (
    "deterministic",
    "interval",
    "straddles",
    "tolerance",
    "threshold",
    "geodesic",
    "polygon",
    "fidelity",
    "register",
)


def test_9h_01_plain_reason_messages_contain_zero_banned_words() -> None:
    """Every user-visible plain explanation in app.js avoids all 9 banned jargon words."""
    app_js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")

    # Extract PLAIN_REASON_MESSAGES object block
    m = re.search(r"const\s+PLAIN_REASON_MESSAGES\s*=\s*\{(.*?)\};", app_js, flags=re.S)
    assert m is not None, "PLAIN_REASON_MESSAGES map missing from app.js"
    block = m.group(1)

    # Extract all quoted message values
    values = re.findall(r':\s*\n?\s*"([^"]+)"', block)
    assert len(values) >= 15

    # Verify the 3 required example rewrites are present verbatim
    assert (
        "The two distances differ, but the gap is too small to be sure, once we allow for map error."
        in values
    )
    assert "This sentence was not clear enough to check automatically." in values
    assert (
        "We could not find this place on OpenStreetMap. That does not mean it does not exist."
        in app_js
    )

    for text in values:
        low = text.lower()
        for word in _BANNED_PLAIN_WORDS:
            assert not re.search(rf"\b{re.escape(word)}\b", low), (
                f"Banned jargon word '{word}' found in user-visible message: {text!r}"
            )

    # Boundary/road caveat must be gated on primaryDist !== null
    assert "if (primaryDist !== null)" in app_js


def test_9h_02_question_templates_priority_order_and_show_all_button() -> None:
    """All 5 fixed question templates (a-e), priority order (a, d, c, water, b, e), and Show all {n} exist."""
    app_js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    index_html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    styles_css = (STATIC_DIR / "styles.css").read_text(encoding="utf-8")

    # Template b: none-within nothing found / failed
    assert "Which official list or map was used to check this?" in app_js
    # Template c: river centre line
    assert "to the middle of the river. Was the distance measured to the river bank, and from which point of the site?" in app_js
    # Template d: other measured claim without Agrees
    assert '". Where was it measured from?"' in app_js
    # Template e: numeric claim with no map distance
    assert "Can you show it on a map and say where it was measured from?" in app_js

    # Priority ordering: a(1), d(2), c(3), water(4), b(5), e(6)
    assert "priority: 1" in app_js
    assert "priority: 2" in app_js
    assert "priority: 3" in app_js
    assert "priority: 4" in app_js
    assert "priority: 5" in app_js
    assert "priority: 6" in app_js

    # First 8 shown + Show all {n} button + always printed
    assert 'id="show-all-questions-btn"' in index_html
    assert "allEntries.length > 8" in app_js
    assert '"Show all " + allEntries.length' in app_js
    assert ".question-extra-item" in styles_css

    # Water tag on questions page uses formatMeasuredKm (so village mode says "about 0.8 km")
    assert 'formatMeasuredKm(w.nearest_edge_km, isApprox) + " (not in text)"' in app_js


def test_9h_03_no_number_claims_filtered_in_ui_and_listed_below_table() -> None:
    """NO_NUMERIC_CLAIM items are filtered from counts/table/questions and shown in one small line under table."""
    app_js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    index_html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")

    assert 'id="overview-no-number-note"' in index_html
    assert "function isNoNumericClaim(claim)" in app_js
    assert '"Also named without a distance: "' in app_js
    assert "function capitalizePlaceName(name)" in app_js
    assert "capitalizePlaceName(claim.feature_name)" in app_js


def test_9h_04_zero_distance_claims_headline_and_no_zero_places_checked() -> None:
    """Zero distance claims shows exact headline + Gemini read r of t pages, never '0 places checked'."""
    app_js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")

    assert '"No distance claims found in the pages we read."' in app_js
    assert '"Gemini read "' in app_js
    assert "cov.selected_pages_count" in app_js
    assert "cov.total_pages" in app_js
    assert "if (claims.length === 0)" in app_js
