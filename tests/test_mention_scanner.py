"""Offline tests for app.services.mention_scanner (Block 9B Part A)."""

from app.models.schemas import (
    ClaimCategory,
    DistanceOperator,
    EvidenceConfidence,
    Verdict,
    VerifiedClaim,
)
from app.services.mention_scanner import scan_other_mentions


def _claim(
    claim_id: str,
    feature_name: str,
    distance_km: float | None,
    *,
    category: ClaimCategory = ClaimCategory.TRANSPORT_INFRA,
    operator: DistanceOperator = DistanceOperator.EXACT,
    quote_verified: bool = True,
) -> VerifiedClaim:
    return VerifiedClaim(
        claim_id=claim_id,
        category=category,
        feature_name=feature_name,
        claimed_text_summary=f"{distance_km} km",
        operator=operator,
        claimed_distance_km=distance_km,
        gemini_reported_page=1,
        matched_pdf_page=1 if quote_verified else None,
        exact_quote=f"{feature_name} is {distance_km} km from the project site.",
        quote_verified=quote_verified,
        quote_match_method="exact" if quote_verified else "failed",
        verdict=Verdict.CANNOT_VERIFY,
        evidence_confidence=EvidenceConfidence.INSUFFICIENT_OR_UNCERTAIN,
        reason_code="DATUM_NOT_STATED",
        rule_applied="RULE_04",
        explanation="Test explanation.",
        measurement_method="Deferred",
    )


def test_required_four_sentences_rules() -> None:
    claims = [
        _claim("claim-1", "Waria Railway Station", 1.0),
        _claim("claim-2", "Durgapur Railway Station", 6.0),
        _claim("claim-3", "Damodar River", 5.0, category=ClaimCategory.WATER_BODY),
        _claim("claim-4", "NH-19", 2.0, category=ClaimCategory.TRANSPORT_INFRA),
    ]
    pages = {
        2: (
            "The nearest railway station Waria RS of Eastern Railway under Durgapur Railway Division "
            "is located at 1.5 Km (NNW) from the project site.\n\n"
            "Durgapur Railway Junction is 6 Km from the project site.\n\n"
            "The intake on Damodar River is located around 7 Km from the DTPS site.\n\n"
            "NH-19 is about located 500 m away from railway track"
        )
    }

    mentions = scan_other_mentions(claims, pages)

    # Only Waria (1.5 km vs 1.0 km) should be flagged; Durgapur Railway Division must NOT match Durgapur.
    assert len(mentions) == 1
    m = mentions[0]
    assert m["claim_id"] == "claim-1"
    assert m["distance_km"] == 1.5
    assert m["page"] == 2
    assert m["pages"] == [2]
    assert "Waria RS" in m["sentence"]
    assert m["rects"] == []


def test_groups_duplicate_distance_across_pages_and_supports_airport_and_barrage() -> None:
    claims = [
        _claim("claim-1", "Waria Railway Station", 1.0),
        _claim("claim-2", "Andal Airport", 15.0),
        _claim("claim-3", "Durgapur Barrage", 4.0, category=ClaimCategory.OTHER_GEOGRAPHIC),
    ]
    pages = {
        3: "Waria RS is located at 1.5 km from the site.",
        7: "Waria station is 1.5 km north of the project site.",
        8: "Andal Airport is situated 19 km from the project site.",
        9: "Durgapur Barrage is located 6.5 km from the project site.",
    }

    mentions = scan_other_mentions(claims, pages)
    by_claim = {m["claim_id"]: m for m in mentions}

    assert set(by_claim.keys()) == {"claim-1", "claim-2", "claim-3"}
    assert by_claim["claim-1"]["pages"] == [3, 7]
    assert by_claim["claim-1"]["distance_km"] == 1.5
    assert by_claim["claim-2"]["distance_km"] == 19.0
    assert by_claim["claim-3"]["distance_km"] == 6.5


def test_skips_banned_words_long_sentences_multi_distances_multi_places_and_ineligible_claims() -> None:
    claims = [
        _claim("claim-1", "Waria Railway Station", 1.0),
        _claim("claim-2", "Durgapur Railway Station", 6.0),
        _claim("claim-3", "Rampur Railway Station", 5.0, quote_verified=False),
        _claim("claim-4", "Kazipet Railway Station", 5.0, operator=DistanceOperator.RANGE),
        _claim("claim-5", "Beliatore Reserve Forest", 7.5, category=ClaimCategory.FOREST_PROTECTED_AREA),
    ]
    long_filler = "word " * 85  # > 400 chars
    pages = {
        2: (
            "Waria RS and Durgapur Station are 2 km and 8 km respectively from the site.\n\n"
            "Waria RS is within 3 km of the site.\n\n"
            "Waria RS is 2 km by road and 1.8 km aerial from the site.\n\n"
            "Waria RS and Durgapur Station are 3 km from the site.\n\n"
            f"{long_filler} Waria RS is 2.5 km from the site.\n\n"
            "Rampur Station is 9 km from the site.\n\n"
            "Kazipet Station is 9 km from the site.\n\n"
            "Beliatore Reserve Forest is 12 km from the site.\n\n"
            # Within threshold: |1.20 - 1.0| = 0.20 <= max(0.25, 0.10)
            "Waria RS is 1.2 km from the site."
        )
    }

    assert scan_other_mentions(claims, pages) == []
