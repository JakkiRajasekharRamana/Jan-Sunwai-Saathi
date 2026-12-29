"""End-to-end deterministic verification pipeline (Block 8 — P0.9).

Connects all seven Rev 7 services in strict order:
1. pdf_processor.extract_pdf_document
2. gemini_extractor.extract_claims_with_gemini
3. quote_verifier.verify_extraction_quotes
4. coordinate_parser.parse_project_location
5. geo_resolver.resolve_claims_features
6. distance_calculator.build_source_measurements
7. verdict_engine.evaluate_claim

Logs only request_id, counts, and durations. Never logs PDF text, quotes,
feature names, or secrets.
"""

import logging
import re
import time
from typing import Any, Callable, Optional

import httpx

from app.config import Settings, get_settings
from app.models.schemas import (
    AnalysisResponse,
    AnalysisSummary,
    ClaimCategory,
    DistanceOperator,
    LatLng,
    MapShapeItem,
    MapShapes,
    ProjectLocation,
    Verdict,
    VerifiedClaim,
)
from app.services.coordinate_parser import parse_project_location
from app.services.distance_calculator import (
    build_source_measurements,
    compute_wgs84_geodesic_km,
)
from app.services.gemini_extractor import extract_claims_with_gemini
from app.services.geo_resolver import (
    _phonetic_fold_tokens,
    normalize_highway_ref,
    resolve_claims_features,
    resolve_nearby_water,
    resolve_site_locality,
)
from app.services.mention_scanner import (
    find_conflicting_claim_pairs,
    scan_other_mentions,
)
from app.services.page_evidence import build_page_evidence, render_page_thumbnails
from app.services.pdf_processor import extract_pdf_document
from app.services.quote_verifier import (
    VerifiedClaimCandidate,
    canonicalize_text,
    verify_extraction_quotes,
)
from app.services.verdict_engine import evaluate_claim

logger = logging.getLogger(__name__)

_NO_CLAIMS_WARNING = (
    "No geographical proximity claims were found in the pages checked. "
    "Unselected pages were not inspected, so this does not mean the report contains none."
)

_INTAKE_QUOTE_RE = re.compile(r"\b(intake|pump\s*house)\b", re.IGNORECASE)
_RF_ABBREV_RE = re.compile(r"\br\.?\s*f\.?\b", re.IGNORECASE)
_REF_SHORT_LABELS = {
    "project_area": "project area",
    "project_boundary": "site boundary",
    "project_centroid": "site centre",
    "project_entrance_or_ref_point": "site entrance",
    "unspecified": "site",
}


def _place_merge_key(name: str) -> str:
    """Normalize place name for merging: safe spelling, 'RF' == 'Reserve Forest', highway refs."""
    hw = normalize_highway_ref(name)
    if hw:
        return f"hw:{hw}"
    base = canonicalize_text(name.split(",", 1)[0].strip())
    expanded = _RF_ABBREV_RE.sub("reserve forest", base)
    folded = " ".join(_phonetic_fold_tokens(expanded))
    return folded or base


def _quote_clarity_score(vc: VerifiedClaimCandidate) -> tuple[int, int, int]:
    ver_ok = 1 if vc.verification.quote_verified else 0
    q = vc.candidate.exact_quote or ""
    has_name = 1 if canonicalize_text(vc.candidate.feature_name).split()[0] in canonicalize_text(q) else 0
    return (ver_ok, has_name, min(len(q), 220))


def _merge_claims_by_place(
    claims: list[VerifiedClaimCandidate],
) -> tuple[list[VerifiedClaimCandidate], list[dict[str, Any]]]:
    """ADR-06/09 safety net + one-row-per-place merging.

    - Rewrites river-only intake/pump house claims to 'Intake on {name}'.
    - Merges claims with the same place (safe spelling, 'RF' = 'Reserve Forest'), operator,
      and distance: keeps the clearest quote and records other pages in `also_pages`.
    - When a place has two clearly different verified distances on different pages, merges
      them into ONE claim holding both distances.
    Returns (merged_claims, per_claim_merge_meta).
    """
    rewritten: list[VerifiedClaimCandidate] = []
    for vc in claims:
        cand = vc.candidate
        if vc.verification.quote_verified:
            m_intake = _INTAKE_QUOTE_RE.search(cand.exact_quote)
            if m_intake and not _INTAKE_QUOTE_RE.search(cand.feature_name):
                prefix = "Pump house" if "pump" in m_intake.group(1).lower() else "Intake"
                cand = cand.model_copy(update={"feature_name": f"{prefix} on {cand.feature_name}"})
                vc = VerifiedClaimCandidate(candidate=cand, verification=vc.verification)
        rewritten.append(vc)

    # Pass 1: merge identical (place_key, operator, claimed_distance_km, claimed_distance_max_km)
    grouped_same: list[tuple[VerifiedClaimCandidate, list[int]]] = []
    same_index: dict[tuple[str, str, Optional[float], Optional[float]], int] = {}

    for vc in rewritten:
        cand = vc.candidate
        pkey = _place_merge_key(cand.feature_name)
        page_num = (
            vc.verification.matched_pdf_page
            if vc.verification.matched_pdf_page is not None
            else cand.gemini_reported_page
        )
        d1 = round(cand.claimed_distance_km, 4) if cand.claimed_distance_km is not None else None
        d2 = round(cand.claimed_distance_max_km, 4) if cand.claimed_distance_max_km is not None else None
        skey = (pkey, cand.operator.value, d1, d2)

        if skey not in same_index:
            same_index[skey] = len(grouped_same)
            grouped_same.append((vc, [page_num]))
        else:
            pos = same_index[skey]
            existing_vc, pages_list = grouped_same[pos]
            if page_num not in pages_list:
                pages_list.append(page_num)
            if _quote_clarity_score(vc) > _quote_clarity_score(existing_vc):
                grouped_same[pos] = (vc, pages_list)

    # Pass 2: if the same place has two verified single-distance claims on different pages
    # with clearly different distances (> max(0.25, 10%)), merge into ONE claim holding both.
    final_vcs: list[VerifiedClaimCandidate] = []
    final_meta: list[dict[str, Any]] = []
    place_to_idx: dict[str, int] = {}

    for vc, pages_list in grouped_same:
        cand = vc.candidate
        pkey = _place_merge_key(cand.feature_name)
        my_page = (
            vc.verification.matched_pdf_page
            if vc.verification.matched_pdf_page is not None
            else cand.gemini_reported_page
        )
        also = sorted(p for p in pages_list if p != my_page)

        is_single_verified = (
            vc.verification.quote_verified
            and cand.claimed_distance_km is not None
            and cand.operator not in (DistanceOperator.RANGE, DistanceOperator.NONE_WITHIN)
        )

        if is_single_verified and pkey in place_to_idx:
            prev_idx = place_to_idx[pkey]
            prev_vc = final_vcs[prev_idx]
            prev_cand = prev_vc.candidate
            prev_page = (
                prev_vc.verification.matched_pdf_page
                if prev_vc.verification.matched_pdf_page is not None
                else prev_cand.gemini_reported_page
            )
            if (
                prev_vc.verification.quote_verified
                and prev_cand.claimed_distance_km is not None
                and prev_cand.operator not in (DistanceOperator.RANGE, DistanceOperator.NONE_WITHIN)
                and prev_page != my_page
                and final_meta[prev_idx].get("other_distance_km") is None
            ):
                threshold = max(
                    0.25,
                    0.10 * min(prev_cand.claimed_distance_km, cand.claimed_distance_km),
                )
                if abs(prev_cand.claimed_distance_km - cand.claimed_distance_km) > threshold:
                    final_meta[prev_idx]["other_distance_km"] = cand.claimed_distance_km
                    final_meta[prev_idx]["other_distance_page"] = my_page
                    final_meta[prev_idx]["other_distance_quote"] = cand.exact_quote
                    final_meta[prev_idx]["other_distance_reference"] = _REF_SHORT_LABELS.get(
                        cand.stated_measurement_reference.value, "site"
                    )
                    for p in also:
                        if p != prev_page and p not in final_meta[prev_idx]["also_pages"]:
                            final_meta[prev_idx]["also_pages"].append(p)
                    continue

        if is_single_verified and pkey not in place_to_idx:
            place_to_idx[pkey] = len(final_vcs)

        final_vcs.append(vc)
        final_meta.append(
            {
                "also_pages": also,
                "other_distance_km": None,
                "other_distance_page": None,
                "other_distance_quote": None,
                "other_distance_reference": None,
            }
        )

    return final_vcs, final_meta


def _simplify_polyline(line: list[LatLng], max_points: int = 150) -> list[LatLng]:
    """Deterministically thin a polyline to at most max_points while keeping endpoints."""
    if len(line) <= max_points:
        return line
    step = (len(line) - 1) / (max_points - 1)
    return [line[round(i * step)] for i in range(max_points)]


def _filter_lines_within_15km(site: LatLng, lines: list[list[LatLng]]) -> list[list[LatLng]]:
    kept: list[list[LatLng]] = []
    for line in lines:
        sub = [pt for pt in line if compute_wgs84_geodesic_km(site, pt) <= 15.0]
        if len(sub) >= 2:
            kept.append(_simplify_polyline(sub, 150))
    return kept


def _area_name_in_pages(area_name: str, pages: dict[int, str]) -> bool:
    """Return True if area_name appears in ANY page of the report (case-insensitive / phonetic)."""
    base = area_name.split(",", 1)[0].strip()
    if not base:
        return False
    canon_base = canonicalize_text(base)
    folded_base = " ".join(_phonetic_fold_tokens(base))
    for txt in pages.values():
        if not txt:
            continue
        canon_txt = canonicalize_text(txt)
        if canon_base and canon_base in canon_txt:
            return True
        if folded_base and folded_base in " ".join(_phonetic_fold_tokens(txt)):
            return True
    return False


def _build_map_shapes(
    project_location: ProjectLocation,
    final_claims: list[VerifiedClaim],
    resolutions: list[Any],
    water_shapes: list[dict[str, Any]],
) -> Optional[MapShapes]:
    """Build lightweight MapShapes (<= 150 pts/line, <= 15 km from site) for the inline SVG map."""
    if project_location.point is None or project_location.status not in (
        "exact_point",
        "approximate_locality",
    ):
        return None

    site = project_location.point
    is_approx = project_location.status == "approximate_locality"
    site_margin = project_location.precision_radius_km if is_approx else None
    site_label = (
        f"Middle of {project_location.locality_name}"
        if is_approx and project_location.locality_name
        else "Project site"
    )

    none_within_radius: Optional[float] = None
    omitted_beyond_15 = 0
    shapes: list[MapShapeItem] = []

    for claim, res in zip(final_claims, resolutions):
        if claim.operator == DistanceOperator.NONE_WITHIN and claim.claimed_distance_km is not None:
            if none_within_radius is None or claim.claimed_distance_km < none_within_radius:
                none_within_radius = claim.claimed_distance_km

        if not claim.measurements:
            continue

        # For NONE_WITHIN, include up to 3 found protected-area outlines
        if claim.operator == DistanceOperator.NONE_WITHIN:
            for m, cand in zip(claim.measurements[:3], res.candidates[:3]):
                d_val = m.geodesic_km if m.geodesic_km is not None else m.indicative_km
                if d_val is not None and d_val > 15.0:
                    omitted_beyond_15 += 1
                    continue
                lines = _filter_lines_within_15km(site, cand.geometry_coords)
                shapes.append(
                    MapShapeItem(
                        name=m.feature_matched_name,
                        kind="protected_area",
                        distance_km=round(d_val, 2) if d_val is not None else None,
                        nearest_point=m.feature_point,
                        lines=lines,
                        claim_id=claim.claim_id,
                    )
                )
            continue

        m0 = claim.measurements[0]
        d_val = m0.geodesic_km if m0.geodesic_km is not None else m0.indicative_km
        if d_val is None:
            continue
        if claim.reason_code == "CENTROID_APPROXIMATION_INSUFFICIENT":
            continue  # rough village centres stay in the list; on the map they crowd out the lakes
        if d_val > 15.0:
            omitted_beyond_15 += 1
            continue

        cand0 = res.candidates[0] if res.candidates else None
        lines = _filter_lines_within_15km(site, cand0.geometry_coords) if cand0 else []
        if m0.measured_to == "nearest road point":
            kind: Any = "road"
        elif m0.measured_to == "river centre line":
            kind = "river"
        elif m0.measured_to == "nearest edge":
            low_name = claim.feature_name.lower()
            if "airport" in low_name or "aerodrome" in low_name:
                kind = "airport"
            elif "barrage" in low_name:
                kind = "barrage"
            elif claim.category in (
                ClaimCategory.WILDLIFE_SANCTUARY,
                ClaimCategory.FOREST_PROTECTED_AREA,
            ):
                kind = "protected_area"
            else:
                kind = "water"
        else:
            kind = "place"

        shapes.append(
            MapShapeItem(
                name=claim.feature_name,
                kind=kind,
                distance_km=round(d_val, 2),
                nearest_point=m0.feature_point,
                lines=lines,
                claim_id=claim.claim_id,
            )
        )

    for ws in water_shapes:
        d_val = ws.get("distance_km")
        if isinstance(d_val, (int, float)) and d_val > 15.0:
            continue
        # The same lake is already drawn for a claim in the report
        if any(s.kind == "water" and s.distance_km == d_val for s in shapes):
            continue
        lines = _filter_lines_within_15km(site, ws.get("lines") or [])
        shapes.append(
            MapShapeItem(
                name=str(ws["name"]),
                kind="water",
                distance_km=float(d_val) if isinstance(d_val, (int, float)) else None,
                nearest_point=ws.get("nearest_point"),
                lines=lines,
                claim_id=None,
            )
        )

    return MapShapes(
        site_point=site,
        site_margin_km=site_margin,
        site_label=site_label,
        is_approximate_site=is_approx,
        none_within_radius_km=none_within_radius,
        omitted_beyond_15km_count=omitted_beyond_15,
        shapes=shapes,
    )


def analyze_pdf(
    pdf_bytes: bytes,
    filename: Optional[str],
    request_id: str,
    *,
    settings: Optional[Settings] = None,
    gemini_client: Optional[Any] = None,
    http_client: Optional[httpx.Client] = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    on_event: Optional[Callable[[dict[str, Any]], None]] = None,
) -> AnalysisResponse:
    """Run the full 7-stage EIA verification pipeline and return AnalysisResponse."""
    cfg = settings or get_settings()
    t_start = time.perf_counter()

    def _emit(event_name: str, **payload: Any) -> None:
        if on_event is not None:
            on_event({"event": event_name, **payload})

    # 1. PDF validation, 1-indexed extraction, and partial-coverage page selection
    progress_cb = (
        (
            lambda pages_read, total_pages: _emit(
                "page_progress",
                pages_read=pages_read,
                total_pages=total_pages,
            )
        )
        if on_event is not None
        else None
    )
    pdf_doc = extract_pdf_document(
        pdf_bytes,
        filename,
        settings=cfg,
        on_page_progress=progress_cb,
    )
    _emit(
        "pages_selected",
        total_pages=pdf_doc.coverage.total_pages,
        selected_pages=pdf_doc.coverage.selected_pages,
        filename=pdf_doc.filename,
    )

    if on_event is not None:
        thumbs = render_page_thumbnails(pdf_bytes, pdf_doc.coverage.selected_pages)
        _emit("thumbnails", thumbnails=thumbs)

    # 2. Gemini structured extraction (store=False enforced inside service)
    _emit(
        "gemini_started",
        page_count=pdf_doc.coverage.selected_pages_count,
        model=cfg.primary_gemini_model,
    )
    extraction_result = extract_claims_with_gemini(
        pdf_doc,
        settings=cfg,
        client=gemini_client,
        sleep_fn=sleep_fn,
    )
    _emit(
        "gemini_finished",
        claim_count=len(extraction_result.output.claims),
        latency_ms=sum(rec.latency_ms for rec in extraction_result.telemetry),
    )

    # 3. Deterministic Quote Gate + one-row-per-place merging (ADR-09)
    quote_gate = verify_extraction_quotes(extraction_result.output, pdf_doc)
    active_claims, merge_metas = _merge_claims_by_place(quote_gate.claims)
    _emit(
        "quotes_checked",
        verified=sum(1 for c in active_claims if c.verification.quote_verified),
        total=len(active_claims),
    )

    # 4. Deterministic coordinate, datum, and truncation-precision parsing
    project_location = parse_project_location(
        quote_gate.coordinate_candidates,
        pdf_doc.pages,
    )
    # ADR-08/09: ONLY when the report has no usable coordinates, try verified site_locality fallback
    if project_location.status == "uncertain" and quote_gate.site_locality is not None:
        approx_loc = resolve_site_locality(
            quote_gate.site_locality,
            http_client=http_client,
            sleep_fn=sleep_fn,
        )
        if approx_loc is not None:
            project_location = approx_loc

    # 5. Independent OpenStreetMap lookup (combines protected areas + 3 km water when both needed)
    prefetched_water: list[dict[str, Any]] = []
    has_none_within_protected = any(
        vc.candidate.operator == DistanceOperator.NONE_WITHIN for vc in active_claims
    )
    resolutions = resolve_claims_features(
        active_claims,
        project_location,
        http_client=http_client,
        sleep_fn=sleep_fn,
        water_elements_out=prefetched_water if has_none_within_protected else None,
    )
    if len(resolutions) != len(active_claims):
        raise RuntimeError(
            "Geo-resolver returned a different number of results than claims submitted."
        )

    # ADR-09: Run nearby lake lookup BEFORE emitting places_checked (reuses combined Overpass response!)
    has_image_pages = any("image" in w.lower() for w in pdf_doc.warnings)
    water_shapes: list[dict[str, Any]] = []
    nearby_water, nearby_water_error = resolve_nearby_water(
        project_location,
        pdf_doc.pages,
        has_image_pages=has_image_pages,
        http_client=http_client,
        prefetched_elements=prefetched_water if (has_none_within_protected and prefetched_water) else None,
        out_shapes=water_shapes,
    )

    _emit(
        "places_checked",
        found=sum(1 for r in resolutions if r.status == "found"),
        total=len(resolutions),
    )

    # 6 & 7. Direct Karney WGS84 geodesic measurements and conservative verdicts
    final_claims: list[VerifiedClaim] = []
    for idx, (verified_claim, resolution, m_meta) in enumerate(
        zip(active_claims, resolutions, merge_metas),
        start=1,
    ):
        claim_id = f"claim-{idx}"
        measurements = (
            build_source_measurements(project_location, resolution.candidates)
            if resolution.status == "found"
            else []
        )
        matched_page = verified_claim.verification.matched_pdf_page
        matched_page_text = (
            pdf_doc.pages.get(matched_page) if matched_page is not None else None
        )
        evaluated = evaluate_claim(
            claim_id,
            verified_claim,
            project_location,
            resolution,
            measurements,
            matched_page_text,
        )
        nw_mentioned: Optional[bool] = None
        if evaluated.operator == DistanceOperator.NONE_WITHIN and evaluated.measurements:
            nw_mentioned = _area_name_in_pages(
                evaluated.measurements[0].feature_matched_name,
                pdf_doc.pages,
            )
        evaluated = evaluated.model_copy(
            update={
                "also_pages": m_meta["also_pages"],
                "other_distance_km": m_meta["other_distance_km"],
                "other_distance_page": m_meta["other_distance_page"],
                "other_distance_quote": m_meta["other_distance_quote"],
                "other_distance_reference": m_meta["other_distance_reference"],
                "none_within_area_mentioned_in_report": nw_mentioned,
            }
        )
        final_claims.append(evaluated)

    # Build summary strictly from final claims (never drop unverified quotes)
    claims_extracted = len(final_claims)
    quotes_verified = sum(1 for c in final_claims if c.quote_verified)
    quotes_dropped = sum(1 for c in final_claims if not c.quote_verified)
    page_mismatches_count = sum(1 for c in final_claims if c.page_mismatch)
    consistent_count = sum(1 for c in final_claims if c.verdict == Verdict.CONSISTENT)
    inconsistent_count = sum(1 for c in final_claims if c.verdict == Verdict.INCONSISTENT)
    cannot_verify_count = sum(1 for c in final_claims if c.verdict == Verdict.CANNOT_VERIFY)

    summary = AnalysisSummary(
        filename=pdf_doc.filename,
        claims_extracted=claims_extracted,
        quotes_verified=quotes_verified,
        quotes_dropped=quotes_dropped,
        page_mismatches_count=page_mismatches_count,
        consistent_count=consistent_count,
        inconsistent_count=inconsistent_count,
        cannot_verify_count=cannot_verify_count,
    )

    warnings = list(pdf_doc.warnings)
    if claims_extracted == 0:
        warnings.append(_NO_CLAIMS_WARNING)

    duration_ms = int((time.perf_counter() - t_start) * 1000)
    logger.info(
        "Analysis pipeline completed",
        extra={
            "request_id": request_id,
            "total_pages": pdf_doc.coverage.total_pages,
            "selected_pages_count": pdf_doc.coverage.selected_pages_count,
            "claims_extracted": claims_extracted,
            "quotes_verified": quotes_verified,
            "quotes_dropped": quotes_dropped,
            "consistent_count": consistent_count,
            "inconsistent_count": inconsistent_count,
            "cannot_verify_count": cannot_verify_count,
            "gemini_calls_count": len(extraction_result.telemetry),
            "duration_ms": duration_ms,
        },
    )

    map_shapes = _build_map_shapes(
        project_location, final_claims, resolutions, water_shapes
    )

    response = AnalysisResponse(
        request_id=request_id,
        coverage=pdf_doc.coverage,
        summary=summary,
        project_location=project_location,
        claims=final_claims,
        gemini_calls=extraction_result.telemetry,
        warnings=warnings,
        nearby_water=nearby_water,
        nearby_water_error=nearby_water_error,
        map_shapes=map_shapes,
    )

    if on_event is not None:
        other_mentions = scan_other_mentions(final_claims, pdf_doc.pages)
        claim_pair_mentions = find_conflicting_claim_pairs(final_claims)
        seen_om = {(m["claim_id"], m["distance_km"], m["page"]) for m in other_mentions}
        for cm in claim_pair_mentions:
            k = (cm["claim_id"], cm["distance_km"], cm["page"])
            if k not in seen_om:
                seen_om.add(k)
                other_mentions.append(cm)
        # Include merged two-distance claims in other_mentions so evidence rendering highlights both pages
        for fc in final_claims:
            if fc.other_distance_km is not None and fc.other_distance_page is not None:
                k = (fc.claim_id, round(fc.other_distance_km, 4), fc.other_distance_page)
                if k not in seen_om:
                    seen_om.add(k)
                    other_mentions.append(
                        {
                            "claim_id": fc.claim_id,
                            "feature_name": fc.feature_name,
                            "distance_km": round(fc.other_distance_km, 4),
                            "sentence": fc.other_distance_quote or "",
                            "page": fc.other_distance_page,
                            "pages": [fc.other_distance_page],
                            "reference_point": fc.other_distance_reference or "site",
                            "rects": [],
                        }
                    )
        evidence = build_page_evidence(
            pdf_bytes,
            project_location=project_location,
            claims=final_claims,
            other_mentions=other_mentions,
        )
        _emit(
            "result",
            data=response.model_dump(),
            evidence=evidence,
            other_mentions=other_mentions,
        )

    return response
