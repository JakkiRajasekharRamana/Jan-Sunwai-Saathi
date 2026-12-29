/* Jan Sunwai Saathi — Paper, Ink & Two Pens Evidence Screen (Block 9B Part B)
 * Strictly XSS-safe: createElement / createElementNS + textContent only.
 */

(function () {
  "use strict";

  const SVG_NS = "http://www.w3.org/2000/svg";
  const RECORDED_RUN_URL = "/static/demo/recorded_run.ndjson";
  const HYDERABAD_RUN_URL = "/static/demo/recorded_hyderabad.ndjson";
  const KOKAPET_RUN_URL = "/static/demo/recorded_kokapet.ndjson";
  const SYNTHETIC_PDF_URL = "/static/samples/synthetic_demo_report.pdf";
  const RECORDED_TARGET_MS = 12000;

  const ERROR_MESSAGES = {
    INVALID_PDF:
      "The selected file is empty, damaged, or not a valid PDF document. Please choose a readable PDF file.",
    PAYLOAD_TOO_LARGE:
      "This PDF exceeds the maximum upload size allowed by the server. Please try a smaller PDF.",
    SCANNED_PDF_UNSUPPORTED:
      "This PDF appears to be scanned or image-only without an extractable text layer. Scanned PDFs are not supported.",
    REQUEST_VALIDATION_ERROR:
      "The upload request was not valid. Please choose a PDF file and try again.",
    RATE_LIMITED:
      "Too many reports checked from this connection. Please try again later, or watch a recorded check.",
    RATE_LIMIT_EXCEEDED:
      "Too many reports checked from this connection. Please try again later, or watch a recorded check.",
    GEMINI_API_UNAVAILABLE:
      "The Gemini extraction service is temporarily unavailable. No results were generated. Please try again shortly.",
    INTERNAL_SERVER_ERROR:
      "An unexpected server error occurred while processing the report. Please try again.",
  };

  const RETRYABLE_ERROR_CODES = new Set([
    "GEMINI_API_UNAVAILABLE",
    "INTERNAL_SERVER_ERROR",
    "RATE_LIMITED",
    "RATE_LIMIT_EXCEEDED",
  ]);

  const QUOTE_MATCH_LABELS = {
    exact: "Exact match",
    normalized: "Matched after spacing/hyphen normalisation",
    adjacent_page_normalized: "Matched on adjacent page",
    failed: "Not found in PDF",
  };

  const SOURCE_TIER_LABELS = {
    open_community: "Community-mapped (not official)",
    official: "Official government dataset",
  };

  const FIDELITY_LABELS = {
    exact_point_facility: "Exact point",
    authoritative_boundary: "Official boundary",
    line_feature: "Line feature (deferred)",
    approximate_polygon: "Approximate area (deferred)",
    centroid_only: "Centre point only (deferred)",
  };

  const CONFIDENCE_LABELS = {
    official_verified: "Official source verified",
    open_community_agreement: "OpenStreetMap agreement (community data)",
    insufficient_or_uncertain: "Insufficient or uncertain evidence",
  };

  const state = {
    maxUploadMb: 30,
    selectedFile: null,
    isRunning: false,
    lastErrorRetryable: false,
    timerInterval: null,
    startedAtMs: 0,

    // Recorded run state
    recordedEvents: null,
    recordedDateText: "",
    hyderabadEvents: null,
    hyderabadDateText: "",
    activeRecordedEvents: null,
    isPlayingRecording: false,
    recordingTimers: [],
    previewCycleTimer: null,
    previewBlobUrls: [],

    // Active run state
    runBlobUrls: [],
    thumbBlobByPage: {},
    evidenceBlobByPage: {},
    totalPages: 0,
    selectedPages: [],
    sheetNodes: [],
    analysisData: null,
    evidence: null,
    otherMentionsByClaim: {},
    orderedClaims: [],
    filteredClaims: [],
    activeFilter: "All",
    activeClaimIndex: 0,
    activeDisplayPage: null,
    activeDisplayRects: [],
    activeYellowBoxIdx: 0,
    findingAnimTimers: [],
    findingAnimSkipFn: null,
  };

  // DOM references
  const headerDocLabel = document.getElementById("header-doc-label");
  const headerRecordedBadge = document.getElementById("header-recorded-badge");
  const headerFunnel = document.getElementById("header-funnel");
  const headerOverviewBtn = document.getElementById("header-overview-btn");
  const headerQuestionsBtn = document.getElementById("header-questions-btn");
  const headerResetBtn = document.getElementById("header-reset-btn");

  const viewStart = document.getElementById("view-start");
  const viewReading = document.getElementById("view-reading");
  const viewOverview = document.getElementById("view-overview");
  const viewFinding = document.getElementById("results-section");
  const viewQuestions = document.getElementById("view-questions");

  // Overview view
  const overviewHeadlineEl = document.getElementById("overview-headline");
  const overviewCountsEl = document.getElementById("overview-counts");
  const overviewMapWrap = document.getElementById("overview-map-wrap");
  const overviewMapNote = document.getElementById("overview-map-note");
  const overviewMapReal = document.getElementById("overview-map-real");
  const overviewAsk = document.getElementById("overview-ask");
  const overviewAskText = document.getElementById("overview-ask-text");
  const overviewList = document.getElementById("overview-list");
  const overviewTableWrap = document.getElementById("overview-table-wrap");
  const overviewNoNumberNote = document.getElementById("overview-no-number-note");
  const lakeDetailPanel = document.getElementById("lake-detail-panel");
  const lakeDetailTitle = document.getElementById("lake-detail-title");
  const lakeDetailKind = document.getElementById("lake-detail-kind");
  const lakeDetailDist = document.getElementById("lake-detail-dist");
  const lakeDetailNote = document.getElementById("lake-detail-note");
  const lakeDetailGmapsRow = document.getElementById("lake-detail-gmaps-row");
  const lakeDetailGmapsLink = document.getElementById("lake-detail-gmaps-link");
  const lakeDetailQuestion = document.getElementById("lake-detail-question");
  const copyLakeQuestionBtn = document.getElementById("copy-lake-question-btn");
  const closeLakePanelBtn = document.getElementById("close-lake-panel-btn");

  // Start view
  const uploadForm = document.getElementById("upload-form");
  const watchDemoBtn = document.getElementById("watch-demo-btn");
  const watchHyderabadBtn = document.getElementById("watch-hyderabad-btn");
  const watchKokapetBtn = document.getElementById("watch-kokapet-btn");
  const dropZone = document.getElementById("drop-zone");
  const filePickerLabel = document.getElementById("file-picker-label");
  const fileInput = document.getElementById("pdf-file-input");
  const selectedFileName = document.getElementById("selected-file-name");
  const analyzeBtn = document.getElementById("analyze-btn");
  const maxUploadMbEl = document.getElementById("max-upload-mb");
  const liveTestBtn = document.getElementById("live-test-btn");
  const errorPanel = document.getElementById("error-panel");
  const errorTitleEl = document.getElementById("error-title");
  const errorMessageEl = document.getElementById("error-message");
  const errorRequestIdRow = document.getElementById("error-request-id-row");
  const errorRequestIdEl = document.getElementById("error-request-id");
  const retryBtn = document.getElementById("retry-btn");
  const startFallbackPaper = document.getElementById("start-fallback-paper");
  const startLivePreview = document.getElementById("start-live-preview");
  const startPreviewTag = document.getElementById("start-preview-tag");
  const startPreviewImg = document.getElementById("start-preview-img");
  const startPreviewHighlights = document.getElementById("start-preview-highlights");
  const startPreviewCaption = document.getElementById("start-preview-caption");

  // Reading view
  const sheetGrid = document.getElementById("sheet-grid");
  const readingHeadline = document.getElementById("reading-headline");
  const loadingStatusEl = document.getElementById("loading-status");
  const stepOpenEl = document.getElementById("step-open");
  const stepOpenVal = document.getElementById("step-open-val");
  const stepPickEl = document.getElementById("step-pick");
  const stepPickVal = document.getElementById("step-pick-val");
  const stepGeminiEl = document.getElementById("step-gemini");
  const elapsedTimeEl = document.getElementById("elapsed-time");
  const stepQuotesEl = document.getElementById("step-quotes");
  const stepQuotesVal = document.getElementById("step-quotes-val");
  const stepPlacesEl = document.getElementById("step-places");
  const stepPlacesVal = document.getElementById("step-places-val");
  const stepMeasureEl = document.getElementById("step-measure");
  const stepMeasureVal = document.getElementById("step-measure-val");
  const readingDemoControls = document.getElementById("reading-demo-controls");
  const readingRecordedNote = document.getElementById("reading-recorded-note");
  const skipToFindingsBtn = document.getElementById("skip-to-findings-btn");
  const readingCoverageFoot = document.getElementById("reading-coverage-foot");

  // Finding view
  const resultsHeadingEl = document.getElementById("results-heading");
  const claimsListEl = document.getElementById("claims-list");
  const findingPageCol = document.getElementById("finding-page-col");
  const findingPageTag = document.getElementById("finding-page-tag");
  const findingPageViewport = document.getElementById("finding-page-viewport");
  const findingPageFrame = document.getElementById("finding-page-frame");
  const findingPageImg = document.getElementById("finding-page-img");
  const findingHighlightLayer = document.getElementById("finding-highlight-layer");
  const findingPageFallback = document.getElementById("finding-page-fallback");
  const findingUnverifiedBanner = document.getElementById("finding-unverified-banner");
  const findingFallbackQuote = document.getElementById("finding-fallback-quote");

  const findingClaimIndex = document.getElementById("finding-claim-index");
  const findingCoverageMicro = document.getElementById("finding-coverage-micro");
  const findingHeadline = document.getElementById("finding-headline");
  const findingYellowBoxes = document.getElementById("finding-yellow-boxes");
  const findingBlueBox = document.getElementById("finding-blue-box");
  const findingBlueLabel = document.getElementById("finding-blue-label");
  const findingBlueValue = document.getElementById("finding-blue-value");
  const findingGmapsRow = document.getElementById("finding-gmaps-row");
  const findingGmapsLink = document.getElementById("finding-gmaps-link");
  const findingRulerWrap = document.getElementById("finding-ruler-wrap");
  const findingRulerSvg = document.getElementById("finding-ruler-svg");
  const prevClaimBtn = document.getElementById("prev-claim-btn");
  const nextClaimBtn = document.getElementById("next-claim-btn");
  const howCheckedBtn = document.getElementById("how-checked-btn");
  const emptyResetBtn = document.getElementById("empty-reset-btn");
  const findingVerdictLine = document.getElementById("finding-verdict-line");
  const findingReasonText = document.getElementById("finding-reason-text");
  const findingCaveatText = document.getElementById("finding-caveat-text");
  const findingQuestionBox = document.getElementById("finding-question-box");
  const findingQuestionText = document.getElementById("finding-question-text");
  const copyQuestionBtn = document.getElementById("copy-question-btn");
  const findingConnectorSvg = document.getElementById("finding-connector-svg");
  const howCheckedDrawer = document.getElementById("how-checked-drawer");
  const closeDrawerBtn = document.getElementById("close-drawer-btn");
  const howCheckedContent = document.getElementById("how-checked-content");

  // Questions view
  const questionsHeading = document.getElementById("questions-heading");
  const questionsDocMeta = document.getElementById("questions-doc-meta");
  const questionsList = document.getElementById("questions-list");
  const questionsMoreWrap = document.getElementById("questions-more-wrap");
  const showAllQuestionsBtn = document.getElementById("show-all-questions-btn");
  const questionsCoverageLine = document.getElementById("questions-coverage-line");
  const copyAllQuestionsBtn = document.getElementById("copy-all-questions-btn");
  const printQuestionsBtn = document.getElementById("print-questions-btn");
  const backToFindingsBtn = document.getElementById("back-to-findings-btn");

  // Helpers
  function clearChildren(node) {
    while (node.firstChild) {
      node.removeChild(node.firstChild);
    }
  }

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function svgEl(tag, attrs, text) {
    const node = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      Object.keys(attrs).forEach(function (k) {
        node.setAttribute(k, String(attrs[k]));
      });
    }
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function prefersReducedMotion() {
    return (
      typeof window.matchMedia === "function" &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches
    );
  }

  function isSafeOsmUrl(rawUrl) {
    if (typeof rawUrl !== "string" || !rawUrl.trim()) return false;
    try {
      const parsed = new URL(rawUrl);
      if (parsed.protocol !== "https:") return false;
      const host = parsed.hostname.toLowerCase();
      return host === "openstreetmap.org" || host.endsWith(".openstreetmap.org");
    } catch (_err) {
      return false;
    }
  }

  function base64ToBlobUrl(b64, bucket) {
    try {
      const bin = window.atob(b64);
      const bytes = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i += 1) {
        bytes[i] = bin.charCodeAt(i);
      }
      const blob = new Blob([bytes], { type: "image/jpeg" });
      const url = URL.createObjectURL(blob);
      bucket.push(url);
      return url;
    } catch (_err) {
      return null;
    }
  }

  function revokeBlobUrls(bucket) {
    while (bucket.length > 0) {
      const u = bucket.pop();
      try {
        URL.revokeObjectURL(u);
      } catch (_err) {
        // ignore
      }
    }
  }

  function formatKmNum(val) {
    if (typeof val !== "number" || Number.isNaN(val)) return "";
    return val % 1 === 0 ? String(val) : val.toFixed(2).replace(/0$/, "");
  }

  function formatClaimedDistPhrase(claim) {
    if (claim.claimed_distance_km === null || claim.claimed_distance_km === undefined) {
      return "";
    }
    const lo = formatKmNum(claim.claimed_distance_km);
    if (claim.operator === "approximate") return "about " + lo + " km";
    if (claim.operator === "within") return "within " + lo + " km";
    if (claim.operator === "beyond") return "more than " + lo + " km";
    if (claim.operator === "none_within") return "none within " + lo + " km";
    if (claim.operator === "range" && typeof claim.claimed_distance_max_km === "number") {
      return lo + " to " + formatKmNum(claim.claimed_distance_max_km) + " km";
    }
    return lo + " km";
  }

  const PLAIN_REASON_MESSAGES = {
    PRECISION_INTERVAL_STRADDLES_TOLERANCE:
      "The two distances differ, but the gap is too small to be sure, once we allow for map error.",
    TOO_CLOSE_TO_CALL:
      "The two distances differ, but the gap is too small to be sure, once we allow for map error.",
    CLAIM_NOT_SUPPORTED_BY_QUOTE:
      "This sentence was not clear enough to check automatically.",
    QUOTE_NOT_VERIFIED:
      "We could not find this exact quote in the PDF pages we checked.",
    PROJECT_LOCATION_UNCERTAIN:
      "We could not find clear site coordinates in the report.",
    POLYGON_OR_RANGE_GEOMETRY_DEFERRED:
      "The report gives a range or corner points instead of one site point, so we could not measure from it.",
    DATUM_NOT_STATED:
      "The report does not name its map system, so we could not check this distance.",
    NON_WGS84_DATUM_UNSUPPORTED:
      "The report uses an older map system that this tool does not convert.",
    OSM_UNAVAILABLE:
      "OpenStreetMap was busy, so we could not check this place right now.",
    FEATURE_TYPE_NOT_SUPPORTED:
      "This type of place is not checked automatically yet.",
    AMBIGUOUS_FEATURE_MATCH:
      "More than one place on the map matched this name, so we did not guess.",
    LINE_GEOMETRY_DEFERRED:
      "This place is mapped as a line, so we could not give a yes-or-no verdict.",
    POLYGON_GEOMETRY_DEFERRED:
      "This place is mapped as an area, so we could not give a yes-or-no verdict.",
    CENTROID_APPROXIMATION_INSUFFICIENT:
      "This place is mapped only as a rough centre point, so we could not give a yes-or-no verdict.",
    REFERENCE_POINT_COORDINATES_MISSING:
      "The report measured from a gate or reference point whose coordinates are not in the report.",
    BOUNDARY_GEOMETRY_DEFERRED:
      "The report measured from the site edge, whose exact outline is not in the report.",
    ROAD_DISTANCE_NOT_DIRECTLY_COMPARABLE:
      "The report gives a road distance. We only measure straight lines on the map.",
    SOURCES_DISAGREE:
      "Different map sources gave different distances for this place.",
    OPEN_SOURCE_DISAGREES_NO_OFFICIAL_SOURCE:
      "The map distance differs from the report. Because OpenStreetMap is community data, we mark this Cannot Verify rather than calling it wrong.",
  };

  function isNoNumericClaim(claim) {
    return (
      claim.reason_code === "NO_NUMERIC_CLAIM" ||
      (claim.claimed_distance_km === null && claim.operator !== "none_within")
    );
  }

  function capitalizePlaceName(name) {
    if (typeof name !== "string" || !name) return "";
    return name.charAt(0).toUpperCase() + name.slice(1);
  }

  function plainUserExplanation(claim) {
    const code = claim.reason_code || "";
    const raw = typeof claim.explanation === "string" ? claim.explanation : "";

    if (code === "FEATURE_NOT_FOUND") {
      if (raw.indexOf("The report puts this ") === 0) return raw;
      return "We could not find this place on OpenStreetMap. That does not mean it does not exist.";
    }
    if (code === "NEGATIVE_CLAIM_REQUIRES_COMPLETE_OFFICIAL_BOUNDARIES") {
      if (
        raw.indexOf("The report says there are none") === 0 ||
        raw.indexOf("OpenStreetMap shows none") === 0
      ) {
        return raw;
      }
      if (raw.toLowerCase().indexOf("lookup failed") !== -1) {
        return "OpenStreetMap was busy, so we could not check nearby protected areas right now.";
      }
      return "Checking a 'none within' claim needs an official government list. Community maps alone are not proof.";
    }
    if (Object.prototype.hasOwnProperty.call(PLAIN_REASON_MESSAGES, code)) {
      return PLAIN_REASON_MESSAGES[code];
    }
    return raw
      .replace(/\s*\(G[1-8]\)/g, "")
      .replace(/\b(?:deterministic|interval|straddles|tolerance|threshold|geodesic|polygon|fidelity|register)\b/gi, "map")
      .trim();
  }

  function formatMeasuredKm(val, isApproxSite) {
    if (typeof val !== "number" || Number.isNaN(val)) return "";
    if (isApproxSite) return "about " + val.toFixed(1) + " km";
    return val.toFixed(2) + " km";
  }

  function buildGoogleMapsUrl(pt) {
    if (!pt || typeof pt.lat !== "number" || typeof pt.lng !== "number") return null;
    return (
      "https://www.google.com/maps/search/?api=1&query=" +
      encodeURIComponent(pt.lat.toFixed(6) + "," + pt.lng.toFixed(6))
    );
  }

  function formatFileSize(bytes) {
    if (bytes < 102400) return Math.max(0.1, bytes / 1024).toFixed(1) + " KB";
    return (bytes / (1024 * 1024)).toFixed(2) + " MB";
  }

  function formatOptional(val, suffix) {
    if (val === null || val === undefined || val === "") return "not provided";
    return suffix ? String(val) + suffix : String(val);
  }

  function labelFor(map, raw) {
    if (raw === null || raw === undefined || raw === "") return "not provided";
    return Object.prototype.hasOwnProperty.call(map, raw) ? map[raw] : String(raw);
  }

  function countAvailableQuestions() {
    if (!state.analysisData) return 0;
    const data = state.analysisData;
    let total = 0;
    state.orderedClaims.forEach(function (c) {
      const others = state.otherMentionsByClaim[c.claim_id] || [];
      if (buildQuestionEntry(c, others, data.project_location)) total += 1;
    });
    (Array.isArray(data.nearby_water) ? data.nearby_water : []).forEach(function (w) {
      if (!w.mentioned && w.question) total += 1;
    });
    return total;
  }

  function showView(name) {
    viewStart.hidden = name !== "start";
    viewReading.hidden = name !== "reading";
    viewOverview.hidden = name !== "overview";
    viewFinding.hidden = name !== "finding";
    viewQuestions.hidden = name !== "questions";
    headerResetBtn.hidden = name === "start";
    headerOverviewBtn.hidden = name !== "finding" && name !== "questions";
    const showQ =
      (name === "overview" || name === "finding" || name === "questions") &&
      countAvailableQuestions() > 0;
    headerQuestionsBtn.hidden = !showQ;
  }

  function updateHeaderFunnel(items) {
    clearChildren(headerFunnel);
    if (!items || items.length === 0) {
      headerFunnel.hidden = true;
      return;
    }
    items.forEach(function (pair, idx) {
      if (idx > 0) {
        headerFunnel.appendChild(document.createTextNode("  →  "));
      }
      headerFunnel.appendChild(el("strong", "", String(pair[0])));
      headerFunnel.appendChild(document.createTextNode(" " + pair[1]));
    });
    headerFunnel.hidden = false;
  }

  // Timer (strictly outside aria-live / role="status")
  function formatElapsedShort(ms) {
    const secs = Math.max(0, Math.floor(ms / 1000));
    const m = Math.floor(secs / 60);
    const s = secs % 60;
    return m + ":" + (s < 10 ? "0" + s : String(s));
  }

  function startTimer() {
    stopTimer();
    state.startedAtMs = Date.now();
    elapsedTimeEl.textContent = "0:00";
    state.timerInterval = window.setInterval(function () {
      elapsedTimeEl.textContent = formatElapsedShort(Date.now() - state.startedAtMs);
    }, 1000);
  }

  function stopTimer() {
    if (state.timerInterval !== null) {
      window.clearInterval(state.timerInterval);
      state.timerInterval = null;
    }
  }

  function clearRecordingTimers() {
    state.recordingTimers.forEach(function (t) {
      window.clearTimeout(t);
    });
    state.recordingTimers = [];
  }

  function clearFindingTimers() {
    state.findingAnimTimers.forEach(function (t) {
      window.clearTimeout(t);
    });
    state.findingAnimTimers = [];
    state.findingAnimSkipFn = null;
  }

  function setStepState(activeStepId) {
    const order = ["step-open", "step-pick", "step-gemini", "step-quotes", "step-places", "step-measure"];
    const activeIdx = order.indexOf(activeStepId);
    order.forEach(function (id, idx) {
      const node = document.getElementById(id);
      if (!node) return;
      node.classList.toggle("is-done", idx < activeIdx);
      node.classList.toggle("is-active", idx === activeIdx);
    });
  }

  function buildSheetGrid(totalPages) {
    clearChildren(sheetGrid);
    state.sheetNodes = [];
    const n = Math.max(1, Math.min(600, totalPages));
    // Fit 1 : 1.3 paper sheets into the desk aspect ratio
    const deskW = sheetGrid.clientWidth || 900;
    const deskH = sheetGrid.clientHeight || 620;
    const deskRatio = Math.max(0.8, deskW / Math.max(1, deskH));
    const cols = Math.max(1, Math.ceil(Math.sqrt(n * deskRatio * 1.3)));
    sheetGrid.style.gridTemplateColumns = "repeat(" + cols + ", minmax(0, 1fr))";
    sheetGrid.style.gridTemplateRows = "";

    for (let p = 1; p <= n; p += 1) {
      const sheet = el("div", "page-sheet");
      sheet.setAttribute("data-page", String(p));
      sheetGrid.appendChild(sheet);
      state.sheetNodes.push(sheet);
    }
  }

  function formatShortDate(isoStr) {
    if (typeof isoStr !== "string" || !isoStr) return "recorded";
    const m = isoStr.match(/^(\d{4})-(\d{2})-(\d{2})/);
    if (!m) return isoStr.slice(0, 10);
    const months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
    const monIdx = parseInt(m[2], 10) - 1;
    const day = parseInt(m[3], 10);
    return day + " " + (months[monIdx] || m[2]) + " " + m[1];
  }

  function resetReadingView(filename) {
    revokeBlobUrls(state.runBlobUrls);
    state.thumbBlobByPage = {};
    state.evidenceBlobByPage = {};
    state.totalPages = 0;
    state.selectedPages = [];
    state.analysisData = null;
    state.evidence = null;
    state.otherMentionsByClaim = {};
    clearChildren(sheetGrid);
    state.sheetNodes = [];

    if (state.isPlayingRecording && state.recordedDateText) {
      headerDocLabel.hidden = true;
      headerRecordedBadge.textContent = "Recorded run, " + state.recordedDateText;
      headerRecordedBadge.hidden = false;
      readingRecordedNote.textContent =
        "Recorded run, " + state.recordedDateText + ". Waiting time shortened.";
      readingDemoControls.hidden = false;
    } else {
      headerDocLabel.hidden = false;
      headerDocLabel.textContent = filename || "Uploaded EIA report";
      headerRecordedBadge.hidden = true;
      readingDemoControls.hidden = true;
    }

    readingHeadline.textContent = "Opening the PDF.";
    loadingStatusEl.textContent = "Analysis started. Opening the PDF.";
    stepOpenVal.textContent = "";
    stepPickVal.textContent = "";
    stepQuotesVal.textContent = "";
    stepPlacesVal.textContent = "";
    stepMeasureVal.textContent = "";
    elapsedTimeEl.textContent = state.isPlayingRecording ? "" : "0:00";
    setStepState("step-open");
    updateHeaderFunnel([]);
    showView("reading");
    if (!state.isPlayingRecording) {
      startTimer();
    } else {
      stopTimer();
    }
  }

  // Handle a single NDJSON event (used identically by live stream AND recorded playback!)
  function handleStreamEvent(evt) {
    if (!evt || typeof evt !== "object") return;
    const type = evt.event;

    if (type === "ping" || type === "recording") {
      return;
    }

    if (type === "page_progress") {
      const total = evt.total_pages || 0;
      const read = evt.pages_read || 0;
      if (total > 0 && state.sheetNodes.length !== total) {
        state.totalPages = total;
        buildSheetGrid(total);
      }
      readingHeadline.textContent = "Opening page " + read + " of " + total;
      stepOpenVal.textContent = read + " / " + total;
      for (let i = 0; i < Math.min(read, state.sheetNodes.length); i += 1) {
        state.sheetNodes[i].classList.add("is-read");
      }
      return;
    }

    if (type === "pages_selected") {
      const total = evt.total_pages || 0;
      const sel = Array.isArray(evt.selected_pages) ? evt.selected_pages : [];
      state.totalPages = total;
      state.selectedPages = sel;
      if (evt.filename) headerDocLabel.textContent = evt.filename;
      if (total > 0 && state.sheetNodes.length !== total) {
        buildSheetGrid(total);
      }
      state.sheetNodes.forEach(function (node) {
        node.classList.add("is-read");
      });
      sel.forEach(function (p) {
        if (p >= 1 && p <= state.sheetNodes.length) {
          state.sheetNodes[p - 1].classList.add("is-selected");
        }
      });
      stepOpenVal.textContent = total + " pages";
      stepPickVal.textContent = sel.length + " pages";
      const unselected = Math.max(0, total - sel.length);
      readingCoverageFoot.textContent =
        "Yellow pages are the ones Gemini was sent. The other " +
        unselected +
        " were not read by Gemini.";
      updateHeaderFunnel([
        [total, "pages"],
        [sel.length, "read by Gemini"],
      ]);
      setStepState("step-pick");
      loadingStatusEl.textContent = "Selected " + sel.length + " of " + total + " pages.";
      return;
    }

    if (type === "thumbnails") {
      const thumbs = Array.isArray(evt.thumbnails) ? evt.thumbnails : [];
      thumbs.forEach(function (t) {
        if (!t || !t.jpeg_base64) return;
        const url = base64ToBlobUrl(t.jpeg_base64, state.runBlobUrls);
        if (!url) return;
        state.thumbBlobByPage[t.page] = url;
        if (t.page >= 1 && t.page <= state.sheetNodes.length) {
          const sheet = state.sheetNodes[t.page - 1];
          clearChildren(sheet);
          const img = el("img", "page-sheet-thumb");
          img.src = url;
          img.alt = "Page " + t.page;
          sheet.appendChild(img);
        }
      });
      return;
    }

    if (type === "gemini_started") {
      const count = evt.page_count || state.selectedPages.length;
      readingHeadline.textContent =
        "Gemini is reading " + count + " of " + state.totalPages + " pages.";
      setStepState("step-gemini");
      loadingStatusEl.textContent = readingHeadline.textContent;
      return;
    }

    if (type === "gemini_finished") {
      const count = evt.claim_count || 0;
      if (state.isPlayingRecording && typeof evt.latency_ms === "number") {
        elapsedTimeEl.textContent = formatElapsedShort(evt.latency_ms);
      }
      readingHeadline.textContent = "Matching " + count + " quotes to their pages.";
      setStepState("step-quotes");
      loadingStatusEl.textContent = readingHeadline.textContent;
      return;
    }

    if (type === "quotes_checked") {
      const verified = evt.verified || 0;
      const total = evt.total || 0;
      stepQuotesVal.textContent = verified + " of " + total;
      readingHeadline.textContent = "Finding places on the map.";
      setStepState("step-places");
      loadingStatusEl.textContent = readingHeadline.textContent;
      return;
    }

    if (type === "places_checked") {
      const found = evt.found || 0;
      const total = evt.total || 0;
      stepPlacesVal.textContent = found + " of " + total;
      setStepState("step-measure");
      loadingStatusEl.textContent = "Measuring distances.";
      return;
    }

    if (type === "result") {
      stopTimer();
      clearRecordingTimers();
      state.isRunning = false;
      enterFindingView(evt.data, evt.evidence || {}, evt.other_mentions || []);
      return;
    }

    if (type === "error") {
      stopTimer();
      clearRecordingTimers();
      state.isRunning = false;
      showError(evt.error_code || null, evt.message || "Analysis failed.", evt.request_id || null, false);
    }
  }

  // =========================================================
  // VIEW 3: FINDING VIEW LOGIC
  // =========================================================
  function getClaimMeasurementsWithDist(claim) {
    const ms = Array.isArray(claim.measurements) ? claim.measurements : [];
    return ms.filter(function (m) {
      return typeof m.geodesic_km === "number" || typeof m.indicative_km === "number";
    });
  }

  function _categoryPriority(cat) {
    if (cat === "water_body" || cat === "wildlife_sanctuary" || cat === "forest_protected_area") return 1;
    if (cat === "settlement" || cat === "school_institution") return 2;
    if (cat === "other_geographic") return 3;
    return 4;
  }

  function orderClaimsForFinding(claims, otherByClaim) {
    return claims
      .map(function (c, origIdx) {
        const hasTwo = Boolean(otherByClaim[c.claim_id] && otherByClaim[c.claim_id].length > 0);
        const group = hasTwo ? 0 : _categoryPriority(c.category);
        const hasDist = getClaimMeasurementsWithDist(c).length > 0 ? 0 : 1;
        const isCons = c.verdict === "Consistent" ? 0 : 1;
        return { claim: c, group: group, hasDist: hasDist, isCons: isCons, origIdx: origIdx };
      })
      .sort(function (a, b) {
        if (a.group !== b.group) return a.group - b.group;
        if (a.hasDist !== b.hasDist) return a.hasDist - b.hasDist;
        if (a.isCons !== b.isCons) return a.isCons - b.isCons;
        return a.origIdx - b.origIdx;
      })
      .map(function (entry) {
        return entry.claim;
      });
  }

  // Some PDFs give each line a box several lines tall, with the text in its middle: trim to one line
  function tidyLineRects(claimRects) {
    const keys = Object.keys(claimRects).filter(function (k) { return Array.isArray(claimRects[k]); });
    let pitch = null;
    keys.forEach(function (k) {
      claimRects[k].forEach(function (r, i, all) {
        const step = i > 0 ? r.y - all[i - 1].y : 0;
        if (step > 0.004 && (pitch === null || step < pitch)) pitch = step;
      });
    });
    if (pitch === null) return;
    keys.forEach(function (k) {
      claimRects[k] = claimRects[k].map(function (r) {
        return r.h > pitch * 1.3 ? Object.assign({}, r, { y: r.y + (r.h - pitch) / 2, h: pitch }) : r;
      });
    });
  }

  function enterFindingView(data, evidence, otherMentions) {
    state.analysisData = data;
    state.evidence = evidence || { pages: {}, claim_rects: {}, project_location_rects: [] };
    state.otherMentionsByClaim = {};
    (Array.isArray(otherMentions) ? otherMentions : []).forEach(function (m) {
      if (!state.otherMentionsByClaim[m.claim_id]) {
        state.otherMentionsByClaim[m.claim_id] = [];
      }
      state.otherMentionsByClaim[m.claim_id].push(m);
    });

    const claimRects = state.evidence.claim_rects || {};
    tidyLineRects(claimRects);

    // Convert evidence JPEGs to Blob URLs
    const evPages = (state.evidence && state.evidence.pages) || {};
    Object.keys(evPages).forEach(function (pKey) {
      const pObj = evPages[pKey];
      if (pObj && pObj.jpeg_base64 && !state.evidenceBlobByPage[pKey]) {
        const u = base64ToBlobUrl(pObj.jpeg_base64, state.runBlobUrls);
        if (u) state.evidenceBlobByPage[pKey] = u;
      }
    });

    const s = data.summary;
    const cov = data.coverage;
    const allClaims = Array.isArray(data.claims) ? data.claims : [];
    const distanceClaims = allClaims.filter(function (c) {
      return !isNoNumericClaim(c);
    });
    state.noNumberClaims = allClaims.filter(isNoNumericClaim);

    const quotesVerifiedCount = distanceClaims.filter(function (c) {
      return c.quote_verified;
    }).length;
    const measuredPlacesCount = distanceClaims.filter(function (c) {
      return getClaimMeasurementsWithDist(c).length > 0;
    }).length;
    headerDocLabel.textContent = s.filename;
    updateHeaderFunnel([
      [cov.total_pages, "pages"],
      [cov.selected_pages_count, "read by Gemini"],
      [distanceClaims.length, distanceClaims.length === 1 ? "claim" : "claims"],
      [quotesVerifiedCount, quotesVerifiedCount === 1 ? "quote traced" : "quotes traced"],
      [measuredPlacesCount, measuredPlacesCount === 1 ? "place measured" : "places measured"],
    ]);

    state.orderedClaims = orderClaimsForFinding(distanceClaims, state.otherMentionsByClaim);
    renderClaimsList();

    // Block 9I Item 1: Show overview BEFORE drawing SVG map so getBBox() measures real text widths!
    showView("overview");
    renderOverviewScreen(data);
    if (overviewHeadlineEl) {
      overviewHeadlineEl.focus({ preventScroll: true });
    }
  }

  // =========================================================
  // VIEW 2B: OVERVIEW (ADR-09: Headline + Inline SVG Map + Table)
  // =========================================================
  function claimHasTwoDistances(claim) {
    const others = state.otherMentionsByClaim[claim.claim_id] || [];
    return others.length > 0 || typeof claim.other_distance_km === "number";
  }

  function claimHasNoneWithinHit(claim) {
    if (claim.operator !== "none_within") return false;
    const ms = getClaimMeasurementsWithDist(claim);
    if (ms.length === 0) return false;
    if (typeof claim.claimed_distance_km !== "number") return true;
    const d = typeof ms[0].geodesic_km === "number" ? ms[0].geodesic_km : ms[0].indicative_km;
    return typeof d === "number" && d <= claim.claimed_distance_km;
  }

  function claimIsNoneWithinNoneFound(claim) {
    return (
      claim.operator === "none_within" &&
      getClaimMeasurementsWithDist(claim).length === 0 &&
      typeof claim.explanation === "string" &&
      claim.explanation.indexOf("OpenStreetMap shows none") === 0
    );
  }

  // How far apart the report and the map are, in plain numbers. This never changes the verdict.
  // "Close" uses the same allowance as the verdict rules: 0.5 km or 10% ("about": 1 km or 25%).
  function measuredGap(claim) {
    const m = getClaimMeasurementsWithDist(claim)[0];
    const said = claim.claimed_distance_km;
    const loc = state.analysisData && state.analysisData.project_location;
    if (
      !m || !said || typeof m.geodesic_km !== "number" ||
      (claim.operator !== "exact" && claim.operator !== "approximate") ||
      claim.distance_basis === "road" ||
      m.measured_to === "river centre line" ||
      (loc && loc.status === "approximate_locality")
    ) return null;
    const about = claim.operator === "approximate";
    const diff = m.geodesic_km - said;
    const gap = Math.abs(diff);
    return {
      gap: gap,
      close: gap <= Math.max(about ? 1 : 0.5, (about ? 0.25 : 0.1) * said),
      word: diff >= 0 ? "farther" : "nearer",
      margin: typeof m.d_max_km === "number" ? Math.max(0, m.d_max_km - m.geodesic_km) : null,
      km: m.geodesic_km,
      said: said,
    };
  }

  function isVillageCentre(claim) {
    const m = getClaimMeasurementsWithDist(claim)[0];
    return Boolean(m) && claim.reason_code === "CENTROID_APPROXIMATION_INSUFFICIENT";
  }

  function classifyOverviewGroup(claim) {
    if (claim.verdict === "Consistent") return "agree";
    if (claimHasTwoDistances(claim) || claimHasNoneWithinHit(claim)) return "explain";
    const g = measuredGap(claim);
    if (g) return g.close ? "close" : "differ";
    if (claim.reason_code === "OPEN_SOURCE_DISAGREES_NO_OFFICIAL_SOURCE") return "differ";
    if (claimIsNoneWithinNoneFound(claim)) {
      return "none_found";
    }
    if (getClaimMeasurementsWithDist(claim).length > 0) {
      return "measured_uncertain";
    }
    return "unmeasured";
  }

  function plainResultLabel(claim) {
    if (claim.verdict === "Consistent") return { text: "✓ Agrees", cls: "ov-result-agrees" };
    if (claimHasTwoDistances(claim)) return { text: "Two distances", cls: "ov-result-explain" };
    if (claimHasNoneWithinHit(claim)) return { text: "Map shows one", cls: "ov-result-explain" };
    const g = measuredGap(claim);
    if (g) {
      return g.close
        ? { text: g.gap < 0.005 ? "Same distance" : "Close, " + g.gap.toFixed(2) + " km apart", cls: "" }
        : { text: g.gap.toFixed(2) + " km " + g.word + " on the map", cls: "ov-result-explain" };
    }
    if (claim.reason_code === "OPEN_SOURCE_DISAGREES_NO_OFFICIAL_SOURCE") {
      return { text: "Map differs", cls: "ov-result-explain" };
    }
    if (claimIsNoneWithinNoneFound(claim)) {
      return { text: "None found", cls: "" };
    }
    const ms = getClaimMeasurementsWithDist(claim);
    if (
      claim.reason_code === "RIVER_BANK_NOT_MAPPED" ||
      ms.some(function (m) {
        return m.measured_to === "river centre line";
      })
    ) {
      return { text: "Measured to mid-river", cls: "" };
    }
    if (isVillageCentre(claim)) return { text: "To the village centre", cls: "" };
    if (claim.reason_code === "TOO_CLOSE_TO_CALL") return { text: "Right at the limit", cls: "" };
    if (ms.length > 0) {
      return { text: "Rough check", cls: "" };
    }
    return { text: "Not measured", cls: "" };
  }

  function explainGap(claim, g) {
    const margin = g.margin !== null ? " Our measurement can be off by up to " + g.margin.toFixed(2) + " km." : "";
    if (g.close) {
      return "The report and the map nearly match." + margin + " Strict verdict: Cannot Verify, because the match is not exact enough to certify.";
    }
    const beyond = g.margin !== null && g.gap > g.margin ? " The gap is bigger than that." : "";
    return "The report and the map do not match." + margin + beyond +
      " Strict verdict: Cannot Verify, because only an official source can show that a report is wrong.";
  }

  // Largest gap between a plain distance in the report and the map (a fifth or more, and over 0.5 km)
  // Hospitals, schools and shops often share a name with another branch, so they never make the headline.
  const HEADLINE_CATEGORIES = ["water_body", "wildlife_sanctuary", "forest_protected_area"];

  function findLargestGap(claims) {
    let best = null;
    claims.forEach(function (c) {
      if (HEADLINE_CATEGORIES.indexOf(c.category) === -1) return;
      const said = c.claimed_distance_km;
      const m = getClaimMeasurementsWithDist(c)[0];
      if (
        (c.operator !== "exact" && c.operator !== "approximate") ||
        c.verdict === "Consistent" || !said || !m ||
        typeof m.geodesic_km !== "number" || m.measured_to === "river centre line"
      ) return;
      const gap = Math.abs(m.geodesic_km - said);
      if (gap > 0.5 && gap / said >= 0.2 && (!best || gap / said > best.rel)) {
        best = { rel: gap / said, name: c.feature_name, said: said, km: m.geodesic_km };
      }
    });
    return best;
  }

  function renderOverviewScreen(data) {
    const claims = state.orderedClaims;
    const cov = data.coverage;
    const isApproxSite =
      data.project_location && data.project_location.status === "approximate_locality";
    const unmentionedWater = (Array.isArray(data.nearby_water) ? data.nearby_water : []).filter(
      function (w) {
        return !w.mentioned;
      }
    );

    // Block 9H/9I: No distance claims found (never show "0 places checked")
    if (claims.length === 0) {
      overviewHeadlineEl.textContent = "No distance claims found in the pages we read.";
      let sub =
        "Gemini read " +
        cov.selected_pages_count +
        " of " +
        cov.total_pages +
        " pages. Try a report that gives distances to rivers, forests, schools or roads.";
      if (unmentionedWater.length > 0) {
        sub +=
          " " +
          unmentionedWater.length +
          (unmentionedWater.length === 1
            ? " water body nearby is not mentioned."
            : " water bodies nearby are not mentioned.");
      }
      overviewCountsEl.textContent = sub;

      if (data.map_shapes && data.map_shapes.site_point) {
        viewOverview.classList.remove("is-no-map");
        overviewMapWrap.hidden = false;
        renderOverviewMap(data.map_shapes, data);
      } else {
        viewOverview.classList.add("is-no-map");
        overviewMapWrap.hidden = true;
      }

      if (unmentionedWater.length > 0) {
        overviewTableWrap.hidden = false;
        renderOverviewTable([], unmentionedWater, isApproxSite, data);
      } else {
        overviewTableWrap.hidden = true;
        clearChildren(overviewList);
      }
      return;
    }

    overviewTableWrap.hidden = false;

    // Headline priority: (a) none-within contradicted -> (b) two distances -> (c) counts
    const nwHit = claims.find(claimHasNoneWithinHit);
    const twoHit = claims.find(claimHasTwoDistances);
    if (nwHit) {
      const m0 = getClaimMeasurementsWithDist(nwHit)[0];
      const d = typeof m0.geodesic_km === "number" ? m0.geodesic_km : m0.indicative_km;
      overviewHeadlineEl.textContent =
        "The report says none within " +
        formatKmNum(nwHit.claimed_distance_km) +
        " km. The map shows " +
        m0.feature_matched_name +
        " about " +
        d.toFixed(1) +
        " km away.";
    } else if (twoHit) {
      overviewHeadlineEl.textContent =
        "The report gives two distances for " + twoHit.feature_name + ".";
    } else if (findLargestGap(claims) && !isApproxSite) {
      const gap = findLargestGap(claims);
      overviewHeadlineEl.textContent =
        "The report says " + gap.name + " is " + formatKmNum(gap.said) +
        " km away. The map shows " + gap.km.toFixed(2) + " km.";
    } else {
      overviewHeadlineEl.textContent =
        claims.length + (claims.length === 1 ? " place checked." : " places checked.");
    }

    // Mutually exclusive groups, leaving out zero groups (no percentage score!)
    let agreeCount = 0;
    let explainCount = 0;
    let closeCount = 0;
    let differCount = 0;
    let uncertainCount = 0;
    let noneFoundCount = 0;
    let unmeasuredCount = 0;
    claims.forEach(function (c) {
      const g = classifyOverviewGroup(c);
      if (g === "agree") agreeCount += 1;
      else if (g === "explain") explainCount += 1;
      else if (g === "close") closeCount += 1;
      else if (g === "differ") differCount += 1;
      else if (g === "measured_uncertain") uncertainCount += 1;
      else if (g === "none_found") noneFoundCount += 1;
      else unmeasuredCount += 1;
    });

    const countParts = [];
    if (agreeCount > 0) {
      countParts.push(
        agreeCount + (agreeCount === 1 ? " agrees with the map." : " agree with the map.")
      );
    }
    if (closeCount > 0) countParts.push(closeCount + " close to the map.");
    if (differCount > 0) {
      countParts.push(differCount + (differCount === 1 ? " differs from the map." : " differ from the map."));
    }
    if (explainCount > 0) {
      countParts.push(
        explainCount + (explainCount === 1 ? " needs an explanation." : " need an explanation.")
      );
    }
    if (uncertainCount > 0) {
      countParts.push(uncertainCount + (uncertainCount === 1 ? " rough check." : " rough checks."));
    }
    if (noneFoundCount > 0) {
      countParts.push(noneFoundCount + " not found on the map either.");
    }
    if (unmeasuredCount > 0) {
      countParts.push(unmeasuredCount + " could not be measured.");
    }
    if (unmentionedWater.length > 0) {
      countParts.push(
        unmentionedWater.length +
          (unmentionedWater.length === 1
            ? " water body nearby is not mentioned."
            : " water bodies nearby are not mentioned.")
      );
    }
    overviewCountsEl.textContent = countParts.join(" ");

    // Inline SVG map (or full-width table when map_shapes is missing on old recordings)
    if (data.map_shapes && data.map_shapes.site_point) {
      viewOverview.classList.remove("is-no-map");
      overviewMapWrap.hidden = false;
      renderOverviewMap(data.map_shapes, data);
    } else {
      viewOverview.classList.add("is-no-map");
      overviewMapWrap.hidden = true;
    }

    renderOverviewTable(claims, unmentionedWater, isApproxSite, data);
  }

  // What the report says (its own page, highlighted) next to what the map shows
  let slipEl = null;
  let slipDefault = null;

  function ensureSlip() {
    if (slipEl) return slipEl;
    slipEl = el("button", "ov-slip");
    slipEl.type = "button";
    const top = el("span", "ov-slip-top");
    top.appendChild(el("span", "scene-tag ov-slip-tag"));
    top.appendChild(el("span", "ov-slip-map"));
    slipEl.appendChild(top);
    slipEl.appendChild(el("span", "scene-crop ov-slip-crop"));
    slipEl.addEventListener("click", function () { if (slipEl.onOpen) slipEl.onOpen(); });
    overviewMapWrap.appendChild(slipEl);
    return slipEl;
  }

  function showSlip(info) {
    if (!info) return;
    const box = ensureSlip();
    const crop = box.querySelector(".ov-slip-crop");
    box.hidden = false;
    box.onOpen = info.open;
    box.querySelector(".ov-slip-tag").textContent = info.tag;
    box.querySelector(".ov-slip-map").textContent = info.map;
    const c = info.claim;
    const page = c ? String(c.matched_pdf_page || c.gemini_reported_page) : "";
    const pObj = c && state.evidence.pages ? state.evidence.pages[page] : null;
    const rects = c && state.evidence.claim_rects ? state.evidence.claim_rects[c.claim_id] || [] : [];
    if (pObj && state.evidenceBlobByPage[page] && rects.length) {
      crop.classList.remove("is-text");
      window.JSSMap.pageCrop(crop, pObj, state.evidenceBlobByPage[page], rects, c.exact_quote);
    } else {
      crop.classList.add("is-text");
      crop.textContent = c ? "\u201c" + c.exact_quote + "\u201d" : info.text;
    }
    overviewList.querySelectorAll(".ov-item").forEach(function (n) { n.classList.toggle("is-shown", n === info.row); });
    window.JSSMap.connect(overviewMapWrap, box, overviewMapReal, info.key);
  }

  function renderOverviewMap(ms, data, quiet) {
    const box = ensureSlip();
    box.hidden = false;
    const unmentioned = new Set((data.nearby_water || []).filter(function (w) { return !w.mentioned; }).map(function (w) { return w.name; }));
    const twoIds = new Set(state.orderedClaims.filter(claimHasTwoDistances).map(function (c) { return c.claim_id; }));
    window.JSSMap.renderMap(overviewMapReal, ms, {
      quiet: quiet,
      inset: window.innerWidth < 820
        ? { l: 14, r: 14, t: box.offsetHeight + 26, b: 34 }
        : { l: 26, r: 26, t: box.offsetHeight + 36, b: 40 },
      maxLabels: window.innerWidth < 820 ? 4 : 8,
      priority: function (sh) {
        if (sh.kind === "protected_area") return 0;
        if (sh.claim_id && twoIds.has(sh.claim_id)) return 1;
        return sh.kind === "water" && unmentioned.has(sh.name) ? 2 : 3;
      },
    });
    overviewMapNote.textContent =
      (ms.is_approximate_site && data.project_location.locality_name
        ? "Measured from the middle of " + data.project_location.locality_name + ". The report gives no coordinates. " : "") +
      (ms.omitted_beyond_15km_count > 0 ? ms.omitted_beyond_15km_count + (ms.omitted_beyond_15km_count === 1 ? " place" : " places") + " over 15 km away " + (ms.omitted_beyond_15km_count === 1 ? "is" : "are") + " not drawn." : "");
  }

  function highlightMapShape(shapeKey) {
    window.JSSMap.highlight(overviewMapReal, shapeKey);
  }

  function renderOverviewTable(claims, unmentionedLakes, isApproxSite, data) {
    clearChildren(overviewList);

    function bar(kind, label, width, value) {
      const row = el("span", "ov-bar is-" + kind);
      row.appendChild(el("span", "ov-bar-k", label));
      const track = el("span", "ov-bar-t");
      if (width > 0) {
        const fill = document.createElement("i");
        fill.style.width = Math.max(1.5, width).toFixed(1) + "%";
        track.appendChild(fill);
      }
      track.appendChild(el("span", "ov-bar-v", value));
      row.appendChild(track);
      return row;
    }
    function item(name, tag, cls, bars, key, onOpen, slip) {
      const b = el("button", "ov-item");
      b.type = "button";
      const top = el("span", "ov-item-top");
      top.appendChild(el("span", "ov-item-name", name));
      top.appendChild(el("span", "ov-tag " + cls, tag));
      b.appendChild(top);
      bars.forEach(function (x) { b.appendChild(x); });
      const info = Object.assign({ key: key, open: onOpen, row: b }, slip);
      if (!slipDefault) slipDefault = info;
      b.addEventListener("mouseenter", function () { highlightMapShape(key); showSlip(info); });
      b.addEventListener("mouseleave", function () { highlightMapShape(null); });
      b.addEventListener("focus", function () { highlightMapShape(key); showSlip(info); });
      b.addEventListener("blur", function () { highlightMapShape(null); });
      b.addEventListener("click", onOpen);
      return b;
    }

    slipDefault = null;
    const rest = [];
    const noneEither = [];
    // Biggest questions first; rough village distances last
    const groupOrder = ["explain", "differ", "close", "agree", "measured_uncertain", "none_found", "unmeasured"];
    claims.map(function (claim, idx) {
      return { claim: claim, idx: idx, rank: groupOrder.indexOf(classifyOverviewGroup(claim)) };
    }).sort(function (a, b) { return a.rank - b.rank || a.idx - b.idx; }).forEach(function (entry) {
      const claim = entry.claim, idx = entry.idx;
      const open = function () { selectFinding(idx); showView("finding"); };
      const m0 = getClaimMeasurementsWithDist(claim)[0];
      if (!m0) {
        (claimIsNoneWithinNoneFound(claim) ? noneEither : rest).push({ claim: claim, open: open });
        return;
      }
      const d = typeof m0.geodesic_km === "number" ? m0.geodesic_km : m0.indicative_km;
      const none = claim.operator === "none_within";
      const others = state.otherMentionsByClaim[claim.claim_id] || [];
      const second = typeof claim.other_distance_km === "number" ? claim.other_distance_km : others.length ? others[0].distance_km : null;
      const top = Math.max(d, claim.claimed_distance_km, second || 0);
      const W = none ? 46 : 58;
      const bars = [bar("report", "Report", (claim.claimed_distance_km / top) * W,
        none ? "none within " + formatKmNum(claim.claimed_distance_km) + " km" : formatClaimedDistPhrase(claim))];
      if (second !== null) bars.push(bar("report", "Report", (second / top) * W, formatKmNum(second) + " km"));
      bars.push(bar("map", "Map", (d / top) * W, (none ? m0.feature_matched_name + ", " : "") + formatMeasuredKm(d, isApproxSite)));
      const r = plainResultLabel(claim);
      overviewList.appendChild(item(capitalizePlaceName(claim.feature_name), r.text,
        claim.verdict === "Consistent" ? "is-agree" : r.cls ? "is-explain" : "is-plain", bars, claim.claim_id, open, {
          claim: claim,
          tag: "The report, page " + (claim.matched_pdf_page || claim.gemini_reported_page),
          map: "Map: " + (none ? m0.feature_matched_name + ", " : "") + formatMeasuredKm(d, isApproxSite),
        }));
    });
    if (unmentionedLakes.length) {
      overviewList.appendChild(el("p", "ov-group", "Nearby, but not found in the report"));
      const top = Math.max.apply(null, unmentionedLakes.map(function (w) { return w.nearest_edge_km; }));
      unmentionedLakes.forEach(function (w) {
        overviewList.appendChild(item(w.name, "Not mentioned", "is-explain",
          [bar("map", "Map", (w.nearest_edge_km / top) * 58, formatMeasuredKm(w.nearest_edge_km, isApproxSite))],
          "water:" + w.name, function () { openLakeDetailPanel(w, isApproxSite, data); }, {
            tag: "Not found in the report",
            map: "Map: " + w.name + ", " + formatMeasuredKm(w.nearest_edge_km, isApproxSite),
            text: "Our search did not find " + w.name + " anywhere in the report's text.",
          }));
      });
    }
    [[noneEither, "The map shows none either: "], [rest, "Could not be measured: "]].forEach(function (grp) {
      const rows = grp[0];
      if (!rows.length) return;
      const p = el("p", "ov-rest", grp[1]);
      rows.forEach(function (x, i) {
        const b = el("button", "", capitalizePlaceName(x.claim.feature_name));
        b.type = "button"; b.addEventListener("click", x.open);
        p.appendChild(b); p.appendChild(document.createTextNode(i < rows.length - 1 ? ", " : "."));
      });
      overviewList.appendChild(p);
    });
    if (slipDefault) showSlip(slipDefault);
    else if (slipEl) slipEl.hidden = true;
    const topGap = isApproxSite ? null : findLargestGap(claims);
    const q = claims.map(function (c) {
      const entry = buildQuestionEntry(c, state.otherMentionsByClaim[c.claim_id] || [], data.project_location);
      // Among equal questions, ask about the place in the headline first
      return entry && { text: entry.text, rank: entry.priority - (topGap && topGap.name === c.feature_name ? 0.5 : 0) };
    }).filter(Boolean).sort(function (a, b) { return a.rank - b.rank; })[0];
    overviewAsk.hidden = !q;
    if (q) overviewAskText.textContent = q.text;
    const noNum = state.noNumberClaims || [];
    overviewNoNumberNote.hidden = noNum.length === 0;
    overviewNoNumberNote.textContent = noNum.length ? "Also named without a distance: " + noNum.map(function (c) { return c.feature_name; }).join(", ") + "." : "";
  }

  function openLakeDetailPanel(w, isApproxSite, data) {
    lakeDetailTitle.textContent = w.name;
    lakeDetailKind.textContent =
      "Mapped " + (w.water_kind || "lake") + " edge (report says nothing)";
    lakeDetailDist.textContent = formatMeasuredKm(w.nearest_edge_km, isApproxSite);
    lakeDetailNote.textContent = w.note || "";
    lakeDetailQuestion.textContent = w.question || "";
    copyLakeQuestionBtn.textContent = "Copy";

    const shapeMatch =
      data &&
      data.map_shapes &&
      Array.isArray(data.map_shapes.shapes) &&
      data.map_shapes.shapes.find(function (s) {
        return s.kind === "water" && s.name === w.name && s.nearest_point;
      });
    const gUrl = shapeMatch ? buildGoogleMapsUrl(shapeMatch.nearest_point) : null;
    if (gUrl) {
      lakeDetailGmapsLink.href = gUrl;
      lakeDetailGmapsRow.hidden = false;
    } else {
      lakeDetailGmapsRow.hidden = true;
    }
    lakeDetailPanel.hidden = false;
    closeLakePanelBtn.focus();
  }

  function claimShortSubline(claim) {
    const isApproxSite =
      state.analysisData &&
      state.analysisData.project_location &&
      state.analysisData.project_location.status === "approximate_locality";
    const others = state.otherMentionsByClaim[claim.claim_id] || [];
    if (others.length > 0 && claim.claimed_distance_km !== null) {
      return formatClaimedDistPhrase(claim) + ", but also " + formatKmNum(others[0].distance_km) + " km";
    }
    const ms = getClaimMeasurementsWithDist(claim);
    if (ms.length > 0) {
      const m = ms[0];
      const isInd = typeof m.geodesic_km !== "number";
      const val = isInd ? m.indicative_km : m.geodesic_km;
      const prefix = claim.claimed_distance_km !== null ? formatClaimedDistPhrase(claim) + ", " : "";
      return prefix + "we found " + formatMeasuredKm(val, isApproxSite);
    }
    if (claim.operator === "none_within" && claim.claimed_distance_km !== null) {
      if (claimIsNoneWithinNoneFound(claim)) {
        return "none within " + formatKmNum(claim.claimed_distance_km) + " km, none found";
      }
      return "None within " + formatKmNum(claim.claimed_distance_km) + " km";
    }
    if (claim.claimed_distance_km !== null) {
      return formatClaimedDistPhrase(claim) + ", not measured";
    }
    return "Not measured";
  }

  function renderClaimsList() {
    state.filteredClaims = state.orderedClaims.slice();
    const total = state.filteredClaims.length;
    resultsHeadingEl.textContent =
      total + (total === 1 ? " claim found" : " claims found");

    const cov = state.analysisData && state.analysisData.coverage;
    if (cov) {
      findingCoverageMicro.textContent =
        cov.selected_pages_count +
        " of " +
        cov.total_pages +
        " pages read by Gemini. The two-distances check searched all pages.";
    }

    clearChildren(claimsListEl);
    if (state.filteredClaims.length === 0) {
      claimsListEl.appendChild(
        el("p", "claim-nav-sub", "No claims found in the pages checked.")
      );
      renderEmptyFinding();
      return;
    }

    state.filteredClaims.forEach(function (claim, idx) {
      const btn = el("button", "claim-nav-item");
      btn.type = "button";
      btn.setAttribute("role", "listitem");
      const nameRow = el("span", "claim-nav-row");
      nameRow.appendChild(el("span", "claim-nav-name", claim.feature_name));
      if (claim.verdict === "Consistent") {
        const chk = el("span", "claim-nav-check", "✓");
        chk.setAttribute("aria-label", "Consistent");
        nameRow.appendChild(chk);
      }
      btn.appendChild(nameRow);
      btn.appendChild(el("span", "claim-nav-sub tabular-num", claimShortSubline(claim)));
      btn.addEventListener("click", function () {
        selectFinding(idx);
      });
      claimsListEl.appendChild(btn);
    });

    selectFinding(0);
  }

  function renderEmptyFinding() {
    findingClaimIndex.textContent = "";
    clearChildren(findingHeadline);
    findingHeadline.textContent = "No proximity claims found in the pages checked.";
    clearChildren(findingYellowBoxes);
    findingBlueBox.hidden = true;
    findingRulerWrap.hidden = true;
    findingQuestionBox.hidden = true;
    prevClaimBtn.hidden = true;
    nextClaimBtn.hidden = true;
    howCheckedBtn.hidden = true;
    emptyResetBtn.hidden = false;
    findingPageCol.hidden = true;
    findingVerdictLine.textContent = "";
    findingReasonText.textContent =
      "Unselected pages were not inspected, so this does not mean the report contains none.";
    findingCaveatText.textContent = "";
    findingQuestionText.textContent = "";
    findingPageFrame.hidden = true;
    findingPageFallback.hidden = true;
    clearChildren(findingConnectorSvg);
  }

  function buildQuestionEntry(claim, others, loc) {
    // Consistent claims need no question; no-number claims are excluded
    if (claim.verdict === "Consistent" || isNoNumericClaim(claim)) return null;

    const place = claim.feature_name;
    const p = claim.matched_pdf_page || claim.gemini_reported_page;
    const isApprox = Boolean(loc && loc.status === "approximate_locality");
    const ms = getClaimMeasurementsWithDist(claim);
    const m0 = ms.length > 0 ? ms[0] : null;
    const dVal = m0
      ? typeof m0.geodesic_km === "number"
        ? m0.geodesic_km
        : m0.indicative_km
      : null;
    const pages = [];
    if (p) pages.push("p. " + p);

    // a1. Two distances
    if ((others.length > 0 || typeof claim.other_distance_km === "number") && claim.claimed_distance_km !== null) {
      const otherPage = others.length > 0 ? others[0].page : claim.other_distance_page;
      const otherDist = others.length > 0 ? others[0].distance_km : claim.other_distance_km;
      if (otherPage && otherPage !== p) pages.push("p. " + otherPage);
      return {
        priority: 1,
        pages: pages,
        text:
          "Page " +
          p +
          " says " +
          place +
          " is " +
          formatKmNum(claim.claimed_distance_km) +
          " km away. Page " +
          otherPage +
          " says " +
          formatKmNum(otherDist) +
          " km. Which is correct, and where was it measured from?",
      };
    }

    // a2. None-within with an area found
    if (claim.operator === "none_within" && claim.claimed_distance_km !== null && m0 && dVal !== null) {
      const fromWhere =
        isApprox && loc.locality_name ? loc.locality_name : "the site";
      const ending =
        claim.none_within_area_mentioned_in_report === false
          ? "Why is it not mentioned?"
          : "Can you explain the difference?";
      return {
        priority: 1,
        pages: pages,
        text:
          "Page " +
          p +
          " says there are no " +
          place.toLowerCase() +
          " within " +
          formatKmNum(claim.claimed_distance_km) +
          " km. " +
          m0.feature_matched_name +
          " is about " +
          dVal.toFixed(1) +
          " km from " +
          fromWhere +
          ". " +
          ending,
      };
    }

    // b. None-within, map lookup failed or nothing found
    if (claim.operator === "none_within" && claim.claimed_distance_km !== null) {
      return {
        priority: 5,
        pages: pages,
        text:
          "Page " +
          p +
          " says there is no " +
          place +
          " within " +
          formatKmNum(claim.claimed_distance_km) +
          " km. Which official list or map was used to check this?",
      };
    }

    const claimedPhrase = formatClaimedDistPhrase(claim);
    const dStr = dVal !== null ? formatMeasuredKm(dVal, isApprox) : "";

    // c. Measured to the river centre line
    if (
      m0 &&
      dVal !== null &&
      (claim.reason_code === "RIVER_BANK_NOT_MAPPED" || m0.measured_to === "river centre line")
    ) {
      return {
        priority: 3,
        pages: pages,
        text:
          "Page " +
          p +
          " says " +
          place +
          " is " +
          claimedPhrase +
          " away. The map shows " +
          dStr +
          " to the middle of the river. Was the distance measured to the river bank, and from which point of the site?",
      };
    }

    // d. Any other claim with a map distance (not Agrees)
    if (m0 && dVal !== null) {
      return {
        priority: 2,
        pages: pages,
        text:
          "Page " +
          p +
          " says " +
          place +
          " is " +
          claimedPhrase +
          " away. The map shows " +
          dStr +
          ". Where was it measured from?",
      };
    }

    // e. Claim with a number but no map distance
    if (claim.claimed_distance_km !== null) {
      return {
        priority: 6,
        pages: pages,
        text:
          "Page " +
          p +
          " says " +
          place +
          " is " +
          claimedPhrase +
          " away. Can you show it on a map and say where it was measured from?",
      };
    }

    return null;
  }

  function buildFixedQuestion(claim, others, loc) {
    const entry = buildQuestionEntry(claim, others, loc);
    return entry ? entry.text : "";
  }

  function buildFindingHeadline(claim, others, primaryDist, isApproxSite) {
    const place = claim.feature_name;
    if (claim.operator === "none_within" && claim.claimed_distance_km !== null) {
      const ms = getClaimMeasurementsWithDist(claim);
      if (ms.length > 0) {
        return (
          "The report says none within " +
          formatKmNum(claim.claimed_distance_km) +
          " km. The map shows " +
          ms[0].feature_matched_name +
          "."
        );
      }
      return (
        "The report says there is no " +
        place +
        " within " +
        formatKmNum(claim.claimed_distance_km) +
        " km."
      );
    }
    if (others.length > 0) {
      return "The report gives two distances for " + place + ".";
    }
    if (claim.verdict === "Consistent") {
      return "The report and the map agree on " + place + ".";
    }
    if (primaryDist !== null && claim.claimed_distance_km !== null) {
      return (
        place +
        ": report says " +
        formatClaimedDistPhrase(claim) +
        ", map shows " +
        formatMeasuredKm(primaryDist, isApproxSite) +
        "."
      );
    }
    if (claim.claimed_distance_km !== null) {
      return (
        "The report says " +
        place +
        " is " +
        formatClaimedDistPhrase(claim) +
        " away. We could not measure it."
      );
    }
    return "We found " + place + " in the report but could not measure it.";
  }

  function renderScaleRuler(reportVals, measuredKm, instant) {
    clearChildren(findingRulerSvg);
    let maxKm = measuredKm || 0;
    reportVals.forEach(function (v) {
      if (typeof v === "number" && v > maxKm) maxKm = v;
    });
    if (maxKm <= 0) {
      findingRulerWrap.hidden = true;
      return;
    }
    findingRulerWrap.hidden = false;

    // Pick round scale max
    const niceSteps = [0.5, 1, 2, 5, 10, 20, 25, 50];
    let step = 1;
    let scaleMax = 3;
    for (let i = 0; i < niceSteps.length; i += 1) {
      const s = niceSteps[i];
      const ticks = Math.ceil(maxKm / s);
      if (ticks <= 5) {
        step = s;
        scaleMax = Math.max(s * 2, ticks * s);
        break;
      }
      step = s;
      scaleMax = ticks * s;
    }

    const leftX = 16;
    const rightX = 344;
    const span = rightX - leftX;
    const barY = 36;

    // Base grey track
    findingRulerSvg.appendChild(
      svgEl("line", { x1: leftX, y1: barY, x2: rightX, y2: barY, stroke: "#c5cbc9", "stroke-width": "5" })
    );

    // Round tick marks
    const tickCount = Math.round(scaleMax / step);
    for (let i = 0; i <= tickCount; i += 1) {
      const km = i * step;
      const x = leftX + (km / scaleMax) * span;
      findingRulerSvg.appendChild(
        svgEl("line", { x1: x.toFixed(1), y1: barY - 6, x2: x.toFixed(1), y2: barY + 6, stroke: "#14181b", "stroke-width": "1.5" })
      );
      findingRulerSvg.appendChild(
        svgEl(
          "text",
          {
            x: x.toFixed(1),
            y: barY + 21,
            "text-anchor": i === 0 ? "start" : i === tickCount ? "end" : "middle",
            fill: "#14181b",
            "font-size": "11",
            "font-weight": "700",
          },
          i === 0 ? "Site" : formatKmNum(km) + " km"
        )
      );
    }

    // Blue measured bar & circle marker
    let blueLine = null;
    if (typeof measuredKm === "number") {
      const mx = leftX + Math.min(1, measuredKm / scaleMax) * span;
      const len = Math.max(1, mx - leftX);
      blueLine = svgEl("line", {
        x1: leftX,
        y1: barY,
        x2: mx.toFixed(1),
        y2: barY,
        stroke: "#1b41c4",
        "stroke-width": "5",
      });
      if (!instant && !prefersReducedMotion()) {
        blueLine.setAttribute("stroke-dasharray", len.toFixed(1));
        blueLine.setAttribute("stroke-dashoffset", len.toFixed(1));
      }
      findingRulerSvg.appendChild(blueLine);
      findingRulerSvg.appendChild(
        svgEl("circle", { cx: mx.toFixed(1), cy: barY, r: "5.5", fill: "#1b41c4" })
      );
    }

    // Yellow square pegs for report distances
    reportVals.forEach(function (rv) {
      if (typeof rv !== "number") return;
      const rx = leftX + Math.min(1, rv / scaleMax) * span;
      findingRulerSvg.appendChild(
        svgEl("rect", {
          x: (rx - 4.5).toFixed(1),
          y: (barY - 21).toFixed(1),
          width: "9",
          height: "15",
          fill: "#ffe14a",
          stroke: "#14181b",
          "stroke-width": "1.5",
        })
      );
    });

    return blueLine;
  }

  function renderPageAndHighlights(pageNum, rects, claim, animateSweep) {
    state.activeDisplayPage = pageNum;
    state.activeDisplayRects = Array.isArray(rects) ? rects : [];
    const total = state.analysisData ? state.analysisData.coverage.total_pages : 0;
    findingPageTag.textContent = pageNum ? "PDF page " + pageNum + " of " + total : "PDF page not verified";

    const imgUrl = pageNum ? state.evidenceBlobByPage[String(pageNum)] : null;
    clearChildren(findingHighlightLayer);

    if (!claim.quote_verified) {
      findingPageFrame.hidden = true;
      findingPageFallback.hidden = false;
      findingUnverifiedBanner.hidden = false;
      clearChildren(findingFallbackQuote);
      findingFallbackQuote.appendChild(el("blockquote", "quote-block", claim.exact_quote));
      clearChildren(findingConnectorSvg);
      return;
    }

    if (!imgUrl) {
      findingPageFrame.hidden = true;
      findingPageFallback.hidden = false;
      findingUnverifiedBanner.hidden = true;
      clearChildren(findingFallbackQuote);
      const bq = el("blockquote", "quote-block");
      bq.appendChild(el("mark", "", claim.exact_quote));
      findingFallbackQuote.appendChild(bq);
      clearChildren(findingConnectorSvg);
      return;
    }

    findingPageFallback.hidden = true;
    findingPageFrame.hidden = false;

    if (animateSweep && !prefersReducedMotion()) {
      findingPageFrame.classList.remove("is-sliding");
      void findingPageFrame.offsetWidth;
      findingPageFrame.classList.add("is-sliding");
    }

    findingPageImg.src = imgUrl;

    state.activeDisplayRects.forEach(function (r, idx) {
      const box = el("div", "pdf-highlight-rect");
      box.style.left = (r.x * 100).toFixed(4) + "%";
      box.style.top = (r.y * 100).toFixed(4) + "%";
      box.style.width = (r.w * 100).toFixed(4) + "%";
      box.style.height = (r.h * 100).toFixed(4) + "%";
      if (animateSweep && !prefersReducedMotion()) {
        box.classList.add("is-sweeping");
        box.style.animationDelay = idx * 140 + "ms";
      }
      findingHighlightLayer.appendChild(box);
    });

    // Draw short yellow margin bar beside the highlighted lines so the ink connector never crosses text
    if (state.activeDisplayRects.length > 0) {
      let minY = 1;
      let maxY = 0;
      state.activeDisplayRects.forEach(function (r) {
        if (r.y < minY) minY = r.y;
        if (r.y + r.h > maxY) maxY = r.y + r.h;
      });
      const bar = el("div", "pdf-margin-bar");
      bar.style.top = (minY * 100).toFixed(4) + "%";
      bar.style.height = (Math.max(0.012, maxY - minY) * 100).toFixed(4) + "%";
      findingHighlightLayer.appendChild(bar);
    }

    // Scroll PDF viewport to centre the first highlight box (both axes on phones)
    function scrollToHighlight() {
      if (state.activeDisplayRects.length === 0) return;
      const firstRect = state.activeDisplayRects[0];
      const frameH = findingPageFrame.offsetHeight || 600;
      const frameW = findingPageFrame.offsetWidth || 400;
      const targetY = Math.max(0, firstRect.y * frameH - findingPageViewport.clientHeight * 0.35);
      const targetX =
        window.innerWidth <= 820
          ? Math.max(0, firstRect.x * frameW - findingPageViewport.clientWidth * 0.15)
          : 0;
      findingPageViewport.scrollTo({
        top: targetY,
        left: targetX,
        behavior: prefersReducedMotion() ? "auto" : "smooth",
      });
    }

    if (findingPageImg.complete) {
      scrollToHighlight();
    } else {
      findingPageImg.onload = function () {
        scrollToHighlight();
        drawInkConnector(true);
      };
    }
  }

  // Orthogonal 2px ink line from the right-margin yellow bar -> gutter -> active yellow box (never crosses text!)
  function drawInkConnector(instant) {
    clearChildren(findingConnectorSvg);
    if (window.innerWidth <= 820) return;
    if (findingPageFrame.hidden || state.activeDisplayRects.length === 0) return;

    const activeYellow = findingYellowBoxes.querySelector(".yellow-dist-box.is-active-box");
    if (!activeYellow) return;

    const containerRect = viewFinding.getBoundingClientRect();
    const frameRect = findingPageFrame.getBoundingClientRect();
    const panelRect = document.getElementById("finding-panel").getBoundingClientRect();
    const boxRect = activeYellow.getBoundingClientRect();

    if (frameRect.width <= 0 || frameRect.height <= 0 || boxRect.width <= 0) return;

    // Compute from final fractional highlight positions, never from animated scaleX rects
    let minY = 1;
    let maxY = 0;
    state.activeDisplayRects.forEach(function (r) {
      if (r.y < minY) minY = r.y;
      if (r.y + r.h > maxY) maxY = r.y + r.h;
    });
    const midYFrac = (minY + maxY) / 2;

    const startX = frameRect.right - containerRect.left - 2;
    const startY = frameRect.top + midYFrac * frameRect.height - containerRect.top;
    // Route strictly inside the right margin gutter before the finding panel border
    const gutterX = Math.max(startX + 10, panelRect.left - containerRect.left - 14);
    const targetX = boxRect.left + boxRect.width / 2 - containerRect.left;
    const targetY = boxRect.bottom - containerRect.top;
    const elbowY = boxRect.bottom - containerRect.top + 8;

    const d =
      "M " +
      startX.toFixed(1) +
      " " +
      startY.toFixed(1) +
      " L " +
      gutterX.toFixed(1) +
      " " +
      startY.toFixed(1) +
      " L " +
      gutterX.toFixed(1) +
      " " +
      elbowY.toFixed(1) +
      " L " +
      targetX.toFixed(1) +
      " " +
      elbowY.toFixed(1) +
      " L " +
      targetX.toFixed(1) +
      " " +
      targetY.toFixed(1);

    const path = svgEl("path", {
      d: d,
      fill: "none",
      stroke: "#14181b",
      "stroke-width": "1.8",
    });
    findingConnectorSvg.appendChild(path);

    if (!instant && !prefersReducedMotion() && typeof path.getTotalLength === "function") {
      const totalLen = path.getTotalLength();
      path.setAttribute("stroke-dasharray", totalLen.toFixed(1));
      path.setAttribute("stroke-dashoffset", totalLen.toFixed(1));
      void path.getBoundingClientRect();
      path.style.transition = "stroke-dashoffset 0.45s ease-out";
      path.setAttribute("stroke-dashoffset", "0");
    }
  }

  function animateBlueCount(targetKm, durationMs) {
    const endText = targetKm.toFixed(2) + " km";
    if (prefersReducedMotion() || typeof window.requestAnimationFrame !== "function") {
      findingBlueValue.textContent = endText;
      return;
    }
    const startMs = window.performance ? window.performance.now() : Date.now();
    function tick(now) {
      const t = Math.min(1, (now - startMs) / durationMs);
      const eased = 1 - Math.pow(1 - t, 3);
      findingBlueValue.textContent = (targetKm * eased).toFixed(2) + " km";
      if (t < 1) window.requestAnimationFrame(tick);
      else findingBlueValue.textContent = endText;
    }
    window.requestAnimationFrame(tick);
  }

  function selectFinding(idx) {
    clearFindingTimers();
    if (idx < 0 || idx >= state.filteredClaims.length) return;
    state.activeClaimIndex = idx;

    // Highlight active claim in left list
    claimsListEl.querySelectorAll(".claim-nav-item").forEach(function (node, i) {
      node.classList.toggle("is-active", i === idx);
    });

    const claim = state.filteredClaims[idx];
    const data = state.analysisData;
    const cov = data.coverage;
    const others = state.otherMentionsByClaim[claim.claim_id] || [];
    const msWithDist = getClaimMeasurementsWithDist(claim);
    const primaryM = msWithDist.length > 0 ? msWithDist[0] : null;
    const isIndicative = primaryM !== null && typeof primaryM.geodesic_km !== "number";
    const primaryDist = primaryM ? (isIndicative ? primaryM.indicative_km : primaryM.geodesic_km) : null;

    findingPageCol.hidden = false;
    findingQuestionBox.hidden = false;
    prevClaimBtn.hidden = false;
    nextClaimBtn.hidden = false;
    howCheckedBtn.hidden = false;
    emptyResetBtn.hidden = true;

    findingClaimIndex.textContent = "Claim " + (idx + 1) + " of " + state.filteredClaims.length;

    const isApproxSite =
      data.project_location && data.project_location.status === "approximate_locality";

    clearChildren(findingHeadline);
    findingHeadline.appendChild(
      document.createTextNode(buildFindingHeadline(claim, others, primaryDist, isApproxSite))
    );
    if (claim.verdict === "Consistent") {
      findingHeadline.appendChild(document.createTextNode(" "));
      findingHeadline.appendChild(el("span", "consistent-stamp", "✓ Consistent"));
    }

    // Build yellow report boxes
    clearChildren(findingYellowBoxes);
    const boxesSpec = [];
    const claimPage = claim.matched_pdf_page || claim.gemini_reported_page;
    const claimRects = (state.evidence && state.evidence.claim_rects && state.evidence.claim_rects[claim.claim_id]) || [];

    if (claim.claimed_distance_km !== null) {
      boxesSpec.push({
        label: formatClaimedDistPhrase(claim),
        page: claimPage,
        rects: claimRects,
      });
    } else {
      boxesSpec.push({
        label: claim.operator === "none_within" ? "None within" : "No number",
        page: claimPage,
        rects: claimRects,
      });
    }

    if (others.length > 0) {
      const om = others[0];
      const omRects =
        (om.rects_by_page && om.rects_by_page[String(om.page)]) || om.rects || [];
      boxesSpec.push({
        label: formatKmNum(om.distance_km) + " km",
        page: om.page,
        rects: omRects,
      });
    }

    // For two-distance claims, open the second (contradicting) mention page first like Image 2
    state.activeYellowBoxIdx = boxesSpec.length > 1 ? 1 : 0;

    boxesSpec.forEach(function (spec, bIdx) {
      const isClickable = boxesSpec.length > 1;
      const box = el(
        isClickable ? "button" : "div",
        "yellow-dist-box" +
          (isClickable ? " is-clickable" : "") +
          (bIdx === state.activeYellowBoxIdx ? " is-active-box" : "")
      );
      if (isClickable) box.type = "button";
      box.appendChild(el("span", "yellow-dist-num tabular-num", spec.label));
      box.appendChild(
        el(
          "span",
          "yellow-dist-page",
          spec.page ? "PDF page " + spec.page : "Page not verified"
        )
      );
      if (isClickable) {
        box.addEventListener("click", function () {
          state.activeYellowBoxIdx = bIdx;
          findingYellowBoxes.querySelectorAll(".yellow-dist-box").forEach(function (n, k) {
            n.classList.toggle("is-active-box", k === bIdx);
          });
          renderPageAndHighlights(spec.page, spec.rects, claim, true);
          window.setTimeout(function () {
            drawInkConnector(false);
          }, 260);
        });
      }
      findingYellowBoxes.appendChild(box);
    });

    // Blue measured box (ADR-06: "We found X km" + datum margin / measured_to / map_spelling)
    if (primaryDist !== null && primaryM) {
      findingBlueBox.hidden = false;
      clearChildren(findingBlueLabel);
      const headLine =
        primaryM.measured_to && primaryM.measured_to !== "point"
          ? "We found (" + primaryM.measured_to + ")"
          : "We found";
      findingBlueLabel.appendChild(el("span", "blue-measure-head", headLine));
      const isApproxLoc =
        data.project_location && data.project_location.status === "approximate_locality";
      if (isApproxLoc) {
        const vName = data.project_location.locality_name || "the named village";
        findingBlueLabel.appendChild(
          el(
            "span",
            "blue-measure-sub",
            "Measured from the middle of " + vName + ". The report gives no coordinates."
          )
        );
      } else if (typeof primaryM.datum_margin_km === "number") {
        findingBlueLabel.appendChild(
          el(
            "span",
            "blue-measure-sub tabular-num",
            "±" + formatKmNum(primaryM.datum_margin_km) + " km, map datum not named"
          )
        );
      } else if (isIndicative) {
        findingBlueLabel.appendChild(
          el("span", "blue-measure-sub", "map datum not named")
        );
      }
      if (primaryM.map_spelling) {
        findingBlueLabel.appendChild(
          el("span", "blue-measure-sub", "Map spelling: " + primaryM.map_spelling)
        );
      }
      findingBlueValue.textContent = prefersReducedMotion()
        ? formatMeasuredKm(primaryDist, isApproxSite)
        : isApproxSite
          ? "about 0.0 km"
          : "0.00 km";
      const gmapsUrl = primaryM.feature_point ? buildGoogleMapsUrl(primaryM.feature_point) : null;
      if (gmapsUrl) {
        findingGmapsLink.href = gmapsUrl;
        findingGmapsRow.hidden = false;
      } else {
        findingGmapsRow.hidden = true;
      }
    } else {
      findingBlueBox.hidden = true;
      findingGmapsRow.hidden = true;
    }

    // Scale ruler (shown ONLY when a distance was actually measured)
    const reportVals = [];
    if (claim.claimed_distance_km !== null) reportVals.push(claim.claimed_distance_km);
    if (others.length > 0) reportVals.push(others[0].distance_km);
    let blueRulerLine = null;
    if (primaryDist !== null) {
      blueRulerLine = renderScaleRuler(reportVals, primaryDist, prefersReducedMotion());
    } else {
      findingRulerWrap.hidden = true;
    }

    // Verdict & caveat (Block 9H Item 4: plain everyday English; hide boundary/road caveat when no map distance)
    const vIcon =
      claim.verdict === "Consistent" ? "✓ " : claim.verdict === "Inconsistent" ? "✕ " : "? ";
    const gapInfo = claim.verdict === "Cannot Verify" && !claimHasTwoDistances(claim) ? measuredGap(claim) : null;
    findingVerdictLine.textContent = gapInfo || isVillageCentre(claim) ? plainResultLabel(claim).text : vIcon + claim.verdict;
    findingReasonText.textContent = gapInfo
      ? explainGap(claim, gapInfo)
      : isVillageCentre(claim)
        ? "The map marks a village as one point in its middle. The report may have measured to its edge, so we show the distance and do not judge it."
        : plainUserExplanation(claim);

    const caveats = [];
    if (isIndicative && !(primaryM && typeof primaryM.datum_margin_km === "number")) {
      caveats.push("Map datum not named in the report (not used for a verdict).");
    }
    if (primaryDist !== null) {
      caveats.push(
        "The report may have measured from the site boundary or by road, so a difference does not prove the claim wrong."
      );
    }
    findingCaveatText.textContent = caveats.join(" ");
    findingCaveatText.hidden = caveats.length === 0;

    // Fixed-template question (hidden for Consistent claims per ADR-09 Item 8)
    const qText = buildFixedQuestion(claim, others, data.project_location);
    if (qText) {
      findingQuestionBox.hidden = false;
      findingQuestionText.textContent = qText;
      copyQuestionBtn.textContent = "Copy";
    } else {
      findingQuestionBox.hidden = true;
      findingQuestionText.textContent = "";
    }

    // Nav button states
    prevClaimBtn.disabled = idx === 0;
    nextClaimBtn.textContent =
      idx === state.filteredClaims.length - 1 ? "Hearing questions →" : "Next claim";

    // Populate drawer for this claim
    renderHowCheckedDrawer(claim, data);

    // Render PDF page & staged 1.8 s animation (any click skips to end!)
    const initialSpec = boxesSpec[state.activeYellowBoxIdx];
    renderPageAndHighlights(initialSpec.page, initialSpec.rects, claim, true);

    const finishAll = function () {
      clearFindingTimers();
      drawInkConnector(true);
      if (blueRulerLine) {
        blueRulerLine.style.transition = "none";
        blueRulerLine.setAttribute("stroke-dashoffset", "0");
      }
      if (primaryDist !== null) {
        findingBlueValue.textContent = formatMeasuredKm(primaryDist, isApproxSite);
      }
    };
    state.findingAnimSkipFn = finishAll;

    if (prefersReducedMotion()) {
      finishAll();
    } else {
      const t1 = window.setTimeout(function () {
        drawInkConnector(false);
      }, 650);
      const t2 = window.setTimeout(function () {
        if (blueRulerLine) {
          blueRulerLine.style.transition = "stroke-dashoffset 0.7s ease-out";
          blueRulerLine.setAttribute("stroke-dashoffset", "0");
        }
        if (primaryDist !== null) {
          if (isApproxSite) {
            findingBlueValue.textContent = formatMeasuredKm(primaryDist, true);
          } else {
            animateBlueCount(primaryDist, 700);
          }
        }
      }, 1050);
      state.findingAnimTimers.push(t1, t2);
    }
  }

  function appendDlRow(dl, term, val) {
    dl.appendChild(el("dt", "", term));
    const dd = document.createElement("dd");
    if (val instanceof Node) dd.appendChild(val);
    else dd.textContent = String(val);
    dl.appendChild(dd);
  }

  function renderHowCheckedDrawer(claim, data) {
    clearChildren(howCheckedContent);

    // 1. Verbatim quote
    const qSec = el("div");
    qSec.appendChild(el("h4", "drawer-section-title", "Verbatim quote"));
    if (!claim.quote_verified) {
      qSec.appendChild(el("p", "unverified-banner", "This quote was not found in the PDF."));
      qSec.appendChild(el("blockquote", "quote-block", claim.exact_quote));
    } else {
      const bq = el("blockquote", "quote-block");
      bq.appendChild(el("mark", "", claim.exact_quote));
      qSec.appendChild(bq);
    }
    howCheckedContent.appendChild(qSec);

    // 2. Verification & rule details
    const vSec = el("div");
    vSec.appendChild(el("h4", "drawer-section-title", "Verification details"));
    const dl = el("dl", "meta-dl");
    appendDlRow(dl, "Reported page", "p. " + claim.gemini_reported_page);
    appendDlRow(
      dl,
      "Matched PDF page",
      claim.matched_pdf_page ? "p. " + claim.matched_pdf_page : "Not verified"
    );
    appendDlRow(dl, "Page match", labelFor(QUOTE_MATCH_LABELS, claim.quote_match_method));
    if (claim.page_mismatch && claim.page_mismatch_warning) {
      appendDlRow(dl, "Page mismatch", claim.page_mismatch_warning);
    }
    appendDlRow(dl, "Reason code", claim.reason_code);
    appendDlRow(dl, "Rule applied", claim.rule_applied);
    appendDlRow(dl, "Method", claim.measurement_method);
    appendDlRow(dl, "Confidence", labelFor(CONFIDENCE_LABELS, claim.evidence_confidence));
    vSec.appendChild(dl);
    howCheckedContent.appendChild(vSec);

    // 3. Coordinates & sources
    const mSec = el("div");
    mSec.appendChild(el("h4", "drawer-section-title", "Coordinates & sources"));
    const loc = data.project_location;
    const locDl = el("dl", "meta-dl");
    appendDlRow(
      locDl,
      "Site point",
      loc && loc.point
        ? loc.point.lat.toFixed(5) + "° N, " + loc.point.lng.toFixed(5) + "° E"
        : "Uncertain / deferred"
    );
    appendDlRow(locDl, "Site datum", loc ? loc.datum_status : "not_stated");
    (claim.measurements || []).forEach(function (m) {
      if (isSafeOsmUrl(m.source_url)) {
        const a = el("a", "", m.source_name + " — " + m.feature_matched_name);
        a.href = m.source_url;
        a.target = "_blank";
        a.rel = "noopener noreferrer";
        appendDlRow(locDl, "Source", a);
      } else {
        appendDlRow(locDl, "Source", m.source_name + " — " + m.feature_matched_name);
      }
      appendDlRow(locDl, "Source tier", labelFor(SOURCE_TIER_LABELS, m.source_tier));
      appendDlRow(locDl, "Geometry", labelFor(FIDELITY_LABELS, m.geometry_fidelity));
      if (m.feature_point) {
        appendDlRow(
          locDl,
          "Place coords",
          m.feature_point.lat.toFixed(5) + "° N, " + m.feature_point.lng.toFixed(5) + "° E"
        );
      }
      if (m.map_spelling) {
        appendDlRow(locDl, "Map spelling", m.map_spelling);
      }
      if (m.measured_to) {
        appendDlRow(locDl, "Measured to", m.measured_to);
      }
      if (typeof m.geodesic_km === "number") {
        let measTxt = m.geodesic_km.toFixed(2) + " km";
        if (typeof m.farthest_edge_km === "number") {
          measTxt += " (farthest edge " + m.farthest_edge_km.toFixed(2) + " km)";
        }
        if (typeof m.datum_margin_km === "number") {
          measTxt += " ±" + formatKmNum(m.datum_margin_km) + " km, map datum not named";
        }
        appendDlRow(locDl, "We found", measTxt);
      } else if (typeof m.indicative_km === "number") {
        appendDlRow(locDl, "We found (datum not named)", m.indicative_km.toFixed(2) + " km");
      }
    });
    mSec.appendChild(locDl);
    howCheckedContent.appendChild(mSec);

    // 4. Nearby water bodies (ADR-08, if present)
    const nearbyWater = Array.isArray(data.nearby_water) ? data.nearby_water : [];
    if (nearbyWater.length > 0 || data.nearby_water_error) {
      const wSec = el("div");
      wSec.appendChild(el("h4", "drawer-section-title", "Nearby lakes within 3 km"));
      if (data.nearby_water_error) {
        wSec.appendChild(el("p", "", data.nearby_water_error));
      } else {
        const wDl = el("dl", "meta-dl");
        nearbyWater.forEach(function (w) {
          appendDlRow(
            wDl,
            w.name + " (" + w.nearest_edge_km.toFixed(2) + " km)",
            w.note
          );
        });
        wSec.appendChild(wDl);
      }
      howCheckedContent.appendChild(wSec);
    }

    // 5. Gemini telemetry & warnings
    const gSec = el("div");
    gSec.appendChild(el("h4", "drawer-section-title", "Gemini calls & warnings"));
    (data.gemini_calls || []).forEach(function (c) {
      const gDl = el("dl", "meta-dl");
      appendDlRow(gDl, "Model", formatOptional(c.model));
      appendDlRow(gDl, "Status", formatOptional(c.status));
      appendDlRow(gDl, "Latency", formatOptional(c.latency_ms, " ms"));
      appendDlRow(gDl, "Input tokens", formatOptional(c.total_input_tokens));
      appendDlRow(gDl, "Output tokens", formatOptional(c.total_output_tokens));
      appendDlRow(gDl, "Total tokens", formatOptional(c.total_tokens));
      gSec.appendChild(gDl);
    });
    if (Array.isArray(data.warnings) && data.warnings.length > 0) {
      const ul = el("ul");
      data.warnings.forEach(function (w) {
        ul.appendChild(el("li", "", w));
      });
      gSec.appendChild(ul);
    }
    howCheckedContent.appendChild(gSec);
  }

  // =========================================================
  // VIEW 4: QUESTIONS FOR THE HEARING
  // =========================================================
  function openQuestionsView() {
    if (!state.analysisData) return;
    const data = state.analysisData;
    const cov = data.coverage;
    const isApprox = Boolean(
      data.project_location && data.project_location.status === "approximate_locality"
    );
    questionsDocMeta.textContent = "Report: " + data.summary.filename;
    questionsCoverageLine.textContent =
      cov.selected_pages_count +
      " of " +
      cov.total_pages +
      " pages read by Gemini. The two-distances check searched all pages.";

    clearChildren(questionsList);
    questionsList.classList.remove("is-expanded");

    const allEntries = [];
    const seen = new Set();

    state.orderedClaims.forEach(function (claim, origIdx) {
      const others = state.otherMentionsByClaim[claim.claim_id] || [];
      const entry = buildQuestionEntry(claim, others, data.project_location);
      if (!entry || seen.has(entry.text)) return;
      seen.add(entry.text);
      allEntries.push({
        priority: entry.priority,
        origIdx: origIdx,
        text: entry.text,
        tag: entry.pages.join(", "),
      });
    });

    // Unmentioned water bodies (priority 4: between c and b)
    (Array.isArray(data.nearby_water) ? data.nearby_water : []).forEach(function (w, wIdx) {
      if (!w.mentioned && w.question && !seen.has(w.question)) {
        seen.add(w.question);
        allEntries.push({
          priority: 4,
          origIdx: 1000 + wIdx,
          text: w.question,
          tag: formatMeasuredKm(w.nearest_edge_km, isApprox) + " (not in text)",
        });
      }
    });

    // Order: a (1), d (2), c (3), unmentioned water (4), b (5), e (6)
    allEntries.sort(function (x, y) {
      if (x.priority !== y.priority) return x.priority - y.priority;
      return x.origIdx - y.origIdx;
    });

    if (allEntries.length === 0) {
      questionsList.appendChild(
        el(
          "li",
          "",
          state.orderedClaims.length > 0
            ? "No questions. Every distance we checked agrees with the map."
            : "No distance claims found in the pages we read."
        )
      );
      questionsMoreWrap.hidden = true;
    } else {
      allEntries.forEach(function (item, idx) {
        const li = document.createElement("li");
        if (idx >= 8) li.className = "question-extra-item";
        li.appendChild(document.createTextNode(item.text));
        if (item.tag) {
          li.appendChild(el("span", "question-pages-tag", item.tag));
        }
        questionsList.appendChild(li);
      });
      if (allEntries.length > 8) {
        showAllQuestionsBtn.textContent = "Show all " + allEntries.length;
        questionsMoreWrap.hidden = false;
      } else {
        questionsMoreWrap.hidden = true;
      }
    }

    showView("questions");
    if (questionsHeading) questionsHeading.focus();
  }

  // =========================================================
  // STREAMING UPLOAD (POST /api/analyze/stream)
  // =========================================================
  function showError(errorCode, fallbackMessage, requestId, isNetworkError) {
    const mapped = ERROR_MESSAGES[errorCode];
    errorTitleEl.textContent = errorCode ? "Error (" + errorCode + ")" : "Could not complete check";
    errorMessageEl.textContent = mapped || fallbackMessage || "An unexpected error occurred.";
    if (requestId) {
      errorRequestIdEl.textContent = requestId;
      errorRequestIdRow.hidden = false;
    } else {
      errorRequestIdRow.hidden = true;
    }

    const retryable =
      Boolean(state.selectedFile) &&
      (Boolean(isNetworkError) || RETRYABLE_ERROR_CODES.has(errorCode));
    state.lastErrorRetryable = retryable;
    retryBtn.textContent = retryable ? "Retry" : "Choose another PDF";

    showView("start");
    errorPanel.hidden = false;
    errorTitleEl.focus();
  }

  function hideError() {
    errorPanel.hidden = true;
  }

  function updateDemoButtonStyles(hasSelectedFile) {
    const hasMain = Boolean(state.recordedEvents);
    const hasHyd = Boolean(state.hyderabadEvents);
    if (hasMain && hasHyd) {
      watchHyderabadBtn.classList.toggle("btn-yellow-primary", !hasSelectedFile);
      watchHyderabadBtn.classList.toggle("btn-ink-outline", hasSelectedFile);
      watchDemoBtn.classList.remove("btn-yellow-primary");
      watchDemoBtn.classList.add("btn-ink-outline");
    } else if (hasHyd) {
      watchHyderabadBtn.classList.toggle("btn-yellow-primary", !hasSelectedFile);
      watchHyderabadBtn.classList.toggle("btn-ink-outline", hasSelectedFile);
    } else if (hasMain) {
      watchDemoBtn.classList.toggle("btn-yellow-primary", !hasSelectedFile);
      watchDemoBtn.classList.toggle("btn-ink-outline", hasSelectedFile);
    }
  }

  function setSelectedFile(file) {
    hideError();
    if (!file) {
      state.selectedFile = null;
      selectedFileName.textContent = "Or drag and drop a selectable-text PDF here";
      dropZone.classList.remove("has-file");
      analyzeBtn.hidden = true;
      analyzeBtn.disabled = true;
      updateDemoButtonStyles(false);
      return;
    }

    const name = file.name || "uploaded.pdf";
    if (!name.toLowerCase().endsWith(".pdf") && file.type !== "" && file.type !== "application/pdf") {
      showError("INVALID_PDF", "Please select a PDF file (.pdf).", null, false);
      return;
    }
    if (file.size > state.maxUploadMb * 1024 * 1024) {
      showError("PAYLOAD_TOO_LARGE", "This PDF exceeds the " + state.maxUploadMb + " MB limit.", null, false);
      return;
    }

    state.selectedFile = file;
    selectedFileName.textContent = name + " (" + formatFileSize(file.size) + ")";
    dropZone.classList.add("has-file");
    analyzeBtn.hidden = false;
    analyzeBtn.disabled = false;
    updateDemoButtonStyles(true);
  }

  async function runLiveStreamAnalysis(fileToRun) {
    if (state.isRunning || !fileToRun) return;
    hideError();
    state.isRunning = true;
    state.isPlayingRecording = false;
    resetReadingView(fileToRun.name);

    const formData = new FormData();
    formData.append("file", fileToRun, fileToRun.name || "report.pdf");

    try {
      const resp = await fetch("/api/analyze/stream", {
        method: "POST",
        body: formData,
      });

      const headerReqId = resp.headers.get("X-Request-ID");
      if (!resp.ok) {
        let errBody = null;
        try {
          errBody = await resp.json();
        } catch (_e) {
          errBody = null;
        }
        stopTimer();
        state.isRunning = false;
        showError(
          errBody && errBody.error_code,
          (errBody && errBody.message) || "Upload failed (" + resp.status + ").",
          (errBody && errBody.request_id) || headerReqId,
          false
        );
        return;
      }

      if (!resp.body || typeof resp.body.getReader !== "function") {
        throw new Error("Streaming body unavailable.");
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buffer = "";
      let sawTerminal = false;

      while (true) {
        const chunk = await reader.read();
        if (chunk.done) break;
        buffer += decoder.decode(chunk.value, { stream: true });

        let nlIdx = buffer.indexOf("\n");
        while (nlIdx !== -1) {
          const line = buffer.slice(0, nlIdx).trim();
          buffer = buffer.slice(nlIdx + 1);
          if (line) {
            const parsed = JSON.parse(line);
            if (parsed.event === "result" || parsed.event === "error") {
              sawTerminal = true;
            }
            handleStreamEvent(parsed);
          }
          nlIdx = buffer.indexOf("\n");
        }
      }

      const tail = buffer.trim();
      if (tail) {
        const parsed = JSON.parse(tail);
        if (parsed.event === "result" || parsed.event === "error") {
          sawTerminal = true;
        }
        handleStreamEvent(parsed);
      }

      if (!sawTerminal) {
        stopTimer();
        state.isRunning = false;
        showError(
          null,
          "The connection ended before the check finished. Click Retry to run it again.",
          headerReqId,
          true
        );
      }
    } catch (_err) {
      stopTimer();
      state.isRunning = false;
      showError(
        null,
        "Could not complete the check. Please check your connection and click Retry.",
        null,
        true
      );
    }
  }

  // =========================================================
  // RECORDED RUN LOADING & PLAYBACK (same handleStreamEvent!)
  // =========================================================
  function startPreviewCycle(resultEvent) {
    const data = resultEvent.data;
    const ev = resultEvent.evidence || {};
    const pages = ev.pages || {};
    const claimRects = ev.claim_rects || {};
    const otherMentions = Array.isArray(resultEvent.other_mentions) ? resultEvent.other_mentions : [];
    const twoDistClaimIds = new Set(
      otherMentions.map(function (om) {
        return om.claim_id;
      })
    );

    const priorityItems = [];
    const normalItems = [];

    (data.claims || []).forEach(function (c) {
      const p = c.matched_pdf_page;
      if (p && pages[String(p)] && pages[String(p)].jpeg_base64) {
        const url = base64ToBlobUrl(pages[String(p)].jpeg_base64, state.previewBlobUrls);
        if (url) {
          const item = {
            page: p,
            total: data.coverage.total_pages,
            url: url,
            rects: claimRects[c.claim_id] || [],
            caption: c.feature_name + " — PDF page " + p,
          };
          if (twoDistClaimIds.has(c.claim_id)) {
            priorityItems.push(item);
          } else {
            normalItems.push(item);
          }
        }
      }
    });

    const previewItems = priorityItems.concat(normalItems);
    if (previewItems.length === 0) return;

    startFallbackPaper.hidden = true;
    startLivePreview.hidden = false;

    let idx = 0;
    function renderPreviewItem(item) {
      startPreviewTag.textContent = "PDF page " + item.page + " of " + item.total;
      startPreviewImg.src = item.url;
      startPreviewCaption.textContent = item.caption;
      clearChildren(startPreviewHighlights);
      item.rects.forEach(function (r, rIdx) {
        const box = el("div", "pdf-highlight-rect");
        box.style.left = (r.x * 100).toFixed(4) + "%";
        box.style.top = (r.y * 100).toFixed(4) + "%";
        box.style.width = (r.w * 100).toFixed(4) + "%";
        box.style.height = (r.h * 100).toFixed(4) + "%";
        if (!prefersReducedMotion()) {
          box.classList.add("is-sweeping");
          box.style.animationDelay = rIdx * 120 + "ms";
        }
        startPreviewHighlights.appendChild(box);
      });
    }

    renderPreviewItem(previewItems[0]);
    if (!prefersReducedMotion() && previewItems.length > 1) {
      state.previewCycleTimer = window.setInterval(function () {
        if (!viewStart.hidden) {
          idx = (idx + 1) % previewItems.length;
          renderPreviewItem(previewItems[idx]);
        }
      }, 4000);
    }
  }

  async function probeRecordedRun() {
    try {
      const resp = await fetch(RECORDED_RUN_URL);
      if (!resp.ok) {
        // No recording: Upload is the main button
        filePickerLabel.classList.remove("btn-ink-outline");
        filePickerLabel.classList.add("btn-ink-primary");
        return;
      }
      const text = await resp.text();
      const events = text
        .split("\n")
        .map(function (l) {
          return l.trim();
        })
        .filter(Boolean)
        .map(function (l) {
          return JSON.parse(l);
        });

      const resultEvt = events.find(function (e) {
        return e.event === "result";
      });
      if (!resultEvt || !resultEvt.data) {
        filePickerLabel.classList.remove("btn-ink-outline");
        filePickerLabel.classList.add("btn-ink-primary");
        return;
      }

      const recHeader = events.find(function (e) {
        return e.event === "recording";
      });
      state.recordedDateText = formatShortDate(recHeader && recHeader.recorded_at);
      state.recordedEvents = events;

      const totalPages = resultEvt.data.coverage.total_pages;
      watchDemoBtn.textContent = "Watch a " + totalPages + "-page report";
      watchDemoBtn.hidden = false;

      startPreviewCycle(resultEvt);
    } catch (_err) {
      filePickerLabel.classList.remove("btn-ink-outline");
      filePickerLabel.classList.add("btn-ink-primary");
    }

    // ADR-09 Item 16: Show second demo button ONLY if recorded_hyderabad.ndjson exists
    try {
      const hResp = await fetch(HYDERABAD_RUN_URL);
      if (hResp.ok) {
        const hText = await hResp.text();
        const hEvents = hText
          .split("\n")
          .map(function (l) {
            return l.trim();
          })
          .filter(Boolean)
          .map(function (l) {
            return JSON.parse(l);
          });
        const hRes = hEvents.find(function (e) {
          return e.event === "result";
        });
        if (hRes && hRes.data) {
          const hRec = hEvents.find(function (e) {
            return e.event === "recording";
          });
          state.hyderabadDateText = formatShortDate(hRec && hRec.recorded_at);
          state.hyderabadEvents = hEvents;
          watchHyderabadBtn.hidden = false;
          const pg = hRes.evidence && hRes.evidence.pages;
          const nc = (hRes.data.claims || []).find(function (c) { return c.operator === "none_within" && c.quote_verified; });
          const jp = nc && pg && pg[String(nc.matched_pdf_page)];
          if (jp) {
            document.querySelector(".start-right").classList.add("has-scene");
            window.clearInterval(state.previewCycleTimer);
            window.JSSMap.startScene(document.getElementById("start-preview-stage"), hRes, base64ToBlobUrl(jp.jpeg_base64, state.previewBlobUrls));
          }
        }
      }
    } catch (_err) {
      // ignore if Hyderabad demo file is not present
    }

    // ADR-11: second Hyderabad report, shown only if recorded_kokapet.ndjson exists
    try {
      const kResp = await fetch(KOKAPET_RUN_URL);
      if (kResp.ok) {
        const kEvents = (await kResp.text())
          .split("\n")
          .filter(function (l) { return l.trim(); })
          .map(function (l) { return JSON.parse(l); });
        const kRes = kEvents.find(function (e) { return e.event === "result"; });
        if (kRes && kRes.data) {
          const kRec = kEvents.find(function (e) { return e.event === "recording"; });
          state.kokapetDateText = formatShortDate(kRec && kRec.recorded_at);
          state.kokapetEvents = kEvents;
          watchKokapetBtn.textContent = "Hyderabad, " + kRes.data.coverage.total_pages + " pages";
          watchKokapetBtn.hidden = false;
          if (state.recordedEvents) {
            const dRes = state.recordedEvents.find(function (e) { return e.event === "result"; });
            watchDemoBtn.textContent = "Durgapur, " + dRes.data.coverage.total_pages + " pages";
          }
        }
      }
    } catch (_err) {
      // ignore if the second Hyderabad demo file is not present
    }
    updateDemoButtonStyles(Boolean(state.selectedFile));
  }

  function playRecordedRun(customEvents, customDate) {
    const sourceEvents = Array.isArray(customEvents) ? customEvents : state.recordedEvents;
    if (!sourceEvents || state.isRunning) return;
    hideError();
    state.isRunning = true;
    state.isPlayingRecording = true;
    state.activeRecordedEvents = sourceEvents;
    if (customDate) state.recordedDateText = customDate;

    const events = sourceEvents.filter(function (e) {
      return e.event !== "recording" && e.event !== "ping";
    });
    const resultEvt = events.find(function (e) {
      return e.event === "result";
    });
    const fname = resultEvt && resultEvt.data ? resultEvt.data.summary.filename : "Recorded EIA report";
    resetReadingView(fname);

    if (prefersReducedMotion()) {
      events.forEach(handleStreamEvent);
      return;
    }

    // Fixed 12 s stage pacing: opening 3.5s, thumbnails 1.5s, Gemini 4.0s, quotes 1.0s, places 1.2s, measure 0.8s
    const progressEvents = events.filter(function (e) {
      return e.event === "page_progress";
    });
    let progressIdx = 0;

    events.forEach(function (evt) {
      let delay = 0;
      if (evt.event === "page_progress") {
        const denom = Math.max(1, progressEvents.length);
        delay = Math.round((progressIdx / denom) * 3400);
        progressIdx += 1;
      } else if (evt.event === "pages_selected") {
        delay = 3500;
      } else if (evt.event === "thumbnails") {
        delay = 4900;
      } else if (evt.event === "gemini_started") {
        delay = 5000;
      } else if (evt.event === "gemini_finished") {
        delay = 9000;
      } else if (evt.event === "quotes_checked") {
        delay = 10000;
      } else if (evt.event === "places_checked") {
        delay = 11200;
      } else if (evt.event === "result" || evt.event === "error") {
        delay = 12000;
      }
      const t = window.setTimeout(function () {
        handleStreamEvent(evt);
      }, delay);
      state.recordingTimers.push(t);
    });
  }

  async function loadConfig() {
    try {
      const resp = await fetch("/api/config", { headers: { Accept: "application/json" } });
      if (!resp.ok) return;
      const cfg = await resp.json();
      if (cfg && typeof cfg.max_upload_mb === "number" && cfg.max_upload_mb > 0) {
        state.maxUploadMb = cfg.max_upload_mb;
        maxUploadMbEl.textContent = String(cfg.max_upload_mb);
      }
    } catch (_err) {
      // default 30 MB
    }
  }

  // Event wiring
  watchDemoBtn.addEventListener("click", function () {
    playRecordedRun(state.recordedEvents, state.recordedDateText);
  });

  watchHyderabadBtn.addEventListener("click", function () {
    playRecordedRun(state.hyderabadEvents, state.hyderabadDateText);
  });

  watchKokapetBtn.addEventListener("click", function () {
    playRecordedRun(state.kokapetEvents, state.kokapetDateText);
  });

  skipToFindingsBtn.addEventListener("click", function () {
    const src = state.activeRecordedEvents || state.recordedEvents;
    if (!src) return;
    clearRecordingTimers();
    const res = src.find(function (e) {
      return e.event === "result";
    });
    if (res) handleStreamEvent(res);
  });

  liveTestBtn.addEventListener("click", async function () {
    if (state.isRunning) return;
    try {
      const resp = await fetch(SYNTHETIC_PDF_URL);
      if (!resp.ok) throw new Error("Missing synthetic test file");
      const blob = await resp.blob();
      const testFile = new File([blob], "synthetic_demo_report.pdf", { type: "application/pdf" });
      state.selectedFile = testFile;
      await runLiveStreamAnalysis(testFile);
    } catch (_err) {
      showError(null, "Could not load the 2-page test PDF.", null, true);
    }
  });

  fileInput.addEventListener("change", function () {
    const f = fileInput.files && fileInput.files[0] ? fileInput.files[0] : null;
    setSelectedFile(f);
  });

  dropZone.addEventListener("dragover", function (ev) {
    ev.preventDefault();
    dropZone.classList.add("is-dragover");
  });

  dropZone.addEventListener("dragleave", function () {
    dropZone.classList.remove("is-dragover");
  });

  dropZone.addEventListener("drop", function (ev) {
    ev.preventDefault();
    dropZone.classList.remove("is-dragover");
    const files = ev.dataTransfer && ev.dataTransfer.files;
    if (files && files.length > 0) setSelectedFile(files[0]);
  });

  uploadForm.addEventListener("submit", function (ev) {
    ev.preventDefault();
    if (state.selectedFile) runLiveStreamAnalysis(state.selectedFile);
  });

  retryBtn.addEventListener("click", function () {
    if (state.lastErrorRetryable && state.selectedFile) {
      runLiveStreamAnalysis(state.selectedFile);
      return;
    }
    hideError();
    fileInput.value = "";
    setSelectedFile(null);
    fileInput.focus();
  });

  function resetToStartView() {
    stopTimer();
    clearRecordingTimers();
    clearFindingTimers();
    revokeBlobUrls(state.runBlobUrls);
    state.isRunning = false;
    state.isPlayingRecording = false;
    headerRecordedBadge.hidden = true;
    headerDocLabel.hidden = false;
    headerDocLabel.textContent = "It doesn't accuse. It shows its work.";
    updateHeaderFunnel([]);
    howCheckedDrawer.hidden = true;
    howCheckedBtn.setAttribute("aria-expanded", "false");
    fileInput.value = "";
    setSelectedFile(null);
    showView("start");
  }

  headerResetBtn.addEventListener("click", resetToStartView);
  emptyResetBtn.addEventListener("click", resetToStartView);

  headerOverviewBtn.addEventListener("click", function () {
    showView("overview");
  });

  closeLakePanelBtn.addEventListener("click", function () {
    lakeDetailPanel.hidden = true;
  });

  copyLakeQuestionBtn.addEventListener("click", function () {
    const txt = lakeDetailQuestion.textContent || "";
    if (navigator.clipboard && txt) {
      navigator.clipboard.writeText(txt).then(function () {
        copyLakeQuestionBtn.textContent = "Copied";
      });
    }
  });

  document.getElementById("overview-ask-btn").addEventListener("click", openQuestionsView);
  headerQuestionsBtn.addEventListener("click", openQuestionsView);
  backToFindingsBtn.addEventListener("click", function () {
    showView("finding");
  });

  prevClaimBtn.addEventListener("click", function () {
    if (state.activeClaimIndex > 0) selectFinding(state.activeClaimIndex - 1);
  });

  nextClaimBtn.addEventListener("click", function () {
    if (state.activeClaimIndex < state.filteredClaims.length - 1) {
      selectFinding(state.activeClaimIndex + 1);
    } else {
      openQuestionsView();
    }
  });

  howCheckedBtn.addEventListener("click", function () {
    const open = !howCheckedDrawer.hidden;
    howCheckedDrawer.hidden = open;
    howCheckedBtn.setAttribute("aria-expanded", open ? "false" : "true");
    if (!open) closeDrawerBtn.focus();
  });

  closeDrawerBtn.addEventListener("click", function () {
    howCheckedDrawer.hidden = true;
    howCheckedBtn.setAttribute("aria-expanded", "false");
    howCheckedBtn.focus();
  });

  copyQuestionBtn.addEventListener("click", function () {
    const txt = findingQuestionText.textContent || "";
    if (navigator.clipboard && txt) {
      navigator.clipboard.writeText(txt).then(function () {
        copyQuestionBtn.textContent = "Copied";
      });
    }
  });

  copyAllQuestionsBtn.addEventListener("click", function () {
    const lines = [];
    questionsList.querySelectorAll("li").forEach(function (li, i) {
      lines.push(i + 1 + ". " + li.textContent);
    });
    if (navigator.clipboard && lines.length) {
      navigator.clipboard.writeText(lines.join("\n")).then(function () {
        copyAllQuestionsBtn.textContent = "Copied";
      });
    }
  });

  printQuestionsBtn.addEventListener("click", function () {
    window.print();
  });

  showAllQuestionsBtn.addEventListener("click", function () {
    questionsList.classList.add("is-expanded");
    questionsMoreWrap.hidden = true;
  });

  // Clicking anywhere in Finding view skips the 1.8 s animation to its final state
  viewFinding.addEventListener("click", function () {
    if (typeof state.findingAnimSkipFn === "function") {
      state.findingAnimSkipFn();
    }
  });

  // Keyboard navigation: Left/Right arrows move between claims, Esc closes drawer
  document.addEventListener("keydown", function (ev) {
    if (viewFinding.hidden) return;
    if (ev.key === "Escape" && !howCheckedDrawer.hidden) {
      howCheckedDrawer.hidden = true;
      howCheckedBtn.setAttribute("aria-expanded", "false");
      howCheckedBtn.focus();
      return;
    }
    if (ev.target && (ev.target.tagName === "INPUT" || ev.target.tagName === "TEXTAREA")) return;
    if (ev.key === "ArrowRight") {
      if (state.activeClaimIndex < state.filteredClaims.length - 1) {
        selectFinding(state.activeClaimIndex + 1);
      }
    } else if (ev.key === "ArrowLeft") {
      if (state.activeClaimIndex > 0) {
        selectFinding(state.activeClaimIndex - 1);
      }
    }
  });

  findingPageViewport.addEventListener("scroll", function () {
    drawInkConnector(true);
  });

  window.addEventListener("resize", function () {
    if (!viewFinding.hidden) drawInkConnector(true);
    if (!viewOverview.hidden && state.analysisData && state.analysisData.map_shapes && state.analysisData.map_shapes.site_point) {
      renderOverviewMap(state.analysisData.map_shapes, state.analysisData, true);
    }
  });

  window.addEventListener("beforeunload", function () {
    revokeBlobUrls(state.runBlobUrls);
    revokeBlobUrls(state.previewBlobUrls);
  });

  loadConfig();
  probeRecordedRun();
})();
