# Jan Sunwai Saathi

> **"It doesn't accuse. It shows its work."**

- **Live demo:** https://jan-sunwai-saathi-61582768682.asia-south1.run.app
- **Demo video:** TODO

## What it is

Indian Environmental Impact Assessment (EIA) reports routinely make geographic distance claims such as *"Rampur Railway Station is 5 km from the project site"* or *"No National Park is located within 10 km"*. Before a public hearing (*Jan Sunwai*), residents, journalists, and community groups rarely have a fast way to check whether those numbers match independent map data.

**Jan Sunwai Saathi** checks the distance claims in an EIA PDF so people can walk into a public hearing with verified page quotes, transparent map measurements, and precise, neutral questions to ask.

Its core design rule is simple: **Gemini interprets. Deterministic Python verifies.**

---

## How it works

1. **Upload a text-based PDF** (up to 30 MB and 500 pages).
2. **Select candidate pages**: Deterministic Python ranks pages for coordinate tables, environmental sensitivity tables, and distance claims, selecting up to 40 pages (and always including page 1).
3. **Extract claims with Gemini**: Gemini reads those selected pages and returns structured JSON listing each distance claim, its reported page number, its exact quote, and any site coordinates or locality mentioned.
4. **Verify every quote against the PDF**: Python checks that every extracted quote actually appears in the PDF text and records the real matched page number.
5. **Measure independently using OpenStreetMap**: Python parses the report's own site coordinates (or verified village locality if no coordinates are given), looks up the claimed places on OpenStreetMap, and computes WGS84 geodesic distances with `pyproj`.
6. **Show the work**: The results screen displays the report's own highlighted sentence cropped from the PDF page beside the map, a plain-language comparison, and a ready-to-copy question for the public hearing.

---

## Architecture

```mermaid
flowchart TD
    UI["Browser UI (app/static/)<br/>index.html, app.js, mapview.js"] -->|POST /api/analyze/stream| API["FastAPI (app/main.py)<br/>Rate limit + NDJSON stream"]
    API --> PIPE["pipeline.py"]

    PIPE --> PDF["pdf_processor.py<br/>Validate PDF, extract text,<br/>select up to 40 pages"]
    PDF --> GEM["gemini_extractor.py<br/>Gemini Interactions API<br/>(store=False, JSON schema)"]
    GEM --> QV["quote_verifier.py<br/>Verify quotes against<br/>actual PDF page text"]
    QV --> CP["coordinate_parser.py<br/>Parse site coordinates<br/>& datum from verified quotes"]
    CP --> GEO["geo_resolver.py<br/>Query OpenStreetMap<br/>(Overpass + mirror + Nominatim)"]
    GEO --> DIST["distance_calculator.py<br/>WGS84 geodesic distances<br/>(pyproj.Geod)"]
    DIST --> VERD["verdict_engine.py<br/>Deterministic grounding<br/>& verdict rules"]

    PDF --> MENT["mention_scanner.py<br/>Scan all pages for<br/>conflicting distances"]
    PDF --> EVID["page_evidence.py<br/>Render cited page JPEGs<br/>& highlight rectangles"]

    VERD --> PIPE
    MENT --> PIPE
    EVID --> PIPE
    PIPE -->|NDJSON progress + result| UI
```

---

## How Gemini is used

- Uses the official `google-genai` Python SDK through the **Gemini API** (Interactions API) with **`store=False`** enforced on every request.
- Requests **structured JSON output** matching a strict Pydantic schema (`GeminiExtractionOutput`), then re-validates the response in Python.
- Default models configured in `app/config.py`:
  - Primary model: `gemini-3.5-flash-lite`
  - Fallback model: `gemini-3.1-flash-lite`
- **Gemini never measures distances, never looks up places, and never decides a verdict.** Every quote check, coordinate parse, map lookup, geodesic calculation, and verdict is run by deterministic Python code.

---

## The three verdicts

| Verdict | When it is given |
| :--- | :--- |
| **Consistent** | The quote is verified in the PDF, the site has an exact coordinate point, the place is matched on OpenStreetMap, and the measured distance (including coordinate precision and datum margins) falls inside the claim's tolerance band. |
| **Inconsistent** | Every measured source disagrees with the claim **and** at least one disagreeing source is an **official** government dataset. **No official dataset is connected yet**, so live runs currently never return `Inconsistent`. |
| **Cannot Verify** | There is not enough evidence to conclude either way—for example, community map data disagrees without an official source, the quote could not be verified, the report only names a village instead of coordinates, the claim is `"none within X km"`, or the place could not be mapped. This is a normal, honest result. |

---

## Local setup

Requires **Python 3.12**.

### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
# Edit .env and set GEMINI_API_KEY
uvicorn app.main:app --reload --port 8080
```

### macOS / Linux

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Edit .env and set GEMINI_API_KEY
uvicorn app.main:app --reload --port 8080
```

Open `http://127.0.0.1:8080` in your browser.

### Running the offline test suite

All automated tests run offline with mocked Gemini and OpenStreetMap responses (no API key or network calls required):

```bash
pytest -q
```

---

## Container and Cloud Run

The repository includes a production `Dockerfile` targeting **Google Cloud Run**:

- Base image: `python:3.12-slim`
- Runs as a non-root user (`appuser`)
- Listens on `${PORT:-8080}` with `uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8080}`
- Reads `GEMINI_API_KEY` and optional settings from environment variables (no `.env` file needed in the container)
- Includes `.dockerignore` and `.gcloudignore` so local secrets, virtual environments, and test PDFs are never uploaded

---

## Limitations

- **No scanned PDFs**: Image-only or scanned PDFs without an extractable text layer are rejected (`422`). Tables or maps embedded only as images are not OCR'd.
- **Partial-page coverage on long reports**: Up to 40 ranked pages are sent to Gemini per report, so unlisted pages are not audited by the model (the two-distances mention scanner checks text across all pages).
- **No legal findings**: This tool checks geometric distance claims to help people ask grounded questions. It does not determine legal compliance, buffer-zone legality, or whether a report is wrong or misleading.
- **Depends on public OpenStreetMap servers**: Live lookups use public Overpass and Nominatim endpoints, which can be slow, rate-limited, or incomplete.
- **Some places cannot be measured**: Places missing from OpenStreetMap, ambiguous same-name settlements, rivers (mapped as centre lines rather than banks), and broad boundaries cannot produce a definitive verdict.

---

## Credits

Map data &copy; [OpenStreetMap contributors](https://www.openstreetmap.org/copyright).
