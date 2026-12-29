<p align="center">
  <a href="https://jan-sunwai-saathi-61582768682.asia-south1.run.app"><img src="docs/images/banner.png" alt="Jan Sunwai Saathi: what did the report leave out?" width="100%"></a>
</p>

<h1 align="center">Jan Sunwai Saathi</h1>

<p align="center">
  <b>Before the public hearing, check what the report says against the map.</b><br>
  <i>It doesn't accuse. It shows its work.</i>
</p>

<p align="center">
  <a href="https://jan-sunwai-saathi-61582768682.asia-south1.run.app"><img src="https://img.shields.io/badge/Try_it_live-FFE14A?style=for-the-badge" alt="Try it live"></a>
  <img src="https://img.shields.io/badge/Gemini_API-1B41C4?style=for-the-badge&logo=googlegemini&logoColor=white" alt="Gemini API">
  <img src="https://img.shields.io/badge/Cloud_Run-1B41C4?style=for-the-badge&logo=googlecloud&logoColor=white" alt="Google Cloud Run">
  <img src="https://img.shields.io/badge/Python_3.12-14181B?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.12">
</p>

**Demo video:** [Watch the 2-minute demo](https://youtu.be/68yETCnnYTA)

## The problem

Before many projects in India are approved, people nearby can speak at a public hearing, a **Jan Sunwai**. To prepare, they get an environmental report that can run to hundreds of pages.

Those pages are full of claims like *"the lake is 1.8 km away"* or *"no eco-sensitive zone within 10 km"*. The people most affected rarely have the time or tools to check them.

**Upload the report. Get the distances checked, with the page, the quote, the map and a question to ask.**

## What it found in real reports

| Report | The report says | The map shows |
| :--- | :--- | :--- |
| Kokapet, Hyderabad, 23 pages | No reserved forests or eco-sensitive zones within 10 km (page 12) | Mrugavani National Park, **about 3.2 km** from Kokapet |
| Kokapet, Hyderabad, 195 pages | Osman Sagar is 1.8 km away (page 17) | **2.41 km** to its nearest edge |
| Durgapur, 397 pages | Waria station is 1 km away (page 19), and 1.5 km away (page 61) | **2.91 km** |
| Durgapur, 397 pages | Durgapur station is 6 km away (page 19) | **6.01 km**, so this one agrees |

A difference doesn't prove a report wrong. The distance may have been measured from another point, or by road. That's why the app gives you a question, not a conclusion.

## See it work

**1. Gemini reads the pages that matter.** Here, 34 of 397 pages were picked and sent.

<img src="docs/images/reading.jpg" alt="A grid of 397 report pages, with the 34 pages sent to Gemini outlined in yellow" width="100%">

**2. The report's own sentence sits beside the measured map.** Yellow is the report. Blue is the map.

<img src="docs/images/durgapur.jpg" alt="Results for the Durgapur report, with a highlighted sentence from page 19 above a map of measured distances" width="100%">

**3. You leave with questions for the hearing.** Each one points to its page or map distance.

<img src="docs/images/questions.jpg" alt="A printable list of questions for the hearing" width="100%">

## How it works

> **Gemini interprets. Python verifies.**

```mermaid
flowchart LR
    A["📄 Report PDF"] --> B["Pick up to<br/>40 pages"]
    B --> C["✨ Gemini<br/>finds the claims"]
    C --> D["Check each quote<br/>is in the PDF"]
    D --> E["Read the site<br/>coordinates"]
    E --> F["Find each place on<br/>OpenStreetMap"]
    F --> G["Measure the<br/>distance"]
    G --> H["Sentence, map<br/>and question"]
    style C fill:#1B41C4,color:#fff,stroke:#14181B
    style H fill:#FFE14A,color:#14181B,stroke:#14181B
```

**What Gemini does:** every consultant writes location claims differently, across paragraphs, tables and annexures. Gemini finds them and returns structured JSON with the place, distance, page and exact quote. The app uses `gemini-3.5-flash-lite`, with `gemini-3.1-flash-lite` as backup, and sends `store=False` on every request.

**What Gemini never does:** measure a distance, look up a place or decide a verdict. If its quote isn't in the PDF, that claim gets no verdict.

<details>
<summary><b>Which file does what</b></summary>

| Step | File |
| :--- | :--- |
| Web server, rate limit, live progress | `app/main.py` |
| Runs the steps in order | `app/services/pipeline.py` |
| Read the PDF, pick pages | `app/services/pdf_processor.py` |
| Ask Gemini for claims | `app/services/gemini_extractor.py` |
| Check quotes against the PDF | `app/services/quote_verifier.py` |
| Read site coordinates | `app/services/coordinate_parser.py` |
| Find places on OpenStreetMap | `app/services/geo_resolver.py` |
| Measure on the WGS84 ellipsoid | `app/services/distance_calculator.py` |
| Decide the verdict | `app/services/verdict_engine.py` |
| Find places given two distances | `app/services/mention_scanner.py` |
| Cut out and highlight the sentence | `app/services/page_evidence.py` |
| Screens and map | `app/static/` |

</details>

## Three honest verdicts

| Verdict | Meaning |
| :--- | :--- |
| ✅ **Consistent** | The map agrees, even after allowing for map error. |
| ❌ **Inconsistent** | Every source disagrees, and at least one is official. **No official source is connected yet, so the app doesn't give this today.** |
| ❔ **Cannot Verify** | The evidence isn't strong enough. You still see both distances and the gap. |

## Try it

**Online, no login:** open the **[live app](https://jan-sunwai-saathi-61582768682.asia-south1.run.app)** and click **Watch a Hyderabad report**, or upload any text-based EIA report from India.

**On your computer** (Python 3.12 and a [Gemini API key](https://aistudio.google.com/apikey)):

```bash
git clone https://github.com/JakkiRajasekharRamana/Jan-Sunwai-Saathi.git
cd Jan-Sunwai-Saathi
python -m venv .venv
```

| | Windows PowerShell | macOS / Linux |
| :--- | :--- | :--- |
| Activate | `.\.venv\Scripts\Activate.ps1` | `source .venv/bin/activate` |
| Make your settings file | `Copy-Item .env.example .env` | `cp .env.example .env` |

Put your key in `.env` as `GEMINI_API_KEY`, then:

```bash
pip install -r requirements.txt
uvicorn app.main:app --port 8080
```

Open <http://127.0.0.1:8080>. To run the tests, which need no key or internet: `pytest -q`

The `Dockerfile` runs the same app on Google Cloud Run.

## Limits

- Scanned PDFs don't work. The report needs real text.
- On long reports, Gemini reads up to 40 selected pages, not all of them.
- Lookups use public OpenStreetMap servers, which can be slow or incomplete. The app lists the places it couldn't measure.
- It makes no legal findings.

## Next

Official boundaries for lakes, forests and protected areas, and questions in Telugu and Hindi.

---

<p align="center">Built for Gemini 4 Sprints, Hyderabad Edition. Map data © <a href="https://www.openstreetmap.org/copyright">OpenStreetMap contributors</a>.</p>
