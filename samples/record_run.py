"""Manual CLI utility to record a real pipeline NDJSON run for demo replay (Block 9B Part A).

Usage (run by hand only):
    .\\.venv\\Scripts\\python.exe samples\\record_run.py path\\to\\report.pdf

Saves app/static/demo/recorded_run.ndjson ONLY when the real run ends in a "result" event.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
import time
from typing import Any
import uuid

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import get_settings
from app.services.pipeline import analyze_pdf

DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "app" / "static" / "demo" / "recorded_run.ndjson"


def record_pdf_run(pdf_path: Path, output_path: Path = DEFAULT_OUTPUT_PATH) -> Path:
    """Run the real pipeline on pdf_path and save NDJSON events only if it ends in 'result'."""
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    pdf_bytes = pdf_path.read_bytes()
    cfg = get_settings()
    request_id = str(uuid.uuid4())
    started_at = time.perf_counter()
    recorded_at_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    captured: list[dict[str, Any]] = []

    def _on_event(evt: dict[str, Any]) -> None:
        elapsed_ms = int((time.perf_counter() - started_at) * 1000)
        entry = dict(evt)
        entry["elapsed_ms"] = elapsed_ms
        captured.append(entry)

    analyze_pdf(
        pdf_bytes,
        pdf_path.name,
        request_id,
        settings=cfg,
        on_event=_on_event,
    )

    if not captured or captured[-1].get("event") != "result":
        raise RuntimeError(
            "Pipeline run did not end with a 'result' event; recording was not saved."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    header = {"event": "recording", "recorded_at": recorded_at_utc}
    lines = [json.dumps(header, ensure_ascii=False)] + [
        json.dumps(evt, ensure_ascii=False) for evt in captured
    ]
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path


def output_path_for_name(name: str | None) -> Path:
    if not name or not name.strip():
        return DEFAULT_OUTPUT_PATH
    slug = re.sub(r"[^a-z0-9_-]", "", name.strip().lower())
    if not slug:
        return DEFAULT_OUTPUT_PATH
    return PROJECT_ROOT / "app" / "static" / "demo" / f"recorded_{slug}.ndjson"


def main() -> None:
    parser = argparse.ArgumentParser(description="Record a real EIA verification NDJSON run.")
    parser.add_argument("pdf_path", help="Path to the input PDF report.")
    parser.add_argument(
        "--name",
        default=None,
        help="Optional demo name (e.g. 'hyderabad' saves app/static/demo/recorded_hyderabad.ndjson).",
    )
    args = parser.parse_args()
    target = Path(args.pdf_path).expanduser().resolve()
    out = record_pdf_run(target, output_path=output_path_for_name(args.name))
    print(f"Saved recorded run to {out}")


if __name__ == "__main__":
    main()
