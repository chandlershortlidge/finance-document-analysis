"""FastAPI app: home (upload + companies), per-company detail, CSV exports.

Run: uv run web  (http://localhost:8000)
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import re
from datetime import date, datetime
from pathlib import Path

from fastapi import FastAPI, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from finance_document_analysis.extractor import (
    CSV_COLUMNS,
    OUTPUT_DIR,
    RAW_DIR,
    check_company_in_database,
    export_to_csv,
    extract,
    format_period,
    iter_csv_rows,
    load_pdf_sliced,
)

WEB_DIR = Path(__file__).resolve().parent
TEMPLATES = Jinja2Templates(directory=str(WEB_DIR / "templates"))

app = FastAPI(title="Catalog")
app.mount("/static", StaticFiles(directory=str(WEB_DIR / "static")), name="static")

RAW_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/sources", StaticFiles(directory=str(RAW_DIR)), name="sources")


# ---------- helpers shared with templates ----------


def _parse_revenue_to_millions(value: str | None) -> float | None:
    """Convert strings like '$4,651M', '$4.65B', '$3,407 million' to millions."""
    if not value:
        return None
    s = value.strip().replace("$", "").replace(",", "")
    s_lower = s.lower()
    multiplier = 1.0
    if "billion" in s_lower:
        multiplier = 1000.0
        s = s_lower.replace("billion", "")
    elif "million" in s_lower:
        s = s_lower.replace("million", "")
    elif s.endswith(("B", "b")):
        multiplier = 1000.0
        s = s[:-1]
    elif s.endswith(("M", "m")):
        s = s[:-1]
    try:
        return float(s.strip()) * multiplier
    except ValueError:
        return None


def _parse_filing_date(value: str | None) -> date | None:
    if not value:
        return None
    for fmt in ("%B %d, %Y", "%b %d, %Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(value.strip(), fmt).date()
        except ValueError:
            continue
    return None


def _parse_period_end(period: str | None) -> date | None:
    if not period:
        return None
    cleaned = period.replace("Quarter ended", "").replace("quarter ended", "").strip(" .,")
    return _parse_filing_date(cleaned)


def _quarter_label(period_end: date | None) -> str:
    if period_end is None:
        return "—"
    q = (period_end.month - 1) // 3 + 1
    return f"Q{q} {period_end.year % 100:02d}"


def _load_cost_info(doc_id: str | None, output_dir: Path = OUTPUT_DIR) -> dict:
    if not doc_id:
        return {}
    path = output_dir / f"{doc_id}_cost.json"
    try:
        return json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        return {}


def _format_cost(value: object) -> str:
    if value is None:
        return "—"
    try:
        return f"${float(value):.2f}"
    except (TypeError, ValueError):
        return "—"


def _bare_domain(url: str | None) -> str | None:
    if not url:
        return None
    s = url.strip()
    if "://" in s:
        s = s.split("://", 1)[1]
    s = s.split("/", 1)[0]
    if s.lower().startswith("www."):
        s = s[4:]
    return s or None


def _link_href(url: str | None) -> str | None:
    if not url:
        return None
    s = url.strip()
    if not s.lower().startswith(("http://", "https://")):
        s = "https://" + s
    return s


def _bio_preview(bio: str | None, word_count: int = 20) -> str:
    if not bio:
        return ""
    words = bio.split()
    if len(words) <= word_count:
        return bio
    return " ".join(words[:word_count])


def _format_speed(value: object) -> str:
    if value is None:
        return "—"
    try:
        return f"{float(value):.1f}s"
    except (TypeError, ValueError):
        return "—"


def _upload_datetime(doc_id: str | None, output_dir: Path = OUTPUT_DIR) -> datetime | None:
    if not doc_id:
        return None
    try:
        ts = (output_dir / f"{doc_id}_result.json").stat().st_mtime
    except OSError:
        return None
    return datetime.fromtimestamp(ts)


def _format_upload_dt(dt: datetime | None) -> str:
    if dt is None:
        return "—"
    return dt.strftime("%b %-d, %Y")


def _format_millions(value: float | None) -> str:
    if value is None:
        return "—"
    if value >= 1000:
        return f"${value / 1000:,.2f}B"
    return f"${value:,.0f}M"


def _format_filed_date(d: date | None) -> str:
    if d is None:
        return "—"
    return d.strftime("%b %-d, %Y")


def _round_up_15(value: float) -> float:
    if value <= 0:
        return 15.0
    return math.ceil(value / 15.0) * 15.0


def _load_all_filings(output_dir: Path = OUTPUT_DIR) -> list[dict]:
    filings = []
    for path in sorted(output_dir.glob("*_result.json")):
        try:
            data = json.loads(path.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        data["doc_id"] = path.stem.removesuffix("_result")
        filings.append(data)
    return filings


def _load_filings_for_ticker(ticker: str, output_dir: Path = OUTPUT_DIR) -> list[dict]:
    needle = ticker.strip().upper()
    return [f for f in _load_all_filings(output_dir) if (f.get("ticker") or "").upper() == needle]


# ---------- upload helpers (mirrors dashboard.py) ----------

_DOC_ID_SANITIZE = re.compile(r"[^a-zA-Z0-9._-]+")


def _sanitize_doc_id(name: str) -> str:
    stem = Path(name).stem
    sanitized = _DOC_ID_SANITIZE.sub("-", stem).strip("-")
    return sanitized or "filing"


def _resolve_collision(doc_id: str, output_dir: Path) -> tuple[str, bool]:
    if not (output_dir / f"{doc_id}_result.json").exists():
        return doc_id, False
    suffix = datetime.now().strftime("_%Y%m%dT%H%M%S")
    return f"{doc_id}{suffix}", True


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _existing_pdf_hashes(
    raw_dir: Path = RAW_DIR,
    output_dir: Path = OUTPUT_DIR,
) -> dict[str, str]:
    """Return {sha256_hex: doc_id} for PDFs that already have an extraction
    result on disk. Orphan PDFs in data/raw/ without a corresponding
    _result.json are ignored, so wiping data/outputs/ resets the dedupe set.
    """
    index: dict[str, str] = {}
    for pdf in raw_dir.glob("*.pdf"):
        doc_id = pdf.stem
        if not (output_dir / f"{doc_id}_result.json").exists():
            continue
        try:
            index[_sha256_hex(pdf.read_bytes())] = doc_id
        except OSError:
            continue
    return index


def _lookup_existing_filing(doc_id: str, output_dir: Path = OUTPUT_DIR) -> dict | None:
    """Return the {company_name, ticker, doc_id, period_formatted, upload_date_display}
    for a given doc_id if its result.json exists; else None."""
    path = output_dir / f"{doc_id}_result.json"
    try:
        data = json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        return None
    return {
        "doc_id": doc_id,
        "company_name": data.get("company_name") or doc_id,
        "ticker": (data.get("ticker") or "").upper(),
        "period_formatted": format_period(data.get("filing_period") or ""),
        "upload_date_display": _format_upload_dt(_upload_datetime(doc_id, output_dir)),
    }


# ---------- company page context ----------


def _build_company_context(ticker: str, filings: list[dict]) -> dict:
    enriched = []
    for f in filings:
        period_end = _parse_period_end(f.get("filing_period"))
        revenue_m = _parse_revenue_to_millions(f.get("revenue_current_quarter"))
        raw_period = f.get("filing_period") or ""
        upload_dt = _upload_datetime(f.get("doc_id"))
        enriched.append({
            "raw": f,
            "doc_id": f.get("doc_id"),
            "period": raw_period or "—",
            "period_formatted": format_period(raw_period) if raw_period else "—",
            "period_end": period_end,
            "upload_dt": upload_dt,
            "upload_date_display": _format_upload_dt(upload_dt),
            "doc_type": f.get("document_type") or "Form 10-Q",
            "revenue_display": f.get("revenue_current_quarter") or "—",
            "revenue_millions": revenue_m,
            "growth": f.get("revenue_growth_yoy") or "",
            "quarter_label": _quarter_label(period_end),
        })

    def _sort_key(item: dict):
        return (
            item["period_end"] or date.min,
            item["upload_dt"] or datetime.min,
            item["doc_id"] or "",
        )

    asc = sorted(enriched, key=_sort_key)
    desc = list(reversed(asc))

    revenues_with_val = [x["revenue_millions"] for x in asc if x["revenue_millions"] is not None]
    revenue_sum = sum(revenues_with_val) if revenues_with_val else None
    latest = asc[-1] if asc else None
    latest_growth = latest["growth"] if latest else ""

    upload_dts = [x["upload_dt"] for x in asc if x["upload_dt"] is not None]
    last_uploaded_dt = max(upload_dts) if upload_dts else None
    last_uploaded_display = _format_upload_dt(last_uploaded_dt)

    max_revenue = max(revenues_with_val) if revenues_with_val else 0.0
    y_max = _round_up_15(max_revenue) if max_revenue > 0 else 15.0
    y_labels = [y_max * frac for frac in (1.0, 0.75, 0.5, 0.25, 0.0)]

    bars = []
    for item in asc:
        rev_m = item["revenue_millions"]
        pct = (rev_m / y_max * 100.0) if (rev_m is not None and y_max > 0) else 0.0
        bars.append({
            "label": item["quarter_label"],
            "pct": pct,
            "revenue_display": item["revenue_display"],
        })

    company_name = latest["raw"].get("company_name") if latest else ticker.upper()

    latest_raw = latest["raw"] if latest else {}
    website_url = latest_raw.get("website")
    bio_full = latest_raw.get("company_bio") or ""
    bio_words = bio_full.split()
    bio_truncated = len(bio_words) > 20
    about = {
        "address": latest_raw.get("company_address") or "—",
        "phone": latest_raw.get("company_phone") or "—",
        "tax_id": latest_raw.get("tax_id") or "—",
        "incorporation": latest_raw.get("state_of_incorporation") or "—",
        "website_domain": _bare_domain(website_url),
        "website_href": _link_href(website_url),
        "bio_full": bio_full,
        "bio_preview": _bio_preview(bio_full, 20),
        "bio_truncated": bio_truncated,
    }

    stats_rows = []
    for item in desc:
        cost_info = _load_cost_info(item["doc_id"])
        stats_rows.append({
            "cost_display": _format_cost(cost_info.get("estimated_cost_usd")),
            "speed_display": _format_speed(cost_info.get("elapsed_seconds")),
            "period_formatted": item["period_formatted"],
        })

    return {
        "ticker": ticker.upper(),
        "company_name": company_name,
        "filing_count": len(filings),
        "last_uploaded_display": last_uploaded_display,
        "revenue_sum_display": _format_millions(revenue_sum),
        "latest_revenue_display": latest["revenue_display"] if latest else "—",
        "latest_growth": latest_growth,
        "rows": desc,
        "bars": bars,
        "y_labels": [_format_millions(v) for v in y_labels],
        "stats_rows": stats_rows,
        "about": about,
    }


# ---------- home page context ----------


def _build_home_context() -> dict:
    """Group filings by ticker for the companies list on /."""
    by_ticker: dict[str, list[dict]] = {}
    for f in _load_all_filings():
        ticker = (f.get("ticker") or "").upper().strip()
        if not ticker:
            continue
        by_ticker.setdefault(ticker, []).append(f)

    companies = []
    total = 0
    for ticker, filings in by_ticker.items():
        total += len(filings)

        latest_filing = None
        latest_filed_on = None
        latest_revenue = None
        for f in filings:
            filed_on = _parse_filing_date(f.get("filing_date"))
            if latest_filed_on is None or (filed_on is not None and filed_on > latest_filed_on):
                latest_filed_on = filed_on
                latest_filing = f
                latest_revenue = f.get("revenue_current_quarter") or "—"

        companies.append({
            "ticker": ticker,
            "company_name": (latest_filing or filings[0]).get("company_name") or ticker,
            "filing_count": len(filings),
            "last_filed_display": _format_filed_date(latest_filed_on),
            "last_filed_sort": latest_filed_on or date.min,
            "latest_revenue": latest_revenue or "—",
        })

    companies.sort(key=lambda c: c["last_filed_sort"], reverse=True)
    return {"companies": companies, "total_filings": total}


# ---------- routes ----------


@app.get("/", response_class=HTMLResponse)
def home(request: Request) -> HTMLResponse:
    return TEMPLATES.TemplateResponse(request, "home.html", _build_home_context())


@app.get("/company/{ticker}", response_class=HTMLResponse)
def company_page(request: Request, ticker: str) -> HTMLResponse:
    filings = _load_filings_for_ticker(ticker)
    if not filings:
        return TEMPLATES.TemplateResponse(
            request,
            "company.html",
            {"ticker": ticker.upper(), "empty": True},
        )

    context = _build_company_context(ticker, filings)
    context["empty"] = False
    return TEMPLATES.TemplateResponse(request, "company.html", context)


@app.post("/upload")
async def upload(
    request: Request,
    file: UploadFile,
    force: str | None = Form(default=None),
) -> Response:
    filename = file.filename or "filing.pdf"
    if not filename.lower().endswith(".pdf"):
        return TEMPLATES.TemplateResponse(
            request,
            "error.html",
            {"message": "Please upload a PDF file."},
            status_code=400,
        )

    raw_bytes = await file.read()
    if not raw_bytes:
        return TEMPLATES.TemplateResponse(
            request,
            "error.html",
            {"message": "Uploaded file is empty."},
            status_code=400,
        )

    # Duplicate-content detection: skip extraction entirely if this exact
    # PDF (by SHA-256 of the uploaded bytes) is already in data/raw/.
    if not force:
        upload_hash = _sha256_hex(raw_bytes)
        existing_doc_id = _existing_pdf_hashes().get(upload_hash)
        if existing_doc_id:
            existing = _lookup_existing_filing(existing_doc_id)
            return JSONResponse(
                status_code=409,
                content={
                    "duplicate": True,
                    "existing": existing or {"doc_id": existing_doc_id},
                },
            )

    sanitized = _sanitize_doc_id(filename)
    doc_id, _collided = _resolve_collision(sanitized, OUTPUT_DIR)

    try:
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        pdf_path = RAW_DIR / f"{doc_id}.pdf"
        pdf_path.write_bytes(raw_bytes)

        text = load_pdf_sliced(pdf_path)
        result, cost_info = extract(text)
        result.company_in_database = check_company_in_database(result.ticker, doc_id)

        result_dict = result.model_dump()
        (OUTPUT_DIR / f"{doc_id}_result.json").write_text(json.dumps(result_dict, indent=2))
        (OUTPUT_DIR / f"{doc_id}_cost.json").write_text(json.dumps(cost_info, indent=2))
        export_to_csv()
    except Exception as exc:  # noqa: BLE001 — surface any failure to the user
        return TEMPLATES.TemplateResponse(
            request,
            "error.html",
            {"message": f"Extraction failed: {exc}"},
            status_code=500,
        )

    ticker = (result.ticker or "").strip().upper()
    if not ticker:
        return TEMPLATES.TemplateResponse(
            request,
            "error.html",
            {"message": "Extraction succeeded but no ticker was found. Cannot route to a company page."},
            status_code=500,
        )

    return RedirectResponse(url=f"/company/{ticker.lower()}", status_code=303)


@app.post("/api/delete/{doc_id}")
def delete_filing(doc_id: str) -> Response:
    result_path = OUTPUT_DIR / f"{doc_id}_result.json"

    ticker = ""
    try:
        data = json.loads(result_path.read_text())
        ticker = (data.get("ticker") or "").strip().upper()
    except (json.JSONDecodeError, OSError):
        pass

    result_path.unlink(missing_ok=True)
    (OUTPUT_DIR / f"{doc_id}_cost.json").unlink(missing_ok=True)
    export_to_csv()

    if ticker and _load_filings_for_ticker(ticker):
        return RedirectResponse(url=f"/company/{ticker.lower()}", status_code=303)
    return RedirectResponse(url="/", status_code=303)


@app.get("/api/export/all.csv")
def export_all_csv() -> Response:
    csv_path = OUTPUT_DIR / "extractions.csv"
    if not csv_path.exists():
        # Generate it on demand if missing.
        if export_to_csv() is None:
            raise HTTPException(status_code=404, detail="No extractions to export yet.")
    body = csv_path.read_bytes()
    return Response(
        content=body,
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="extractions.csv"'},
    )


@app.get("/api/export/company/{ticker}.csv")
def export_company_csv(ticker: str) -> Response:
    rows = iter_csv_rows(ticker=ticker)
    if not rows:
        raise HTTPException(status_code=404, detail=f"No filings found for ticker {ticker.upper()}.")

    buf = io.StringIO()
    import csv as csv_module

    writer = csv_module.DictWriter(buf, fieldnames=CSV_COLUMNS, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow(row)

    filename = f"{ticker.lower()}_filings.csv"
    return Response(
        content=buf.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


def run() -> None:
    """Entrypoint for the `web` script."""
    import uvicorn

    uvicorn.run(
        "finance_document_analysis.web.app:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
    )
