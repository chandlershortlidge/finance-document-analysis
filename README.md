# 10-Q Extraction

Turns SEC 10-Q quarterly filings into structured records: identity, contact,
website, revenue across four periods with YoY growth, and a short company bio.
Ships with a CLI and a FastAPI web app for upload + browsing.

## Why

Built as a working demo for music publishing companies evaluating AI for
document operations. The real problem space is royalty statements, license
agreements, and distribution reports — stacks of unstructured PDFs the
business wants turned into structured tables and dashboards reliably enough
to run on. SEC 10-Qs are the stand-in: standardized enough to score against
ground truth, varied enough across companies to expose real failure modes
(heading variants, table flattening, page-header noise), and freely available
to test on.

What the demo shows end-to-end: drop a PDF in, the model returns a typed
record validated against a Pydantic schema, the record lands in a searchable
catalog with per-company metrics and per-filing extraction stats (cost,
speed), and the whole thing exports to CSV. Same shape would apply to any
domain where you need a stable schema across many similar-but-not-identical
documents.

## What it does

Drops a 10-Q PDF in, slices it down to the cover page + Item 2 MD&A +
consolidated income statement, then calls Claude with a strict Pydantic schema
and returns validated JSON. The web app lets you upload PDFs, see a company
detail view with metrics + revenue chart + per-filing extraction stats, and
export everything to CSV.

![NVIDIA company detail page: identity + bio, revenue metrics, quarterly revenue chart, filings table, and per-filing extraction cost/speed](docs/screenshots/company-nvda.png)

## Architecture

```
[10-Q PDF]
   │
   ├── load_pdf_sliced       ← section anchors (cover, MD&A, income statement)
   │
   ├── extract()             ← Claude call with Pydantic schema; retries on 429
   │
   ├── validate JSON         ← retry once with error context on validation fail
   │
   └── write _result.json + _cost.json
```

Two modules under `src/finance_document_analysis/`:

- `extractor.py` — the schema, the LLM call, section slicing, eval scoring, CSV export, CLI.
- `web/` — FastAPI app: routes, templates, static. Upload flow shares the extractor.

## Setup

```bash
uv sync
cp .env.example .env
# add your ANTHROPIC_API_KEY to .env
```

Default model is `claude-sonnet-4-6`. Override via `MODEL_NAME` in `.env`.

## Usage

### Web app (recommended)

```bash
uv run web
# http://localhost:8000
```

What you get:

- **Home** — drag/drop or click to upload a PDF; lists all companies in the library.
- **Upload flow** — sliced extraction (~12k input tokens), automatic redirect to the company page. Duplicate uploads (same SHA-256) trigger a modal showing the existing filing with Cancel / Upload anyway.
- **Company detail** (`/company/{ticker}`) — About card (address, phone, tax ID, incorporation, website, bio), metric cards (revenue sum, latest quarter, filing count, last uploaded), revenue chart, filings table with per-row delete, and an Extraction stats card showing per-filing cost and speed.
- **CSV export** — `/api/export/all.csv` and `/api/export/company/{ticker}.csv`.

### CLI

```bash
# Extract one PDF
uv run extract extract data/raw/<filing>.pdf

# Extract every PDF in data/raw/ that doesn't already have a _result.json
uv run extract extract-all

# Score outputs against ground truth files in data/eval/
uv run extract eval

# Regenerate data/outputs/extractions.csv from all _result.json files
uv run extract export-csv
```

## Results

Scored against ground truth on 3 filings under the current slicer (eval
suite in `data/eval/`):

| Filing | Score | Pct | Cost |
|---|---|---|---|
| Intuit Q2 FY2026 | 26/28 | 93% | $0.09 |
| Coca-Cola Q1 2026 | 26/28 | 93% | $0.07 |
| ServiceNow Q3 FY2026 | 28/28 | **100%** | $0.07 |
| **Overall** | **80/84** | **95%** | **$0.22** |

Both misses were valid extractions that didn't match strict truth-file forms. INTU returned the cover-page phrasing, KO returned the common-use name:

- **INTU `filing_period`** — model returned the cover-page form `"Quarter ended January 31, 2026"` instead of the truth file's `"Q2 fiscal 2026"`. Both are valid per the schema description.
- **KO `company_name`** — model returned `"Coca Cola Co"` instead of the truth file's `"The Coca-Cola Company"`. Same legal entity.

All identity, contact, website, and revenue fields (4 periods + YoY) extracted
correctly on all 3 filings. Bios landed at 196–219 words against the 150–250
target. Per-filing cost is ~58% lower than the v1-invoice full-text baseline
($0.22 vs $0.53) thanks to section slicing.

## Schema

17 fields on the Pydantic model (`ExtractionResult` in `extractor.py`):
identity (name, ticker, document_type, filing_period, filing_date), contact
(address, phone, tax_id, state_of_incorporation, website), revenue (current
quarter, prior-year quarter, current YTD, prior YTD, YoY growth), a
post-extraction `company_in_database` flag, and a 150–250 word `company_bio`.
The CSV export drops `company_in_database` for 16 columns; `filing_period` is
normalized to `Q{n} {YYYY}` to match the web display.

## Section slicing

`load_pdf_sliced(path)` cuts a 10-Q from ~140k chars (~35k tokens) down to
~50k chars (~12k tokens) by keeping only schema-relevant sections:

- **Cover page** (first 10k chars) — identity + contact + filing period.
- **Item 2 MD&A** (between Item 2 and Item 3 anchors) — YoY growth narrative and bio source.
- **Consolidated Statements of Income** (~3k chars from the heading) — the four revenue figures.

If any anchor fails to match, falls back to a larger raw slice for that
section. If the total comes in under 15k chars, the slicer falls back to the
truncated full document. Sliced extractions cost roughly **$0.06/filing** on
Sonnet, down from ~$0.14 on full text.

## Limitations

- **`filing_date` is unreliable.** The cover slice often doesn't contain the SEC submission date, and PDFs sourced from filings.assets.koyfin.com have a download timestamp on every page that the model sometimes picks up. Treat as best-effort.
- **PDF tables are flattened by pypdf.** Tabular financial data loses column/row context. Hasn't broken revenue extraction in practice on tech/SaaS/CPG filings but could on banks/insurers.
- **Slicer assumes a standard 10-Q.** Non-standard heading variants are handled (curly apostrophes, inverted "Qualitative and Quantitative", "Comprehensive Income" as the only income statement). 10-Ks and exotic structures hit the fallback path.
- **Rate-limit retry on 429.** `call_claude` reads the server's `retry-after` header and falls back to 60s / 120s / 240s on the 30k ITPM tier. Up to 3 retries.
- **Pricing constants are approximate** ($3 / $15 per Mtok). Ballpark only.
- **Single-file ingest.** No batch worker; everything synchronous.

## Decisions

See `DECISIONS.md` for the design log — including the v0 → v1 schema split,
the segment-field removal, the slicing rollout, and eval findings.
