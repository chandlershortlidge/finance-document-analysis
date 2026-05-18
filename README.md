# 10-Q Extraction (v1-invoice)

Turns SEC 10-Q quarterly filings into a single CSV row per filing — identity,
contact, segments, revenue across four periods, and a short company bio.

## What it does

Reads a 10-Q PDF, calls Claude with a strict Pydantic schema, returns validated JSON
covering company identity (name, ticker, address, tax ID, incorporation state), document
type and period, business segments, revenue across four periods with YoY growth, a
database-presence flag, and a company bio. Exports all extractions to a single CSV for
spreadsheet use.

The v0 analyst-shaped schema (distinctiveness checks, boilerplate penalty, MD&A
breakdown) is preserved in git history. See `DECISIONS.md` for why v1 strips it down.

## Architecture

```
[10-Q PDF] → [Text extraction] → [Claude call with schema] → [Validate JSON] → [Save + log cost]
                                                                    │
                                                                    └── retry once if invalid
```

Single Python file: `src/finance_document_analysis/extractor.py`. No orchestration framework,
no tool-use loop, no chunking. The schema does most of the work — Pydantic field descriptions
encode anti-boilerplate instructions that the model sees directly.

## Setup

```bash
uv sync
cp .env.example .env
# add your ANTHROPIC_API_KEY to .env
```

Default model is `claude-sonnet-4-6`. Override via the `MODEL_NAME` env var.

## Usage

```bash
# Extract one filing
uv run python -m finance_document_analysis.extractor extract data/raw/<filing>.pdf

# Extract all filings in data/raw/ (skips any with existing _result.json,
# sleeps 200s between calls to clear the 30k ITPM rolling window after a
# ~75k-token filing)
uv run python -m finance_document_analysis.extractor extract-all

# Run eval against ground truth files in data/eval/
uv run python -m finance_document_analysis.extractor eval

# Export all *_result.json in data/outputs/ to a single CSV (1 row per filing,
# 17 columns; business_segments joined with semicolons)
uv run python -m finance_document_analysis.extractor export-csv
```

The `extract` shell shortcut also works thanks to `pyproject.toml`'s `[project.scripts]`:
`uv run extract extract-all` / `uv run extract eval` / `uv run extract export-csv`.

## Results

Tested on 3 filings spanning tech, SaaS, and CPG (v1-invoice schema):

| Filing | Score | Pct | Cost |
|---|---|---|---|
| Intuit Q2 FY2026 | 28/30 | 93% | $0.24 |
| Coca-Cola Q1 2026 | 30/30 | 100% | $0.16 |
| ServiceNow Q3 2025 | 28/30 | 93% | $0.12 |
| **Overall** | **86/90** | **96%** | **$0.53** |

Two lost points, both expected:
- **INTU `filing_period`** — model returned the literal cover-page form
  "Quarter ended January 31, 2026" instead of "Q2 fiscal 2026". Truth-file rigidity,
  not an extraction bug.
- **NOW `business_segments`** — ServiceNow formally operates as a single segment, so
  the model returned `[]`. The schema description (`"Empty list if reported as a single
  segment"`) is doing what it says.

All revenue fields (4 periods + YoY) populated correctly on all 3 filings. All identity
and contact fields (address, phone, EIN, state of incorporation) extracted from cover
pages. Bios all landed in the 197-205 word range. See `DECISIONS.md` for the v0 Findings
section, preserved for context on the distinctiveness/boilerplate methodology that v1
dropped.

## Limitations

- **PDF tables are flattened by pypdf** — financial figures occasionally lose their
  column/row context. None of the 3 test filings hit this, but a filing heavy on tabular
  data (banks, insurers) likely will.
- **No section-aware chunking** — the whole document goes in one call. Truncation kicks
  in at 300k chars (~75k tokens); the largest test filing (INTU at 284k chars) fit
  without truncation but a long 10-K-style document would lose the back end.
- **Single-segment filings score 0/2 on `business_segments`** — companies that report
  as a single operating segment (like ServiceNow) return `[]`, which fails the
  keyword check. Working as designed for the schema, but visible in the eval as a
  permanent -2.
- **Filing-period normalization is the model's choice** — the schema accepts either
  "Q2 fiscal 2026" or "Quarter ended January 31, 2026" as valid; the eval scores
  exact/substring match, so a truth file written one way can mark the other 0.
- **Pricing constants are approximate** ($3 / $15 per Mtok). For ballpark cost tracking
  only, not billing-grade.
- **Rate limiting** — at the 30k input-tokens-per-minute tier, a single ~75k-token
  filing leaves the rolling window below water for ~150s. The CLI sleeps 200s between
  consecutive `extract-all` calls to compensate.

## Decisions

See `DECISIONS.md` for design choices, tradeoffs, and the Findings section from
running the eval.
