# 10-Q Extraction MVP

Extracts structured business intelligence from SEC 10-Q quarterly filings using Claude,
with explicit checks for distinctiveness rather than just well-formatted output.

## What it does

Reads a 10-Q PDF, calls Claude with a strict Pydantic schema, returns validated JSON
covering company identity, business context, core financials (revenue, margins, EPS,
cash flow), company-specific financial highlights, distinctive risk factors, and a
structured MD&A summary. Tracks token cost per extraction.

The schema and prompt explicitly push the model away from boilerplate. The eval harness
penalizes generic risk factors and rewards extraction that captures what makes this
specific company distinctive — not "this is a SaaS company that faces competition", but
"ServiceNow has a single federal channel partner representing 30% of A/R and an active
DOJ investigation tied to the Army CIO hiring."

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
# sleeps 75s between calls to respect 30k ITPM rate limit)
uv run python -m finance_document_analysis.extractor extract-all

# Run eval against ground truth files in data/eval/
uv run python -m finance_document_analysis.extractor eval
```

The `extract` shell shortcut also works thanks to `pyproject.toml`'s `[project.scripts]`:
`uv run extract extract-all` / `uv run extract eval`.

## Results

Tested on 3 filings spanning tech, SaaS, and CPG:

| Filing | Score | Pct | Cost |
|---|---|---|---|
| Intuit Q2 FY2026 | 26/28 | 93% | $0.27 |
| Coca-Cola Q1 2026 | 26/28 | 93% | $0.19 |
| ServiceNow Q3 2025 | 26/28 | 93% | $0.15 |
| **Overall** | **78/84** | **93%** | **$0.61** |

The model passes `business_context` 6/6 keywords on every doc and gets 12/15 distinctive
risk-factor groups at 2/2. Lost points come from genuine model gaps (KO never surfaced
Pillar 2 / global minimum tax; NOW swapped self-hosted-revenue-mix for FX hedging
between runs — temperature variability) and one boilerplate-vocabulary penalty on INTU
that's arguably fair (model used "macroeconomic" inside an otherwise-INTU-specific
QuickBooks Capital lending risk).

See `DECISIONS.md` for the full Findings section, including which first-pass losses
were truth-file looseness (4 of 13) vs real model failures (3 of 13).

## Limitations

- **PDF tables are flattened by pypdf** — financial figures occasionally lose their
  column/row context. None of the 3 test filings hit this, but a filing heavy on tabular
  data (banks, insurers) likely will.
- **No section-aware chunking** — the whole document goes in one call. Truncation kicks
  in at 300k chars (~75k tokens); the largest test filing (INTU at 284k chars) fit
  without truncation but a long 10-K-style document would lose the back end.
- **`top_risk_factors` capped at 5** — when the model has 7-10 distinctive risks to
  choose from, the "5th" risk varies across runs. A filing-by-filing eval can punish
  the model for picking a different valid risk than the truth file expected.
- **Substring-based eval** — distinctive-risk scoring uses keyword groups; the
  boilerplate penalty fires on any substring presence. Both miss the difference between
  "this risk IS generic" and "this risk USES a generic word inside an otherwise specific
  point". An LLM-as-judge would catch the nuance.
- **Pricing constants are approximate** ($3 / $15 per Mtok). For ballpark cost tracking
  only, not billing-grade.
- **`confidence_notes` are model-reported and not independently verified.** The model
  was honest in our test runs (flagged calculated-vs-disclosed margins, missing
  prior-quarter data) but a less-aligned model could under-report uncertainty.
- **Rate limiting** — at the 30k input-tokens-per-minute tier, single large filings
  (INTU was 79k tokens) can clear the per-minute budget alone. The CLI sleeps 75s
  between consecutive `extract-all` calls to compensate.

## Decisions

See `DECISIONS.md` for design choices, tradeoffs, and the Findings section from
running the eval.
