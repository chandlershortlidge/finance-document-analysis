# 10-Q Extraction — v1-invoice (Demo Version)

**Author:** Chandler
**Purpose:** Replacement schema and pipeline focused on the demo. Invoice-shaped output, one row per filing, exported to CSV. The shipped v0 stays in git history as a separate artifact; this is the version you actually show.
**Target completion:** 2-3 hours
**Use case:** "Watch this thing take names and numbers from a document and put them in a CSV." Non-technical demo.

---

## 1. What this is

A focused replacement of the v0 schema. v0 was analyst-shaped (distinctiveness eval, boilerplate penalty, MD&A breakdown). v1-invoice is invoice-shaped: identity, segments, headline financials, company bio. One row per filing in a CSV.

### Adds vs v0

- CSV export as the primary output
- Invoice-style identity fields (address, phone, tax ID, etc.)
- Period-paired revenue figures (current Q, prior-year Q, current YTD, prior YTD, YoY growth)
- `company_in_database` boolean
- `company_bio` field (≤250 words)
- Business segments

### Removes vs v0

- `business_context` field
- `top_risk_factors` field and its boilerplate-penalty eval
- `mda` nested object and all sub-fields
- `confidence_notes` field
- All non-revenue financial metrics (EPS, margins, operating cash flow) — revenue is the only headline number
- The full eval scoring complexity — presence checks only, no distinctiveness scoring

### Why this is a replacement, not a patch

The v0 schema and eval were built around narrative content (risks, MD&A) that the demo audience doesn't care about. Keeping those fields would mean extracting and validating data nobody will see. Cleaner to strip the schema down to what the demo actually uses.

The v0 work isn't lost — it ships in git history, and the schema-design lessons (distinctiveness, boilerplate detection, structured decomposition) transfer to any future schema. It just isn't part of this demo.

---

## 2. Definition of done

- [ ] New schema replaces the old one in `src/extractor.py`
- [ ] All 3 filings re-extract cleanly under the new schema
- [ ] `company_in_database` flag populates correctly (post-extraction)
- [ ] CSV export produces a single file with 17 columns and 3 rows
- [ ] Eval simplified to presence checks; new truth files match the new schema
- [ ] README and DECISIONS.md updated
- [ ] Demo dry run: open the CSV in a spreadsheet viewer, confirm it reads cleanly left-to-right

---

## 3. Schema

```python
class ExtractionResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Identity (left side of CSV)
    company_name: str = Field(description="Legal name of the filing company")
    ticker: str | None = Field(default=None, description="Stock ticker symbol if identifiable")
    document_type: str = Field(description="Type of document, e.g., 'Form 10-Q'. Take from document header.")
    filing_period: str = Field(description="Fiscal period covered, e.g., 'Q1 fiscal 2026' or 'Quarter ended January 31, 2026'")
    filing_date: str | None = Field(default=None, description="Date the filing was submitted, if visible on the cover")

    # Contact / location
    company_address: str | None = Field(
        default=None,
        description="Registered principal executive office address as listed on the cover page. Single line, including city/state/zip."
    )
    company_phone: str | None = Field(
        default=None,
        description="Registrant's telephone number with area code, as listed on the cover page."
    )
    tax_id: str | None = Field(
        default=None,
        description="IRS Employer Identification Number (EIN), formatted XX-XXXXXXX. Equivalent to VAT/tax ID in other jurisdictions."
    )
    state_of_incorporation: str | None = Field(
        default=None,
        description="State or jurisdiction of incorporation as listed on the cover page (e.g., 'Delaware')."
    )

    # Segments
    business_segments: list[str] = Field(
        default_factory=list,
        description=(
            "Named operating segments the company reports under, verbatim. "
            "Examples: ['Subscription', 'Professional services'] for ServiceNow; "
            "['Bottling Investments', 'Concentrate Operations'] for Coca-Cola. "
            "Empty list if reported as a single segment."
        ),
        max_length=10,
    )

    # Revenue (the only financial metric, four periods + growth)
    revenue_current_quarter: str | None = Field(
        default=None,
        description="Total revenue for the current quarter, with units (e.g., '$4,651M' or '$4.65B'). Use the form the filing uses."
    )
    revenue_prior_year_quarter: str | None = Field(
        default=None,
        description="Total revenue for the same quarter in the prior year (year-over-year comparison)."
    )
    revenue_ytd_current: str | None = Field(
        default=None,
        description="Year-to-date revenue for the current fiscal year through the end of this quarter."
    )
    revenue_ytd_prior: str | None = Field(
        default=None,
        description="Year-to-date revenue for the prior fiscal year through the comparable quarter."
    )
    revenue_growth_yoy: str | None = Field(
        default=None,
        description="Year-over-year revenue growth percentage with direction (e.g., '+19.2%'). Extract as the filing states it; do not calculate."
    )

    # System flag (set post-extraction, not by model)
    company_in_database: bool = Field(
        default=False,
        description=(
            "True if other filings from this company (matched by ticker) exist in the local outputs directory. "
            "Set programmatically after extraction; the model should leave it as default."
        )
    )

    # Company bio (last field, gives context to non-finance readers)
    company_bio: str = Field(
        description=(
            "A 150-250 word description of what this company does, written for someone unfamiliar with the company. "
            "Cover: what business the company is in, how it makes money, who its customers are, "
            "and any defining facts about its market position or operations. "
            "Use information from the filing itself (business description, MD&A, segment information). "
            "Plain prose, no bullet points. Be specific to this company, not generic."
        ),
        max_length=2000,  # ~250 words at average word length, generous ceiling
    )
```

That's 17 fields, all flat (no nesting except the list). Maps directly to 17 CSV columns.

---

## 4. Phased execution

### Phase A: Replace the schema

- [ ] Open `src/extractor.py`
- [ ] Remove `CoreFinancials`, `MDABreakdown`, and `FilingIdentity` classes if present (latter was a v0.5 addition that may not have shipped — check git)
- [ ] Replace `ExtractionResult` with the schema above
- [ ] Update `SYSTEM_PROMPT` — see Phase B
- [ ] Smoke check: `uv run python -c "from src.extractor import ExtractionResult; import json; print(list(ExtractionResult.model_json_schema()['properties'].keys()))"` should print 17 field names.

### Phase B: Update the system prompt

Replace `SYSTEM_PROMPT` with:

```python
SYSTEM_PROMPT = """You are an extraction system that converts SEC 10-Q quarterly filings into structured records suitable for a business document database.

You will receive the full text of a 10-Q. Return a single JSON object matching the provided schema exactly. No preamble, no markdown code fences, no commentary.

## Field guidance

**Identity and contact fields** are on the cover page (typically pages 1-2). Extract these directly without paraphrasing. Use null only when a field is genuinely missing or illegible.

**document_type** comes from the filing header — typically 'Form 10-Q'.

**business_segments** is the list of named operating segments. Take the names verbatim from the segment information section. Do not invent segments or merge related ones. Empty list if the company reports as a single segment.

**Revenue fields** require finding the income statement, which presents current quarter, prior-year quarter, current YTD, and prior YTD as columns. Extract all four. Use the same units the filing uses (M for millions, B for billions). For revenue_growth_yoy, extract the percentage if the filing states it explicitly (typically in MD&A); do not calculate it from the dollar amounts.

**company_bio** is a 150-250 word description of the company written for a reader unfamiliar with it. Use the filing's business description and MD&A as your sources. Be specific to this company — what they actually do, how they make money, who their customers are. Avoid generic phrases like 'leading provider' or 'innovative technology company'. Plain prose, no bullet points.

**company_in_database** is set automatically by code after extraction. Leave it at its default (false). Do not attempt to populate it.

## General rules

- Return only valid JSON matching the schema.
- Use null for fields genuinely not present in the filing.
- Do not invent or hallucinate values.
- For string fields with units, preserve the filing's notation (e.g., '$4,651M' not '$4.651B').
"""
```

### Phase C: Add the database-check function

If this wasn't shipped in v0.5, add to `src/extractor.py`:

```python
def check_company_in_database(ticker: str | None, doc_id: str, output_dir: Path = OUTPUT_DIR) -> bool:
    """Return True if other *_result.json files in output_dir share this ticker."""
    if not ticker:
        return False
    ticker_upper = ticker.upper()
    for result_path in output_dir.glob("*_result.json"):
        if result_path.stem.replace("_result", "") == doc_id:
            continue
        try:
            data = json.loads(result_path.read_text())
            other_ticker = (data.get("ticker") or "").upper()
            if other_ticker == ticker_upper:
                return True
        except (json.JSONDecodeError, OSError):
            continue
    return False
```

Wire into `run_extract_one` after the extraction call:

```python
result, cost_info = extract(text)
doc_id = get_doc_id(pdf_path)
result.company_in_database = check_company_in_database(result.ticker, doc_id)
```

### Phase D: Replace the eval

The eval simplifies to presence checks plus a few targeted content checks. Replace `score_document` with:

```python
def score_document(doc_id: str, truth: dict, result: dict) -> tuple[int, int]:
    """Simple presence-based eval. Each required field scores 2 if populated correctly,
    1 if partial, 0 if missing or wrong."""
    console.print(f"\n[bold]Scoring {doc_id}[/bold]")
    table = Table()
    table.add_column("Field")
    table.add_column("Score")
    table.add_column("Notes")

    score = 0
    possible = 0

    # Identity exact-or-substring match
    for field in ["company_name", "ticker", "document_type", "filing_period"]:
        if field not in truth:
            continue
        possible += 2
        truth_val = (truth[field] or "").strip().lower()
        result_val = (str(result.get(field) or "")).strip().lower()
        if not truth_val:
            continue
        if truth_val == result_val:
            field_score = 2
            note = "exact"
        elif truth_val in result_val or result_val in truth_val:
            field_score = 1
            note = "partial"
        else:
            field_score = 0
            note = f"expected '{truth_val}', got '{result_val}'"
        score += field_score
        table.add_row(field, str(field_score), note)

    # Contact / identity presence (just check they extracted, not exact match)
    for field in ["company_address", "company_phone", "tax_id", "state_of_incorporation"]:
        if not truth.get(f"{field}_required", False):
            continue
        possible += 2
        val = result.get(field)
        score += 2 if val else 0
        table.add_row(field, "2" if val else "0", "present" if val else "missing")

    # Revenue fields presence
    for field in ["revenue_current_quarter", "revenue_prior_year_quarter", "revenue_ytd_current", "revenue_ytd_prior", "revenue_growth_yoy"]:
        if not truth.get(f"{field}_required", False):
            continue
        possible += 2
        val = result.get(field)
        score += 2 if val else 0
        table.add_row(field, "2" if val else "0", f"present: {val}" if val else "missing")

    # Business segments keyword check
    if "business_segments_must_contain_keywords" in truth:
        possible += 2
        segments_text = " ".join(result.get("business_segments", [])).lower()
        matched = [kw for kw in truth["business_segments_must_contain_keywords"] if kw.lower() in segments_text]
        if matched:
            seg_score = 2
            note = f"matched: {matched}"
        else:
            seg_score = 0
            note = f"no match in {result.get('business_segments', [])}"
        score += seg_score
        table.add_row("business_segments", str(seg_score), note)

    # Company bio: presence + keyword check + length sanity
    if "company_bio_must_contain_keywords" in truth:
        possible += 2
        bio = (result.get("company_bio") or "").lower()
        word_count = len(bio.split())
        matched = [kw for kw in truth["company_bio_must_contain_keywords"] if kw.lower() in bio]
        # Score 2 if at least 2 keywords match AND word count in range
        # Score 1 if only one condition is met
        # Score 0 if neither
        keywords_ok = len(matched) >= 2
        length_ok = 100 <= word_count <= 300
        if keywords_ok and length_ok:
            bio_score = 2
            note = f"length {word_count}, matched {matched}"
        elif keywords_ok or length_ok:
            bio_score = 1
            note = f"length {word_count}, matched {matched}"
        else:
            bio_score = 0
            note = f"length {word_count}, matched {matched}"
        score += bio_score
        table.add_row("company_bio", str(bio_score), note)

    console.print(table)
    return score, possible
```

Eval is now genuinely simple. No boilerplate penalty, no distinctiveness check. The only content checks are: business_segments keyword presence, and company_bio keyword + length.

### Phase E: New truth files

Replace existing truth files with the simpler format. Example `data/eval/INTU_Q2_2026_truth.json`:

```json
{
  "company_name": "Intuit Inc.",
  "ticker": "INTU",
  "document_type": "Form 10-Q",
  "filing_period": "Q2 fiscal 2026",
  "company_address_required": true,
  "company_phone_required": true,
  "tax_id_required": true,
  "state_of_incorporation_required": true,
  "revenue_current_quarter_required": true,
  "revenue_prior_year_quarter_required": true,
  "revenue_ytd_current_required": true,
  "revenue_ytd_prior_required": true,
  "revenue_growth_yoy_required": true,
  "business_segments_must_contain_keywords": ["consumer", "small business", "credit karma"],
  "company_bio_must_contain_keywords": ["tax", "quickbooks", "small business", "credit karma", "turbotax"]
}
```

- [ ] Rewrite all 3 truth files in this format
- [ ] Keep them simpler than the v0 versions — this eval is about whether the fields populated, not whether the content was distinctive

### Phase F: CSV export

Add to `src/extractor.py`:

```python
def export_to_csv(output_dir: Path = OUTPUT_DIR) -> Path:
    """Read all *_result.json files in output_dir and write a single CSV.

    One row per filing, columns in display order (identity left, financials right,
    bio last). business_segments joined as a semicolon-separated string."""
    import csv as csv_module  # avoid name collision

    rows = []
    for result_path in sorted(output_dir.glob("*_result.json")):
        data = json.loads(result_path.read_text())
        # Flatten business_segments list into a semicolon-separated string for CSV
        segments = data.get("business_segments") or []
        data["business_segments"] = "; ".join(segments)
        rows.append(data)

    if not rows:
        console.print("[red]No result files found to export[/red]")
        return None

    columns = [
        "company_name", "ticker", "document_type", "filing_period", "filing_date",
        "company_address", "company_phone", "tax_id", "state_of_incorporation",
        "business_segments",
        "revenue_current_quarter", "revenue_prior_year_quarter",
        "revenue_ytd_current", "revenue_ytd_prior", "revenue_growth_yoy",
        "company_in_database",
        "company_bio",
    ]

    csv_path = output_dir / "extractions.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv_module.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    console.print(f"[green]Wrote {len(rows)} rows to {csv_path}[/green]")
    return csv_path
```

Add CLI subcommand:

```python
# In main()
sub.add_parser("export-csv", help="Export all extractions to a single CSV")

# In the dispatch block
elif args.command == "export-csv":
    export_to_csv()
```

- [ ] Implement the function
- [ ] Add the subcommand
- [ ] Smoke check: `uv run python -m src.extractor export-csv` after re-extracting, open the CSV in a spreadsheet viewer

### Phase G: Re-run everything

- [ ] Delete old outputs: `rm data/outputs/*_result.json data/outputs/*_cost.json` (or back up first if you want to compare)
- [ ] Re-extract: `uv run python -m src.extractor extract-all`
- [ ] Confirm `company_in_database` is `false` for all three (no duplicate tickers)
- [ ] Run eval: `uv run python -m src.extractor eval`
- [ ] Export CSV: `uv run python -m src.extractor export-csv`
- [ ] Open the CSV. The demo moment: does this look like a clean tabular record of three filings to a non-finance person?

### Phase H: Documentation

- [ ] Update README "What it does" to reflect the new schema:
  ```
  Reads a 10-Q PDF, calls Claude with a strict Pydantic schema, returns validated JSON
  covering company identity (name, ticker, address, tax ID, incorporation state), document
  type and period, business segments, revenue across four periods with YoY growth, a
  database-presence flag, and a company bio. Exports all extractions to a single CSV for
  spreadsheet use.
  ```
- [ ] Add DECISIONS.md entries (see Section 6)
- [ ] Update usage examples to include `export-csv`
- [ ] Commit: `git add . && git commit -m "v1-invoice: replace schema with invoice-shaped extraction + CSV export"`

---

## 5. Pitfalls for Claude Code

1. **The 250-word bio may run long.** The schema allows up to 2000 chars but the prompt says 150-250 words. If bios consistently exceed 300 words, tighten the prompt. Don't lower the schema cap — that would just cause validation failures.

2. **`document_type` should be 'Form 10-Q' for all three filings.** If the model writes '10-Q' or 'Quarterly Report,' substring matching in the eval will handle it. Don't tighten to exact match.

3. **Revenue notation will vary.** The example screenshot shows '$3,872' (millions implicit from column header). The model should add the unit suffix (M) when extracting. If a value comes back as '$3,872' without units, that's still extractable downstream but worth flagging.

4. **company_in_database stays false during the first extraction pass.** All three filings are different companies. To demo the flag actually working, drop a second filing from one of the same companies into `data/raw/` after the first extract-all completes, then re-extract just that one filing. The flag should flip to true.

5. **The CSV will have one long bio column.** That's fine. Most spreadsheet viewers will wrap or truncate it. Don't try to format it specially — let the viewer handle display.

6. **`extrasaction="ignore"` in DictWriter** handles cases where a result JSON has extra fields the CSV doesn't expect. Safer than letting it error.

7. **Don't commit the CSV.** Add `data/outputs/extractions.csv` to `.gitignore` (or rely on the existing `data/outputs/` gitignore rule).

8. **The eval will produce a lower percentage than v0's 93%.** That's expected. v0's eval rewarded distinctiveness — this one only rewards presence. The total possible points are different, so the percentages aren't directly comparable. Don't tune to match v0's number.

---

## 6. DECISIONS.md additions

```
## 2026-05-18 — v1-invoice: replaced schema with demo-focused fields
Reason: The v0 schema was analyst-shaped (distinctiveness eval, MD&A breakdown, risk
factors). The demo audience is non-technical and the demo story is "watch this turn a
PDF into a CSV row." Narrative fields don't serve that story. v1-invoice strips the
schema down to identity + segments + revenue + bio.
Tradeoff: Lose the boilerplate-detection and distinctiveness measurement story that
made v0 interesting as engineering. v0 remains in git history.
Revisit if: A future audience wants the analyst-style depth.

## 2026-05-18 — Single CSV, semicolon-separated segments
Reason: One file is easier to demo than three. A semicolon-separated string in the
business_segments column preserves the data in a single cell without making the viewer
open multiple files.
Tradeoff: Can't sort or filter by segment.
Revisit if: Demo audience asks to slice by segment.

## 2026-05-18 — Revenue is the only headline financial metric
Reason: Non-finance audience doesn't need EPS or margins to understand the system.
Revenue across four periods plus growth percentage already tells the time-series story.
Tradeoff: A finance-savvy viewer might want more.
Revisit if: A future demo asks for fuller financial coverage.

## 2026-05-18 — Eval simplified to presence checks
Reason: The interesting eval design (boilerplate penalty, distinctiveness scoring) was
tied to fields we're no longer extracting. With the new schema, presence is the right
question — did the fields populate correctly?
Tradeoff: Less interesting eval methodology. The v0 eval design is preserved in git
history.
Revisit if: Returning to narrative-content extraction.

## 2026-05-18 — Company bio at 150-250 words
Reason: With business_context and MD&A breakdown removed, the bio is the only context
the CSV gives a reader about what the company actually does. 2-3 sentences (v0's
business_context length) would be too thin for that role.
Tradeoff: One long-text column in the CSV.
Revisit if: Bio length causes display problems in the demo.
```

---

## 7. Budget

- **API spend:** ~$0.50 for re-extracting all 3 filings under the new schema. New schema is shorter, so per-doc cost may drop slightly.
- **Time:** 2-3 hours, weighted toward the schema/prompt rewrite and truth file rewrite.

---

## 8. After v1-invoice

The natural next steps now that the demo schema is settled:

- Drop a second filing from one of the same companies to demonstrate `company_in_database` flipping to true
- Add 2-3 more companies to the CSV so the demo shows more than three rows (more compelling visual)
- If anyone asks, the Streamlit dashboard from the v1 plan is still the obvious next move — and now the dashboard would display this clean schema instead of the more complex v0 one

Don't pre-plan beyond that. The demo is the demo.
