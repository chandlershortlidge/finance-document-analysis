# 10-Q Extraction MVP — v0 Implementation Plan

**Author:** Chandler
**Purpose:** Smallest possible proof that messy filings → structured JSON works, with distinctiveness baked into the schema and eval
**Target completion:** Tuesday EOD, Wednesday buffer
**Use case:** Confidence-builder for Friday interview (unstructured → structured pattern)

---

## 1. What this is (and isn't)

This is the **wedge version**. One extraction function, a tight schema, three filings, three manually-checked truth files, one eval score, one README.

**This is not:** a tool-use loop, a multi-extractor architecture, a service, a framework.

**Interview framing:** "I built a scoped prototype that turns messy filings into structured business intelligence, measured whether the extraction is actually distinctive or just well-formatted boilerplate, tracked cost, and identified where human review is still needed."

---

## 2. Definition of done

- [ ] 3 10-Q PDFs extract to valid JSON without crashing
- [ ] 3 ground-truth files exist and an eval score is produced
- [ ] Token cost logged per document
- [ ] Eval explicitly penalizes boilerplate, not just rewards correctness
- [ ] README explains what it does and what breaks
- [ ] `DECISIONS.md` records every meaningful choice

---

## 3. Architecture

```
[10-Q PDF] → [Text extraction] → [Claude call with schema] → [Validate JSON] → [Save + log cost]
                                                                    │
                                                                    └── retry once if invalid
```

The code defines the schema and provides the document text. The model fills the schema and flags uncertainty in a `confidence_notes` field. The schema descriptions do real work — they explicitly tell the model to avoid boilerplate and be specific to the business.

---

## 4. Tech stack

- Python 3.11
- uv (env + deps)
- anthropic SDK
- pypdf
- pydantic v2
- python-dotenv
- rich

Model: `claude-sonnet-4-5` (verify exact model string from Anthropic docs before first call; if uncertain, check `anthropic` SDK docs).

---

## 5. Phased execution

### Phase 0: Scaffolding

- [ ] `mkdir -p ~/projects/10q-mvp && cd ~/projects/10q-mvp`
- [ ] `git init`
- [ ] Create `.gitignore`:
  ```
  .venv/
  .env
  __pycache__/
  *.pyc
  data/raw/
  data/outputs/
  .DS_Store
  *.egg-info/
  ```
- [ ] `uv init --python 3.11 --package`
- [ ] Create directories:
  ```bash
  mkdir -p src data/raw data/outputs data/eval
  ```
- [ ] Final layout:
  ```
  10q-mvp/
  ├── src/
  │   └── extractor.py
  ├── data/
  │   ├── raw/
  │   ├── outputs/
  │   └── eval/
  ├── .env.example
  ├── .gitignore
  ├── pyproject.toml
  ├── README.md
  └── DECISIONS.md
  ```
- [ ] Initialize `DECISIONS.md` with the starter entries from Section 7 below
- [ ] First commit: `git add . && git commit -m "Initial scaffolding"`

### Phase 1: Dependencies and config

- [ ] `uv add anthropic pypdf pydantic python-dotenv rich`
- [ ] Create `.env.example`:
  ```
  ANTHROPIC_API_KEY=your_key_here
  MODEL_NAME=claude-sonnet-4-5
  ```
- [ ] Create real `.env` with the actual API key (do not commit)
- [ ] Verify `.env` is in `.gitignore`
- [ ] Smoke check:
  ```bash
  uv run python -c "import anthropic, pypdf, pydantic, dotenv, rich; print('all imports ok')"
  ```

### Phase 2: Schema definition

The schema has three layers of discipline:

1. **Required core financials** as a nested object with named fields. Nulls allowed only when a metric isn't disclosed (with a note explaining why).
2. **Business context** as a required field that forces the model to articulate the company's economic model — a guard against generic output.
3. **Risk factors and MD&A** with explicit instructions in field descriptions to exclude boilerplate.

Add to `src/extractor.py`:

```python
"""10-Q Extraction MVP — single-file implementation."""
from __future__ import annotations

import json
import os
import sys
import argparse
from pathlib import Path
from datetime import datetime, timezone

from anthropic import Anthropic
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from pypdf import PdfReader
from rich.console import Console
from rich.table import Table
from rich.panel import Panel

load_dotenv()

console = Console()

# --- Config ---

MODEL_NAME = os.getenv("MODEL_NAME", "claude-sonnet-4-5")
MAX_TOKENS = 4096
MAX_INPUT_CHARS = 300_000  # ~75k tokens, generous but bounded
RAW_DIR = Path("data/raw")
OUTPUT_DIR = Path("data/outputs")
EVAL_DIR = Path("data/eval")

# Pricing (USD per million tokens) — verify against current Anthropic pricing
PRICE_INPUT_PER_MTOK = 3.00
PRICE_OUTPUT_PER_MTOK = 15.00


# --- Schema ---

class CoreFinancials(BaseModel):
    """Standard financial metrics that an analyst always wants from a 10-Q.

    Use null only when the metric is genuinely not disclosed in this filing
    (e.g., a bank doesn't report gross margin the same way as a SaaS company).
    Add an entry to confidence_notes explaining any null."""
    model_config = ConfigDict(extra="forbid")

    revenue_current_period: str | None = Field(
        default=None,
        description="Total revenue/net sales for the current quarter, with units (e.g., '$94.9B')"
    )
    revenue_growth_yoy: str | None = Field(
        default=None,
        description="Year-over-year revenue growth as a percentage with direction (e.g., '+5.4%' or '-2.1%')"
    )
    revenue_growth_qoq: str | None = Field(
        default=None,
        description="Quarter-over-quarter revenue growth if disclosed/calculable"
    )
    gross_margin: str | None = Field(
        default=None,
        description="Gross margin as a percentage for the current period (e.g., '46.7%'). Null if not applicable to this business model."
    )
    operating_margin: str | None = Field(
        default=None,
        description="Operating margin as a percentage for the current period"
    )
    eps_diluted: str | None = Field(
        default=None,
        description="Diluted EPS for the current period with currency (e.g., '$1.65')"
    )
    eps_growth_yoy: str | None = Field(
        default=None,
        description="Year-over-year diluted EPS growth as a percentage"
    )
    operating_cash_flow: str | None = Field(
        default=None,
        description="Operating cash flow for the current period or YTD, with units and clarification of which"
    )


class MDABreakdown(BaseModel):
    """Structured summary of Management's Discussion and Analysis.

    Each field captures a specific aspect rather than collapsing all of MD&A
    into a single paragraph. Be concrete and quantitative where possible.
    Avoid boilerplate framing like 'the company continues to focus on growth.'"""
    model_config = ConfigDict(extra="forbid")

    results_of_operations: str = Field(
        description="2-3 sentences on the most important drivers of the period's results. Reference specific segments, products, or business lines that materially moved the numbers. Quantify where the filing does."
    )
    liquidity_and_capital: str = Field(
        description="1-2 sentences on cash position, debt, capital allocation (buybacks, dividends, M&A). Quote specific figures."
    )
    notable_changes: str = Field(
        description="1-2 sentences on anything materially different from the prior period — new segments, divestitures, accounting changes, large one-time items, guidance shifts."
    )
    forward_guidance: str | None = Field(
        default=None,
        description="Any forward-looking statements about future performance, expectations, or outlook. Null if none provided beyond standard forward-looking disclaimers."
    )


class ExtractionResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Identity
    company_name: str = Field(description="Legal name of the filing company")
    ticker: str | None = Field(default=None, description="Stock ticker symbol if identifiable")
    filing_period: str = Field(description="Fiscal period covered, e.g., 'Q2 fiscal 2026' or 'Quarter ended June 28, 2025'")
    filing_date: str | None = Field(default=None, description="Date the filing was submitted, if visible on the cover")

    # Business context — the boilerplate guard
    business_context: str = Field(
        description=(
            "2-3 sentences describing what this specific company does and how it makes money. "
            "This must be specific to this business — not generic phrases like 'technology company' or 'financial services firm'. "
            "An analyst reading this should be able to distinguish this company from a competitor in the same sector. "
            "Reference specific products, services, segments, customer types, or revenue streams as disclosed in the filing."
        )
    )

    # Financials
    core_financials: CoreFinancials = Field(
        description="Standard financial metrics. Use nulls when genuinely not disclosed and explain in confidence_notes."
    )
    additional_financial_highlights: list[str] = Field(
        default_factory=list,
        description=(
            "0-3 company-specific financial details beyond the core metrics — things that matter to this particular business "
            "but wouldn't appear in every 10-Q. Examples: segment-specific growth rates, ARR for SaaS companies, "
            "active user counts, net interest margin for banks, same-store sales for retailers, services attach rate. "
            "Skip generic items already in core_financials."
        ),
        max_length=5,
    )

    # Risk factors — boilerplate guard in description
    top_risk_factors: list[str] = Field(
        description=(
            "3-5 risk factors that are SPECIFIC to this company's business. "
            "EXCLUDE generic risks that appear in nearly every 10-Q such as: macroeconomic conditions, "
            "cybersecurity threats in general, foreign exchange exposure, general regulatory uncertainty, "
            "competition in general, attracting and retaining talent. "
            "INCLUDE risks tied to this company's specific products, markets, customer concentrations, "
            "regulatory regime, operational dependencies, or business model. "
            "Each entry should be 1-2 sentences and describe the risk in a way that would not equally apply to "
            "every other company in the S&P 500. If a risk only makes sense for this business, it's the right kind."
        ),
        min_length=3,
        max_length=5,
    )

    # MD&A — broken out
    mda: MDABreakdown = Field(description="Structured breakdown of MD&A section")

    # Self-reported uncertainty
    confidence_notes: list[str] = Field(
        default_factory=list,
        description=(
            "Any fields the model is uncertain about, information that was ambiguous or missing, "
            "or nulls in core_financials that need explanation. Be specific: name the field and the reason."
        )
    )
```

- [ ] Smoke check:
  ```bash
  uv run python -c "from src.extractor import ExtractionResult; import json; print(json.dumps(ExtractionResult.model_json_schema(), indent=2))"
  ```
  Should print the JSON schema.

### Phase 3: PDF loader

Add to `src/extractor.py`:

```python
# --- PDF loading ---

def load_pdf(path: Path) -> str:
    """Extract plain text from a PDF using pypdf. Truncate if very long."""
    reader = PdfReader(str(path))
    pages = []
    for page in reader.pages:
        try:
            pages.append(page.extract_text() or "")
        except Exception as e:
            console.print(f"[yellow]Warning: failed to extract page: {e}[/yellow]")
            pages.append("")

    text = "\n\n".join(pages)

    if len(text) > MAX_INPUT_CHARS:
        console.print(
            f"[yellow]Document is {len(text):,} chars; truncating to {MAX_INPUT_CHARS:,}[/yellow]"
        )
        text = text[:MAX_INPUT_CHARS]

    return text
```

- [ ] Smoke check (after Phase 4 puts a PDF in `data/raw/`):
  ```bash
  uv run python -c "from pathlib import Path; from src.extractor import load_pdf; t = load_pdf(next(Path('data/raw').glob('*.pdf'))); print(f'Loaded {len(t):,} chars'); print(t[:500])"
  ```

### Phase 4: Data acquisition

- [ ] Copy 3 10-Q PDFs from existing Koyfin saves into `data/raw/`
- [ ] Rename manually to `{TICKER}_{PERIOD}.pdf` format, e.g., `AAPL_Q3_2025.pdf`
- [ ] Pick from different industries (e.g., tech, financial, consumer) — variety helps stress-test the schema
- [ ] Open each PDF in a reader and verify text is selectable. If selection produces garbled text, swap that filing for the EDGAR original
- [ ] Confirm naming with `ls data/raw/`

### Phase 5: Extraction function

Add to `src/extractor.py`:

```python
# --- Extraction ---

SYSTEM_PROMPT = """You are an expert financial analyst extracting structured business intelligence from SEC 10-Q quarterly filings.

You will receive the full text of a 10-Q. Your job is to extract specific fields and return a JSON object that exactly matches the provided schema.

## Output rules

1. Return ONLY a single JSON object. No preamble, no markdown code fences, no commentary.
2. The JSON must validate against the schema exactly — no extra fields, no missing required fields.
3. For any field where you are uncertain or where the source is ambiguous, add a specific note to `confidence_notes` rather than guessing or inventing.

## Extraction philosophy

Your output should be useful to an analyst reading it without the filing in front of them. That means:

**Be specific to this company, not generic.** A 10-Q for a tax software company should read very differently from one for a bank or a chip manufacturer. If your output could equally describe any other company in the same sector, you have done the wrong job.

**Avoid 10-Q boilerplate.** Many sections of a 10-Q repeat language that appears in nearly every public filing — generic risk factor framing, standard forward-looking disclaimers, vague descriptions of competitive landscapes. These are not what we want. We want what is materially different and distinctive about this specific filing.

**Quantify where the filing quantifies.** If revenue grew, say by how much. If margins moved, give the direction and magnitude. Plain-language descriptions without numbers are weaker than the same description with numbers.

**Risk factors must pass a "specific to this business" test.** Ask: would this risk appear in a 10-Q for a completely different kind of company? If yes, it is probably boilerplate. Find the risks tied to this company's particular products, customer base, regulatory regime, or operational model.

**Core financials versus additional financial highlights.** The core_financials object captures the metrics every analyst wants: revenue, margins, EPS, cash flow. Use null only if a metric is genuinely not disclosed or genuinely doesn't apply to this business model — and explain that null in confidence_notes. The additional_financial_highlights list is for company-specific metrics that wouldn't appear in every 10-Q: things like ARR, segment growth, customer counts, attach rates, net interest margin. Do not duplicate core_financials items there.

**MD&A is broken into pieces.** Do not collapse all of MD&A into a single paragraph. Give results_of_operations its own focused summary, liquidity its own, notable changes its own. Each should be tight and quantitative.
"""


def build_user_prompt(filing_text: str) -> str:
    schema_json = json.dumps(ExtractionResult.model_json_schema(), indent=2)
    return f"""Extract structured data from the 10-Q filing below.

Return a JSON object matching this schema exactly:

{schema_json}

10-Q filing text:

<filing>
{filing_text}
</filing>

Return only the JSON object."""


def call_claude(client: Anthropic, user_prompt: str, retry_context: str | None = None) -> tuple[str, dict]:
    """Make a single Claude API call. Returns (response_text, usage_dict)."""
    messages = [{"role": "user", "content": user_prompt}]
    if retry_context:
        messages.append({
            "role": "user",
            "content": f"Your previous response failed validation with this error:\n\n{retry_context}\n\nReturn a corrected JSON object that validates against the schema. Return only the JSON object."
        })

    response = client.messages.create(
        model=MODEL_NAME,
        max_tokens=MAX_TOKENS,
        system=SYSTEM_PROMPT,
        messages=messages,
    )

    text = response.content[0].text
    usage = {
        "input_tokens": response.usage.input_tokens,
        "output_tokens": response.usage.output_tokens,
    }
    return text, usage


def parse_json_response(text: str) -> dict:
    """Parse JSON from response, handling potential code fences defensively."""
    text = text.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines)
    return json.loads(text)


def extract(filing_text: str) -> tuple[ExtractionResult, dict]:
    """Run extraction. Returns (result, cost_info). Retries once on validation failure."""
    client = Anthropic()
    user_prompt = build_user_prompt(filing_text)

    total_input_tokens = 0
    total_output_tokens = 0

    # First attempt
    response_text, usage = call_claude(client, user_prompt)
    total_input_tokens += usage["input_tokens"]
    total_output_tokens += usage["output_tokens"]

    try:
        parsed = parse_json_response(response_text)
        result = ExtractionResult.model_validate(parsed)
    except (json.JSONDecodeError, ValidationError) as e:
        console.print(f"[yellow]First attempt failed validation: {e}[/yellow]")
        console.print("[yellow]Retrying once...[/yellow]")

        # Retry with error context
        response_text, usage = call_claude(client, user_prompt, retry_context=str(e))
        total_input_tokens += usage["input_tokens"]
        total_output_tokens += usage["output_tokens"]

        try:
            parsed = parse_json_response(response_text)
            result = ExtractionResult.model_validate(parsed)
        except (json.JSONDecodeError, ValidationError) as e2:
            # Final fallback: return partial with failure note
            console.print(f"[red]Retry also failed: {e2}[/red]")
            result = ExtractionResult(
                company_name="EXTRACTION_FAILED",
                filing_period="UNKNOWN",
                business_context="Extraction failed after retry.",
                core_financials=CoreFinancials(),
                top_risk_factors=["EXTRACTION_FAILED"] * 3,
                mda=MDABreakdown(
                    results_of_operations="Extraction failed.",
                    liquidity_and_capital="Extraction failed.",
                    notable_changes="Extraction failed.",
                ),
                confidence_notes=[f"Validation failed twice: {e2}", f"Raw response: {response_text[:500]}"],
            )

    cost_usd = (
        total_input_tokens * PRICE_INPUT_PER_MTOK / 1_000_000
        + total_output_tokens * PRICE_OUTPUT_PER_MTOK / 1_000_000
    )

    cost_info = {
        "input_tokens": total_input_tokens,
        "output_tokens": total_output_tokens,
        "estimated_cost_usd": round(cost_usd, 4),
        "model": MODEL_NAME,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

    return result, cost_info
```

### Phase 6: CLI

Add to `src/extractor.py`:

```python
# --- CLI ---

def get_doc_id(pdf_path: Path) -> str:
    """Derive a document id from the filename, e.g., AAPL_Q3_2025."""
    return pdf_path.stem


def run_extract_one(pdf_path: Path) -> None:
    console.print(f"\n[bold]Extracting:[/bold] {pdf_path.name}")

    text = load_pdf(pdf_path)
    console.print(f"  Loaded {len(text):,} chars")

    result, cost_info = extract(text)

    doc_id = get_doc_id(pdf_path)
    result_path = OUTPUT_DIR / f"{doc_id}_result.json"
    cost_path = OUTPUT_DIR / f"{doc_id}_cost.json"

    result_path.write_text(json.dumps(result.model_dump(), indent=2))
    cost_path.write_text(json.dumps(cost_info, indent=2))

    console.print(Panel.fit(
        f"[green]Company:[/green] {result.company_name}\n"
        f"[green]Period:[/green] {result.filing_period}\n"
        f"[green]Context:[/green] {result.business_context[:120]}...\n"
        f"[green]Risks:[/green] {len(result.top_risk_factors)} extracted\n"
        f"[green]Confidence notes:[/green] {len(result.confidence_notes)}\n"
        f"[green]Cost:[/green] ${cost_info['estimated_cost_usd']:.4f} "
        f"({cost_info['input_tokens']:,} in / {cost_info['output_tokens']:,} out)",
        title=doc_id,
    ))


def run_extract_all() -> None:
    pdfs = sorted(RAW_DIR.glob("*.pdf"))
    if not pdfs:
        console.print("[red]No PDFs found in data/raw/[/red]")
        sys.exit(1)
    for pdf in pdfs:
        run_extract_one(pdf)


def score_document(doc_id: str, truth: dict, result: dict) -> tuple[int, int]:
    """Score a single document on a 0/1/2 rubric per field.

    Mirrors the LangSmith correctness rubric pattern from the capstone, but
    adds checks for distinctiveness (business_context keywords) and boilerplate
    penalties (risk factors flagged as generic)."""
    console.print(f"\n[bold]Scoring {doc_id}[/bold]")
    table = Table()
    table.add_column("Check")
    table.add_column("Score")
    table.add_column("Notes")

    score = 0
    possible = 0

    # 1. Identity fields
    for field in ["company_name", "ticker", "filing_period"]:
        if field not in truth:
            continue
        possible += 2
        truth_val = (truth[field] or "").strip().lower()
        result_val = (result.get(field) or "").strip().lower()
        if not truth_val:
            continue
        if truth_val == result_val:
            field_score = 2
            note = "exact match"
        elif truth_val in result_val or result_val in truth_val:
            field_score = 1
            note = "partial match"
        else:
            field_score = 0
            note = f"expected '{truth_val}', got '{result_val}'"
        score += field_score
        table.add_row(field, str(field_score), note)

    # 2. Business context — must reference company-specific keywords
    if "business_context_keywords" in truth:
        possible += 2
        context_text = (result.get("business_context") or "").lower()
        matched = [kw for kw in truth["business_context_keywords"] if kw.lower() in context_text]
        if len(matched) >= 2:
            ctx_score = 2
            note = f"matched {len(matched)} keywords: {matched}"
        elif len(matched) == 1:
            ctx_score = 1
            note = f"matched 1 keyword: {matched}"
        else:
            ctx_score = 0
            note = f"matched 0 keywords from {truth['business_context_keywords']}"
        score += ctx_score
        table.add_row("business_context", str(ctx_score), note)

    # 3. Core financials presence
    core = result.get("core_financials") or {}
    cf_truth = truth.get("core_financials", {})
    for key, requirement in cf_truth.items():
        if key.endswith("_must_be_present"):
            field = key.removesuffix("_must_be_present")
            possible += 2
            val = core.get(field)
            if val:
                cf_score = 2
                note = f"present: {val}"
            else:
                cf_score = 0
                note = "missing"
            score += cf_score
            table.add_row(f"core.{field}", str(cf_score), note)
        elif key.endswith("_must_contain"):
            field = key.removesuffix("_must_contain")
            possible += 2
            val = (core.get(field) or "").lower()
            required = [r.lower() for r in requirement]
            matched = [r for r in required if r in val]
            if len(matched) == len(required):
                cf_score = 2
            elif matched:
                cf_score = 1
            else:
                cf_score = 0
            score += cf_score
            table.add_row(f"core.{field}", str(cf_score), f"matched {matched}/{required}")
        elif key.endswith("_must_have_sign"):
            field = key.removesuffix("_must_have_sign")
            possible += 2
            val = (core.get(field) or "")
            has_sign = "+" in val or "-" in val or "increase" in val.lower() or "decrease" in val.lower()
            cf_score = 2 if has_sign else 0
            score += cf_score
            table.add_row(f"core.{field}", str(cf_score), f"signed direction: {has_sign}")

    # 4. Distinctive risk factors
    if "distinctive_risk_keywords" in truth:
        risks = [r.lower() for r in result.get("top_risk_factors", [])]
        for keyword_group in truth["distinctive_risk_keywords"]:
            possible += 2
            group_lower = [k.lower() for k in keyword_group]
            best = 0
            for risk in risks:
                matches = sum(1 for k in group_lower if k in risk)
                if matches == len(group_lower):
                    best = 2
                    break
                elif matches >= 1:
                    best = max(best, 1)
            score += best
            table.add_row(f"risk_distinct[{'+'.join(keyword_group)}]", str(best), "")

    # 5. Boilerplate penalty
    if "boilerplate_risk_patterns" in truth:
        risks = [r.lower() for r in result.get("top_risk_factors", [])]
        boilerplate_hits = 0
        for pattern in truth["boilerplate_risk_patterns"]:
            for risk in risks:
                if pattern.lower() in risk:
                    boilerplate_hits += 1
                    break
        # penalty: lose 1 point per boilerplate hit, up to 3 points
        penalty = min(boilerplate_hits, 3)
        if penalty > 0:
            score -= penalty
            table.add_row("[red]boilerplate_penalty[/red]", f"-{penalty}", f"{boilerplate_hits} boilerplate risks detected")

    # 6. Additional highlights specificity
    if "additional_highlights_should_include_keywords" in truth:
        possible += 2
        highlights_text = " ".join(result.get("additional_financial_highlights", [])).lower()
        matched = [kw for kw in truth["additional_highlights_should_include_keywords"] if kw.lower() in highlights_text]
        if matched:
            hl_score = 2 if len(matched) >= 2 else 1
        else:
            hl_score = 0
        score += hl_score
        table.add_row("additional_highlights", str(hl_score), f"matched: {matched}")

    console.print(table)
    return score, possible


def run_eval() -> None:
    """Compare extraction outputs to ground truth and print a scored report."""
    truth_files = sorted(EVAL_DIR.glob("*_truth.json"))
    if not truth_files:
        console.print("[red]No truth files found in data/eval/[/red]")
        sys.exit(1)

    total_score = 0
    total_possible = 0

    summary_table = Table(title="Eval Summary")
    summary_table.add_column("Document")
    summary_table.add_column("Score")
    summary_table.add_column("Pct")

    for truth_path in truth_files:
        doc_id = truth_path.stem.replace("_truth", "")
        result_path = OUTPUT_DIR / f"{doc_id}_result.json"
        if not result_path.exists():
            console.print(f"[yellow]Skipping {doc_id}: no result found[/yellow]")
            continue

        truth = json.loads(truth_path.read_text())
        result = json.loads(result_path.read_text())

        doc_score, doc_possible = score_document(doc_id, truth, result)
        total_score += doc_score
        total_possible += doc_possible

        pct = (doc_score / doc_possible * 100) if doc_possible else 0
        summary_table.add_row(doc_id, f"{doc_score}/{doc_possible}", f"{pct:.0f}%")

    console.print(summary_table)
    overall_pct = (total_score / total_possible * 100) if total_possible else 0
    console.print(f"\n[bold]Overall: {total_score}/{total_possible} ({overall_pct:.0f}%)[/bold]")


def main() -> None:
    parser = argparse.ArgumentParser(description="10-Q extraction MVP")
    sub = parser.add_subparsers(dest="command", required=True)

    extract_one = sub.add_parser("extract", help="Extract a single PDF")
    extract_one.add_argument("pdf_path", type=Path)

    sub.add_parser("extract-all", help="Extract all PDFs in data/raw/")
    sub.add_parser("eval", help="Run eval against ground truth files")

    args = parser.parse_args()

    if args.command == "extract":
        run_extract_one(args.pdf_path)
    elif args.command == "extract-all":
        run_extract_all()
    elif args.command == "eval":
        run_eval()


if __name__ == "__main__":
    main()
```

- [ ] Smoke check end-to-end:
  ```bash
  uv run python -m src.extractor extract data/raw/<your_filing>.pdf
  ```
- [ ] Then run on all 3:
  ```bash
  uv run python -m src.extractor extract-all
  ```

### Phase 7: Ground truth and eval

For each of the 3 filings, manually create a truth file. The truth file is not a perfect copy of the expected output — it's a **test specification**. Each entry is something the eval can check.

Open each PDF and identify:
- The company's distinctive business model (what keywords would prove the model understood it)
- 2-3 risk factors that are clearly specific to this company (not generic)
- Generic boilerplate patterns you want the eval to penalize
- The core financial metrics that should be present

Example `data/eval/INTU_Q2_2026_truth.json`:

```json
{
  "company_name": "Intuit Inc.",
  "ticker": "INTU",
  "filing_period": "Q2 fiscal 2026",
  "business_context_keywords": [
    "tax",
    "quickbooks",
    "small business",
    "credit karma",
    "turbotax"
  ],
  "core_financials": {
    "revenue_current_period_must_contain": ["$", "billion"],
    "revenue_growth_yoy_must_have_sign": true,
    "operating_margin_must_be_present": true,
    "eps_diluted_must_be_present": true
  },
  "distinctive_risk_keywords": [
    ["tax", "seasonal"],
    ["irs", "filing", "deadline"],
    ["small business", "smb"]
  ],
  "boilerplate_risk_patterns": [
    "cybersecurity",
    "macroeconomic",
    "foreign exchange",
    "attract and retain"
  ],
  "additional_highlights_should_include_keywords": [
    "online ecosystem",
    "tax",
    "credit karma"
  ]
}
```

Field meanings:
- `business_context_keywords`: words that should appear in the model's `business_context` for it to count as actually understanding the business
- `core_financials.*_must_be_present`: simple presence check
- `*_must_contain`: keywords that should appear in the field value
- `*_must_have_sign`: requires a directional indicator (+/-, increase/decrease)
- `distinctive_risk_keywords`: each entry is a list of keywords that, together, identify a *specific* risk factor for this company. At least one risk in the output should contain all keywords from at least one group.
- `boilerplate_risk_patterns`: keywords whose presence is a *negative* signal. The eval subtracts points for these.
- `additional_highlights_should_include_keywords`: at least one company-specific metric should reference this company's actual business

Build truth files for all 3 filings. Budget 20-30 minutes per file (you're identifying what's distinctive, not just transcribing).

- [ ] Create 3 truth files in `data/eval/`
- [ ] Run:
  ```bash
  uv run python -m src.extractor eval
  ```
- [ ] Review per-document tables and overall score
- [ ] Note specific failures and observations in `DECISIONS.md` under a new "Findings" section

### Phase 8: Documentation

- [ ] Write `README.md`:

```markdown
# 10-Q Extraction MVP

Extracts structured business intelligence from SEC 10-Q quarterly filings using Claude,
with explicit checks for distinctiveness rather than just well-formatted output.

## What it does

Reads a 10-Q PDF, calls Claude with a strict Pydantic schema, returns validated JSON
covering company identity, business context, core financials (revenue, margins, EPS,
cash flow), company-specific financial highlights, distinctive risk factors, and a
structured MD&A summary. Tracks token cost per extraction.

The schema and prompt explicitly push the model away from boilerplate. The eval
harness penalizes generic risk factors and rewards extraction that captures what
makes this specific company distinctive.

## Architecture

```
[10-Q PDF] → [Text extraction] → [Claude call with schema] → [Validate JSON] → [Save + log cost]
                                                                    │
                                                                    └── retry once if invalid
```

## Setup

```bash
git clone <repo>
cd 10q-mvp
uv sync
cp .env.example .env
# add your ANTHROPIC_API_KEY to .env
```

## Usage

```bash
# Extract one filing
uv run python -m src.extractor extract data/raw/AAPL_Q3_2025.pdf

# Extract all filings in data/raw/
uv run python -m src.extractor extract-all

# Run eval against ground truth in data/eval/
uv run python -m src.extractor eval
```

## Results

[Fill in after running eval — actual scores per document, total token cost,
boilerplate hits, observations]

## Limitations

[Fill in honestly after building. Examples of the shape:
- pypdf flattens tables, so financial figures occasionally miss context
- No section-aware chunking; very long filings may lose detail mid-document
- Eval is keyword-based and will produce some false positives and negatives
- confidence_notes are model-reported and not independently verified
- Pricing constants are approximate; not billing-grade]

## Decisions

See `DECISIONS.md` for design choices and tradeoffs.
```

- [ ] Final commit: `git add . && git commit -m "v0 MVP complete"`

---

## 6. Pitfalls Claude Code should know about

These are concrete things that will probably trip up an LLM agent building this. Address proactively:

1. **The `claude-sonnet-4-5` model string may need updating.** If the first API call returns a 404 or "invalid model" error, check the Anthropic SDK or docs for the current model string. Do not silently fall back to an older model.

2. **`response.content[0].text` assumes a text-first response.** Correct for a no-tools call, but if Claude Code adds tool use later, this needs to filter to text blocks.

3. **JSON parsing may fail even with explicit instructions.** The retry handler exists for this. Do not add a second retry — if it fails twice, log it and move on.

4. **pypdf's `extract_text()` can return `None` or raise on some pages.** The loader wraps each page in try/except for this reason. Do not remove this defensively.

5. **The eval is intentionally simple.** Keyword matching for distinctive risks, keyword presence for boilerplate. It will produce some false positives and false negatives. That's fine for v0 — the point is directional signal, not precision. Do not over-engineer this into semantic similarity scoring.

6. **Do not commit `data/raw/` or `data/outputs/`.** Both are gitignored. Truth files in `data/eval/` are committed.

7. **`uv run python -m src.extractor` requires `src/__init__.py`.** `uv init --package` should create it; if module imports fail, check that it exists (empty is fine).

8. **Pricing constants are approximate.** For ballpark cost tracking only. Not billing-grade.

9. **The fallback `ExtractionResult` in the extract function requires all required nested objects.** If Claude Code edits this, ensure CoreFinancials and MDABreakdown still instantiate cleanly.

---

## 7. DECISIONS.md starter content

```
# Decisions Log

## 2026-05-15 — Direct SDK over LangGraph or tool-use loop
Reason: MVP scope; want to validate the extraction pattern before adding orchestration.
Tradeoff: No multi-step reasoning or branching.
Revisit if: Single-call extraction quality is consistently poor on certain section types.

## 2026-05-15 — Single Pydantic schema, schema-driven extraction
Reason: Controllable, debuggable, easy to eval against. Model fills slots rather than deciding what to extract.
Tradeoff: Less flexible than open-ended extraction.
Revisit if: The fixed schema misses information that matters to the use case.

## 2026-05-15 — Start with 3 filings, not 10
Reason: Prove the pipeline before scaling the dataset.
Tradeoff: Limited industry coverage.
Revisit if: 3 work cleanly and there's time before Friday.

## 2026-05-15 — One file (extractor.py), not a package layout
Reason: v0. Refactor when there's a reason to.
Tradeoff: Will need restructuring if this grows.
Revisit if: File exceeds ~400 lines or multiple people would work on it.

## 2026-05-15 — No section splitting in v0
Reason: Send the whole document and let the model navigate. Cheaper to validate than to build.
Tradeoff: Higher token cost per call, possible quality degradation on long filings.
Revisit if: Eval shows specific section-related failures.

## 2026-05-15 — Manual file naming for v0
Reason: 3 files, takes seconds. Automated naming requires EDGAR metadata lookup or PDF parsing.
Tradeoff: Doesn't scale beyond ~20 files.
Revisit if: Ingesting filings programmatically or at volume.

## 2026-05-15 — No deployment
Reason: Local CLI is enough for the interview.
Tradeoff: Not demoable as a service.
Revisit if: Friday goes well and they want a live demo.

## 2026-05-15 — Schema enforces distinctiveness, not just structure
Reason: Loose field descriptions let the model satisfy the schema with boilerplate.
Required core_financials (with nulls allowed), required business_context, and risk
factor descriptions that explicitly call out boilerplate patterns. Eval also
penalizes generic risks rather than only rewarding correct ones.
Tradeoff: More verbose schema, longer prompts, slightly higher token cost.
Revisit if: Schema becomes prescriptive in ways that break on non-standard filings.

## 2026-05-15 — Core financials allow nulls with explanation
Reason: Banks, insurers, REITs report differently. Forcing values would cause hallucination.
Tradeoff: Need to check confidence_notes to understand why something is null.
Revisit if: Sector-specific schemas become necessary.

## 2026-05-15 — MD&A broken into structured sub-fields
Reason: A single paragraph collapses too much. Sub-fields force the model to address
results, liquidity, and notable changes separately.
Tradeoff: More fields to validate; some filings may have weak content for some sub-fields.
Revisit if: Sub-field structure feels artificial for certain industries.

## 2026-05-15 — Crude eval (keyword matching + boilerplate penalty)
Reason: Directional signal, not precision. Aligns with capstone's 0/1/2 rubric pattern.
The boilerplate penalty is the key innovation — rewards distinctive extraction
and punishes filling slots with generic content.
Tradeoff: Will produce some false positives and negatives.
Revisit if: Eval results don't match human judgment on inspection.
```

---

## 8. Budget

- **Per-document target:** under $0.30 per extraction
- **Total dev + eval API spend:** under $10
- **Time:** 3-4 focused hours for code, plus ~1 hour for truth files. If approaching 6 total, stop and reassess.

---

## 9. After v0 works

Only if v0 ships and there's time before Friday:

- Expand to 10 filings
- Add section-aware chunking if eval shows it's needed
- Try a tool-use variant on one document for comparison — concrete talking point: "I tried both. Single call was sufficient. Tool use would matter if I needed X."

Do not start v1 until v0 ships.

---

## 10. Why this matters for Friday

With a loose schema, the interview story is "I extracted structured data from messy filings." That's fine but it's roughly what anyone with API access could claim.

With this schema and eval, the story becomes: "I built a system that extracts structured business intelligence, AND I measured whether the extraction is actually distinctive or just well-formatted boilerplate. The eval explicitly penalizes generic outputs. That distinction matters because the same problem in your domain — pulling structured rights data from publishing contracts — has the same failure mode. A system that confidently produces wrong but plausible-looking structured data is worse than no system, because it gets trusted."

That second story is a senior-level framing of the work. The schema and eval changes are what make it true rather than aspirational.
