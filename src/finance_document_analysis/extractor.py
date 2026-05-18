"""10-Q Extraction MVP — single-file implementation."""
from __future__ import annotations

import json
import os
import sys
import time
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

MODEL_NAME = os.getenv("MODEL_NAME", "claude-sonnet-4-6")
MAX_TOKENS = 4096
MAX_INPUT_CHARS = 300_000  # ~75k tokens, generous but bounded
RAW_DIR = Path("data/raw")
OUTPUT_DIR = Path("data/outputs")
EVAL_DIR = Path("data/eval")

# Sleep between consecutive extract calls so a single 50-80k-token filing
# doesn't push the rolling 30k-tokens/min ITPM limit on the next call.
RATE_LIMIT_COOLDOWN_S = 75

# Pricing (USD per million tokens) — verify against current Anthropic pricing
PRICE_INPUT_PER_MTOK = 3.00
PRICE_OUTPUT_PER_MTOK = 15.00


# --- Schema ---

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
        max_length=2000,
    )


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


# --- Extraction ---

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
                document_type="UNKNOWN",
                filing_period="UNKNOWN",
                company_bio=f"Extraction failed after retry: {e2}. Raw response: {response_text[:500]}",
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


# --- CLI ---

def get_doc_id(pdf_path: Path) -> str:
    """Derive a document id from the filename, e.g., AAPL_Q3_2025."""
    return pdf_path.stem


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


def run_extract_one(pdf_path: Path) -> None:
    console.print(f"\n[bold]Extracting:[/bold] {pdf_path.name}")

    text = load_pdf(pdf_path)
    console.print(f"  Loaded {len(text):,} chars")

    result, cost_info = extract(text)
    doc_id = get_doc_id(pdf_path)
    result.company_in_database = check_company_in_database(result.ticker, doc_id)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    result_path = OUTPUT_DIR / f"{doc_id}_result.json"
    cost_path = OUTPUT_DIR / f"{doc_id}_cost.json"

    result_path.write_text(json.dumps(result.model_dump(), indent=2))
    cost_path.write_text(json.dumps(cost_info, indent=2))

    console.print(Panel.fit(
        f"[green]Company:[/green] {result.company_name} ({result.ticker or 'no ticker'})\n"
        f"[green]Period:[/green] {result.filing_period}\n"
        f"[green]Segments:[/green] {len(result.business_segments)} ({', '.join(result.business_segments[:3])}{'...' if len(result.business_segments) > 3 else ''})\n"
        f"[green]Revenue (current Q):[/green] {result.revenue_current_quarter or 'n/a'}\n"
        f"[green]Bio length:[/green] {len(result.company_bio.split())} words\n"
        f"[green]In database:[/green] {result.company_in_database}\n"
        f"[green]Cost:[/green] ${cost_info['estimated_cost_usd']:.4f} "
        f"({cost_info['input_tokens']:,} in / {cost_info['output_tokens']:,} out)",
        title=doc_id,
    ))


def run_extract_all() -> None:
    pdfs = sorted(RAW_DIR.glob("*.pdf"))
    if not pdfs:
        console.print("[red]No PDFs found in data/raw/[/red]")
        sys.exit(1)

    pending = []
    for pdf in pdfs:
        result_path = OUTPUT_DIR / f"{get_doc_id(pdf)}_result.json"
        if result_path.exists():
            console.print(f"[dim]Skip {pdf.name}: result already exists at {result_path}[/dim]")
        else:
            pending.append(pdf)

    if not pending:
        console.print("[yellow]All PDFs already extracted. Delete files in data/outputs/ to re-run.[/yellow]")
        return

    for i, pdf in enumerate(pending):
        if i > 0:
            console.print(f"[dim]Sleeping {RATE_LIMIT_COOLDOWN_S}s to respect ITPM rate limit...[/dim]")
            time.sleep(RATE_LIMIT_COOLDOWN_S)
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
