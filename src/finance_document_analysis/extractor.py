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

MODEL_NAME = os.getenv("MODEL_NAME", "claude-sonnet-4-6")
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
