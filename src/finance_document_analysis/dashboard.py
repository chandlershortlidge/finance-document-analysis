"""Streamlit dashboard for the 10-Q extraction system.

Browse extractions in a table + detail view, or upload a new filing
and run extraction through the UI.

Run: uv run streamlit run src/finance_document_analysis/dashboard.py
"""
from __future__ import annotations

import json
import re
import tempfile
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from finance_document_analysis.extractor import (
    OUTPUT_DIR,
    check_company_in_database,
    export_to_csv,
    extract,
    load_pdf,
)

SEGMENT_TRUNCATE_CHARS = 40


st.set_page_config(
    page_title="10-Q Extraction Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data
def load_filings(output_dir: Path = OUTPUT_DIR) -> list[dict]:
    """Load every *_result.json in output_dir, attaching its doc_id."""
    filings = []
    for result_path in sorted(output_dir.glob("*_result.json")):
        try:
            data = json.loads(result_path.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        data["doc_id"] = result_path.stem.removesuffix("_result")
        filings.append(data)
    return filings


def _truncate(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 1].rstrip() + "…"


def _table_dataframe(filings: list[dict]) -> pd.DataFrame:
    """Project the table-visible columns from raw filing dicts."""
    rows = []
    for f in filings:
        segments = "; ".join(f.get("business_segments") or [])
        rows.append({
            "Company": f.get("company_name") or "",
            "Ticker": f.get("ticker") or "",
            "Period": f.get("filing_period") or "",
            "Document Type": f.get("document_type") or "",
            "Revenue (Current Q)": f.get("revenue_current_quarter") or "",
            "YoY Growth": f.get("revenue_growth_yoy") or "",
            "Segments": _truncate(segments, SEGMENT_TRUNCATE_CHARS),
            "In Database": bool(f.get("company_in_database")),
        })
    return pd.DataFrame(rows)


def render_sidebar() -> str:
    """Render the sidebar nav and limitations panel. Returns the selected view."""
    st.sidebar.title("10-Q Extraction")
    view = st.sidebar.radio(
        "View",
        options=["Browse Extractions", "Upload New Filing"],
        index=0,
        label_visibility="collapsed",
    )

    with st.sidebar.expander("Limitations", expanded=False):
        st.markdown(
            "- pypdf flattens tables; some financial figures may miss context\n"
            "- No section-aware chunking; very long filings may lose detail\n"
            "- Eval scoring is presence-based, not semantic\n"
            "- Tested on US large-cap 10-Q filings; behavior on other document types is unknown\n"
            "- Pricing estimates are approximate, not billing-grade"
        )

    return view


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


def _labeled(label: str, value: str | None) -> None:
    """Render a label + value pair using markdown."""
    st.markdown(f"**{label}**  \n{value if value else '_—_'}")


def render_detail_card(filing: dict) -> None:
    company = filing.get("company_name") or "Unknown"
    period = filing.get("filing_period") or "Unknown period"
    st.subheader(f"{company} — {period}")

    # 1. Identity section — 3 columns
    col_a, col_b, col_c = st.columns(3)
    with col_a:
        _labeled("Company name", filing.get("company_name"))
        _labeled("Ticker", filing.get("ticker"))
        _labeled("Document type", filing.get("document_type"))
    with col_b:
        _labeled("Filing period", filing.get("filing_period"))
        _labeled("Filing date", filing.get("filing_date"))
        _labeled("State of incorporation", filing.get("state_of_incorporation"))
    with col_c:
        _labeled("Address", filing.get("company_address"))
        _labeled("Phone", filing.get("company_phone"))
        _labeled("Tax ID (EIN)", filing.get("tax_id"))

    st.divider()

    # 2. Revenue chart + YoY metric
    st.markdown("### Revenue")
    revenue_fields = [
        ("Current Q", filing.get("revenue_current_quarter")),
        ("Prior Year Q", filing.get("revenue_prior_year_quarter")),
        ("Current YTD", filing.get("revenue_ytd_current")),
        ("Prior YTD", filing.get("revenue_ytd_prior")),
    ]
    parsed = [(label, raw, _parse_revenue_to_millions(raw)) for label, raw in revenue_fields]
    chartable = [(label, val) for label, _raw, val in parsed if val is not None]

    chart_col, metric_col = st.columns([2, 1])
    with chart_col:
        if len(chartable) == len(parsed):
            chart_df = pd.DataFrame(
                {"Revenue ($M)": [val for _label, val in chartable]},
                index=[label for label, _val in chartable],
            )
            st.bar_chart(chart_df, width="stretch")
        else:
            st.caption("Revenue values couldn't be parsed for charting; showing raw text.")
            for label, raw, _val in parsed:
                _labeled(label, raw)
    with metric_col:
        st.metric(
            label="Current quarter",
            value=filing.get("revenue_current_quarter") or "—",
            delta=filing.get("revenue_growth_yoy") or None,
        )
        if any(val is None for _label, _raw, val in parsed):
            st.caption("Chart units: millions. Some values fell back to text.")
        else:
            st.caption("Chart units: millions.")

    st.divider()

    # 3. Business context
    segments = filing.get("business_segments") or []
    if segments:
        st.markdown("### Business segments")
        st.markdown("\n".join(f"- {s}" for s in segments))
    else:
        st.markdown("### Business segments")
        st.caption("This filing reports as a single operating segment.")

    bio = filing.get("company_bio") or ""
    if bio:
        with st.expander("Company description", expanded=False):
            st.write(bio)

    if filing.get("company_in_database"):
        st.info("Other filings from this company exist in the database.")


def render_browse() -> None:
    header_left, header_right = st.columns([6, 1])
    with header_left:
        st.title("Browse Extractions")
        st.caption("Read-only view of all filings extracted to data/outputs/.")
    with header_right:
        if st.button("Refresh", width="stretch"):
            load_filings.clear()
            st.rerun()

    filings = load_filings()
    if not filings:
        st.warning("No extractions found in data/outputs/. Use the Upload New Filing view to add one.")
        return

    st.metric("Filings in database", len(filings))

    df = _table_dataframe(filings)
    st.dataframe(
        df,
        hide_index=True,
        width="stretch",
        column_config={
            "Company": st.column_config.TextColumn("Company", width="medium"),
            "Ticker": st.column_config.TextColumn("Ticker", width="small"),
            "Period": st.column_config.TextColumn("Period", width="medium"),
            "Document Type": st.column_config.TextColumn("Doc Type", width="small"),
            "Revenue (Current Q)": st.column_config.TextColumn("Revenue (Q)", width="small"),
            "YoY Growth": st.column_config.TextColumn("YoY", width="small"),
            "Segments": st.column_config.TextColumn(
                "Segments",
                width="medium",
                help="Up to first 40 characters. Full list in the detail view.",
            ),
            "In Database": st.column_config.CheckboxColumn(
                "In DB",
                help="True if another filing in this database shares the same ticker.",
            ),
        },
    )

    st.markdown("### Detail view")
    options = {
        f["doc_id"]: f"{f.get('company_name', '?')} — {f.get('filing_period', '?')}"
        for f in filings
    }
    selected_doc = st.selectbox(
        "Select a filing",
        options=list(options.keys()),
        format_func=lambda doc_id: options[doc_id],
    )
    if selected_doc:
        selected_filing = next(f for f in filings if f["doc_id"] == selected_doc)
        render_detail_card(selected_filing)


_DOC_ID_SANITIZE = re.compile(r"[^a-zA-Z0-9._-]+")


def _sanitize_doc_id(name: str) -> str:
    """Normalize a candidate doc_id: drop extension, replace spaces/special chars."""
    stem = Path(name).stem
    sanitized = _DOC_ID_SANITIZE.sub("-", stem).strip("-")
    return sanitized or "filing"


def _resolve_collision(doc_id: str, output_dir: Path) -> tuple[str, bool]:
    """If doc_id_result.json exists, append a timestamp suffix. Returns (final, collided)."""
    if not (output_dir / f"{doc_id}_result.json").exists():
        return doc_id, False
    suffix = datetime.now().strftime("_%Y%m%dT%H%M%S")
    return f"{doc_id}{suffix}", True


def _run_upload_extraction(uploaded_bytes: bytes, doc_id: str) -> tuple[dict, dict]:
    """Save PDF -> load text -> extract -> set db flag -> write outputs -> regen CSV.

    Returns (result_dict, cost_info). Raises on failure (caller shows st.error)."""
    with st.status("Extracting...", expanded=True) as status:
        st.write("Saving PDF...")
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(uploaded_bytes)
            tmp_path = Path(tmp.name)

        try:
            st.write("Loading text...")
            text = load_pdf(tmp_path)

            st.write("Calling Claude...")
            result, cost_info = extract(text)

            st.write("Validating result...")
            result.company_in_database = check_company_in_database(result.ticker, doc_id)

            st.write("Writing outputs...")
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            result_path = OUTPUT_DIR / f"{doc_id}_result.json"
            cost_path = OUTPUT_DIR / f"{doc_id}_cost.json"
            result_dict = result.model_dump()
            result_path.write_text(json.dumps(result_dict, indent=2))
            cost_path.write_text(json.dumps(cost_info, indent=2))
            export_to_csv()

            status.update(label="Done!", state="complete")
        finally:
            tmp_path.unlink(missing_ok=True)

    result_dict["doc_id"] = doc_id
    return result_dict, cost_info


def render_upload() -> None:
    st.title("Upload New Filing")
    st.caption("Upload a 10-Q PDF; the result is extracted and added to the database.")

    uploaded = st.file_uploader("Choose a PDF", type=["pdf"], accept_multiple_files=False)

    if uploaded is not None:
        size_kb = len(uploaded.getvalue()) / 1024
        st.write(f"**{uploaded.name}** — {size_kb:,.0f} KB")
        default_doc_id = _sanitize_doc_id(uploaded.name)
    else:
        default_doc_id = ""

    doc_id_input = st.text_input(
        "Save as (ticker_period format recommended)",
        value=default_doc_id,
        disabled=uploaded is None,
    )

    run_clicked = st.button(
        "Run extraction",
        type="primary",
        disabled=uploaded is None or not doc_id_input.strip(),
    )

    if not run_clicked:
        return

    sanitized = _sanitize_doc_id(doc_id_input)
    final_doc_id, collided = _resolve_collision(sanitized, OUTPUT_DIR)
    if collided:
        st.warning(
            f"`{sanitized}_result.json` already exists. Saving as `{final_doc_id}` instead."
        )

    try:
        result_dict, cost_info = _run_upload_extraction(uploaded.getvalue(), final_doc_id)
    except Exception as exc:
        st.error(f"Extraction failed: {exc}")
        return

    st.success(f"Extraction complete — saved as `{final_doc_id}`.")

    # Cost summary
    cost_a, cost_b, cost_c = st.columns(3)
    cost_a.metric("Input tokens", f"{cost_info['input_tokens']:,}")
    cost_b.metric("Output tokens", f"{cost_info['output_tokens']:,}")
    cost_c.metric("Cost", f"${cost_info['estimated_cost_usd']:.4f}")

    st.markdown("---")
    st.markdown("### Extraction result")
    render_detail_card(result_dict)

    st.caption("Click Refresh in the Browse Extractions view to see this filing in the table.")


def main() -> None:
    view = render_sidebar()
    if view == "Browse Extractions":
        render_browse()
    else:
        render_upload()


main()
