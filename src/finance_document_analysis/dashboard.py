"""Streamlit dashboard for the 10-Q extraction system.

Browse extractions in a table + detail view, or upload a new filing
and run extraction through the UI.

Run: uv run streamlit run src/finance_document_analysis/dashboard.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from finance_document_analysis.extractor import OUTPUT_DIR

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


def render_detail_card(filing: dict) -> None:
    """Phase 3 will fill this in. For now, show the raw JSON as a peek."""
    st.subheader(f"{filing.get('company_name', 'Unknown')} — {filing.get('filing_period', 'Unknown period')}")
    st.caption("Detail card coming in Phase 3.")
    with st.expander("Raw JSON (placeholder)"):
        st.json(filing)


def render_browse() -> None:
    header_left, header_right = st.columns([6, 1])
    with header_left:
        st.title("Browse Extractions")
        st.caption("Read-only view of all filings extracted to data/outputs/.")
    with header_right:
        if st.button("Refresh", use_container_width=True):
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
        use_container_width=True,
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


def render_upload() -> None:
    st.title("Upload New Filing")
    st.caption("Upload a 10-Q PDF; the result is extracted and added to the database.")
    st.info("Upload view coming in Phase 4.")


def main() -> None:
    view = render_sidebar()
    if view == "Browse Extractions":
        render_browse()
    else:
        render_upload()


main()
