"""Streamlit dashboard for the 10-Q extraction system.

Browse extractions in a table + detail view, or upload a new filing
and run extraction through the UI.

Run: uv run streamlit run src/finance_document_analysis/dashboard.py
"""
from __future__ import annotations

import streamlit as st

st.set_page_config(
    page_title="10-Q Extraction Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
)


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


def render_browse() -> None:
    st.title("Browse Extractions")
    st.caption("Read-only view of all filings extracted to data/outputs/.")
    st.info("Browse view coming in Phase 2.")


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
