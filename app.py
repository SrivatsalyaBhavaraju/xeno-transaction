"""
Transaction Data Validation and Processing Platform (Streamlit UI).

Ties the validation engines together into a four-step workflow:
Preview and Columns, Validate, Insights, and Export.

Streamlit reruns the whole script on every interaction, so results are stored in
st.session_state and recomputed only when the user clicks a button.
"""
import pandas as pd
import streamlit as st

import rules
import profiler
import validators
import insights
import recommender
import partitioner

st.set_page_config(page_title="Transaction Data Validator", layout="wide")

STRATEGY_LABELS = {
    "validation_status": "Split by validation status (valid / invalid)",
    "country": "Split by country",
    "payment_mode": "Split by payment mode",
    "size": "Size-based chunks only",
}


def render_sidebar():
    """Sidebar holds the editable phone rules and the output chunk size."""
    with st.sidebar:
        st.header("Configuration")
        st.caption("Country phone rules are editable: ISO code and accepted digit length(s).")
        base = pd.DataFrame(
            [{"country": code, "digits": ",".join(map(str, lengths))}
             for code, lengths in rules.DEFAULT_COUNTRY_PHONE_RULES.items()]
        )
        edited = st.data_editor(
            base, num_rows="dynamic", key="rules_editor",
            column_config={
                "country": st.column_config.TextColumn("ISO code"),
                "digits": st.column_config.TextColumn("Allowed digits (comma-sep)"),
            },
        )
        phone_rules = {}
        for _, row in edited.iterrows():
            code = str(row["country"]).strip().upper()
            try:
                lengths = [int(x) for x in str(row["digits"]).split(",") if str(x).strip()]
            except ValueError:
                lengths = []
            if code and lengths:
                phone_rules[code] = lengths
        st.session_state.phone_rules = phone_rules

        st.divider()
        st.session_state.chunk_size = st.number_input(
            "Rows per output file", min_value=50, max_value=5000, value=500, step=50
        )


def build_config(column_map):
    """Assemble the config dict the validation engine expects."""
    clean_map = {role: (col if col and col != "(none)" else None)
                 for role, col in column_map.items()}
    required = [role for role in rules.REQUIRED_COLUMNS if clean_map.get(role)]
    return {
        "column_map": clean_map,
        "phone_rules": st.session_state.get("phone_rules", rules.DEFAULT_COUNTRY_PHONE_RULES),
        "datetime_formats": rules.ALLOWED_DATETIME_FORMATS,
        "required_columns": required,
        "allowed_payment_modes": rules.ALLOWED_PAYMENT_MODES,
    }


render_sidebar()
st.title("Transaction Data Validation and Processing Platform")
st.caption("Validate international transaction data, generate clean output, "
           "and split it intelligently, with deterministic rules at the core.")

uploaded = st.file_uploader("Upload a transactions CSV", type=["csv"])
if uploaded is not None and st.session_state.get("file_name") != uploaded.name:
    data = pd.read_csv(uploaded, dtype=str).fillna("")
    st.session_state.file_name = uploaded.name
    st.session_state.df = data
    st.session_state.profile = profiler.profile_dataframe(data)
    st.session_state.column_map = dict(st.session_state.profile["column_map"])
    for key in ("annotated", "summary", "insights", "recommendation", "config", "export"):
        st.session_state.pop(key, None)

preview_tab, validate_tab, insights_tab, export_tab = st.tabs(
    ["1. Preview & Columns", "2. Validate", "3. Insights", "4. Export"]
)

# Tab 1: preview the data and confirm the detected column mapping
with preview_tab:
    if "df" not in st.session_state:
        st.info("Upload a CSV file to begin.")
    else:
        data = st.session_state.df
        profile_data = st.session_state.profile
        col_a, col_b, col_c = st.columns(3)
        col_a.metric("Rows", profile_data["n_rows"])
        col_b.metric("Columns", profile_data["n_cols"])
        col_c.metric("Countries detected", profile_data["distinct_countries"])

        st.subheader("Preview")
        st.dataframe(data.head(10))

        st.subheader("Column mapping")
        st.caption("Auto-detected from header names and sample values. Correct any that are wrong.")
        options = ["(none)"] + list(data.columns)
        selectors = st.columns(3)
        updated_map = {}
        for i, role in enumerate(rules.COLUMN_SYNONYMS.keys()):
            current = st.session_state.column_map.get(role) or "(none)"
            index = options.index(current) if current in options else 0
            updated_map[role] = selectors[i % 3].selectbox(role, options, index=index, key=f"map_{role}")
        st.session_state.column_map = updated_map

# Tab 2: run validation and show the results
with validate_tab:
    if "df" not in st.session_state:
        st.info("Upload a CSV first.")
    else:
        if st.button("Run validation", type="primary"):
            config = build_config(st.session_state.column_map)
            annotated, summary = validators.validate_dataframe(st.session_state.df, config)
            st.session_state.config = config
            st.session_state.annotated = annotated
            st.session_state.summary = summary
            st.session_state.insights = insights.compute_insights(annotated, config)
            st.session_state.recommendation = recommender.recommend_chunking(
                st.session_state.profile, st.session_state.insights
            )
            st.session_state.pop("export", None)

        if "summary" in st.session_state:
            summary = st.session_state.summary
            col_a, col_b, col_c = st.columns(3)
            col_a.metric("Total rows", summary["total_rows"])
            col_b.metric("Valid", summary["valid_rows"])
            col_c.metric("Invalid", summary["invalid_rows"])

            if summary["error_breakdown"]:
                st.subheader("What caused the failures")
                st.bar_chart(pd.Series(summary["error_breakdown"], name="errors"))

            st.subheader("Invalid rows")
            annotated = st.session_state.annotated
            invalid_rows = annotated[annotated["validation_status"] == "Invalid"]
            st.dataframe(invalid_rows.head(50))
        else:
            st.info("Click Run validation to check the dataset.")

# Tab 3: operational insights derived from the validation results
with insights_tab:
    if "insights" not in st.session_state:
        st.info("Run validation first (tab 2).")
    else:
        insight = st.session_state.insights
        st.subheader("Intelligent Analysis Engine")
        st.caption("Deterministic pattern analysis over the validation results (rule-based, no external model).")
        if insight.get("patterns"):
            for observation in insight["patterns"]:
                st.markdown(f"- {observation}")
        st.divider()

        st.subheader("Validation summary")
        st.text(insights.build_summary_text(insight))

        left, right = st.columns(2)
        with left:
            if insight["error_breakdown"]:
                st.caption("What caused the failures (rows failing each check type)")
                st.bar_chart(pd.Series(insight["error_breakdown"], name="count"))
        with right:
            if insight["errors_by_country"]:
                st.caption("Invalid rows by country")
                st.bar_chart(pd.Series(insight["errors_by_country"], name="count"))

        if insight["recommended_actions"]:
            st.subheader("Recommended corrective actions")
            for i, action in enumerate(insight["recommended_actions"], 1):
                st.markdown(f"{i}. {action}")

# Tab 4: export cleaned data, the error report, and the chunked output
with export_tab:
    if "annotated" not in st.session_state:
        st.info("Run validation first (tab 2).")
    else:
        annotated = st.session_state.annotated
        config = st.session_state.config
        recommendation = st.session_state.recommendation

        st.subheader("Smart chunking recommendation")
        st.info(f"Recommended: {STRATEGY_LABELS[recommendation['strategy']]}\n\n{recommendation['reason']}")

        strategies = list(STRATEGY_LABELS.keys())
        chosen = st.selectbox(
            "Chunking strategy (override if you like)",
            strategies, index=strategies.index(recommendation["strategy"]),
            format_func=lambda key: STRATEGY_LABELS[key],
        )
        if chosen != recommendation["strategy"]:
            st.caption("Overriding the recommended strategy.")

        chunk_size = st.session_state.get("chunk_size", 500)

        # Build outputs only when asked, so the heavy ZIP work does not run on
        # every interaction (important for large files), and wrap it so any
        # failure shows a clear message instead of crashing the page.
        if st.button("Prepare output files", type="primary"):
            try:
                zip_bytes, manifest = partitioner.partition_and_zip(annotated, chosen, chunk_size, config)
                cleaned = validators.build_cleaned(annotated, config)
                errors = annotated[annotated["validation_status"] == "Invalid"].drop(
                    columns=["validation_status"]
                )
                st.session_state.export = {
                    "zip_bytes": zip_bytes,
                    "manifest": manifest,
                    "cleaned_csv": cleaned.to_csv(index=False).encode(),
                    "errors_csv": errors.to_csv(index=False).encode(),
                    "strategy": chosen,
                    "chunk_size": chunk_size,
                }
            except Exception as exc:  # noqa: BLE001 - surface a friendly message
                st.session_state.pop("export", None)
                st.error(f"Could not build the output files: {exc}")

        export = st.session_state.get("export")
        if export:
            manifest = export["manifest"]
            group_parts = {}
            for item in manifest:
                group = item["file"].rsplit("_part", 1)[0]
                group_parts[group] = group_parts.get(group, 0) + 1
            split_groups = {g: c for g, c in group_parts.items() if c > 1}

            st.caption(
                f"{len(manifest)} output file(s) from {len(group_parts)} group(s), "
                f"capped at {export['chunk_size']} rows per file."
            )
            if split_groups:
                note = ", ".join(f"{g} -> {c} files" for g, c in split_groups.items())
                st.caption(f"Groups that exceeded the row cap were split further: {note}.")

            # Show at most 100 manifest rows so a huge split does not slow the UI.
            st.dataframe(pd.DataFrame(manifest).head(100))

            st.divider()
            st.subheader("Downloads")
            col_a, col_b, col_c = st.columns(3)
            col_a.download_button("Cleaned valid rows (CSV)",
                                  export["cleaned_csv"], "cleaned_valid.csv", "text/csv")
            col_b.download_button("Error report (CSV)",
                                  export["errors_csv"], "errors.csv", "text/csv")
            col_c.download_button("Chunked output (ZIP)",
                                  export["zip_bytes"], "chunks.zip", "application/zip")
        else:
            st.info("Choose a strategy and click Prepare output files.")
