"""
LSI Compliance Report UI.

Renders the LSI compliance report section at the bottom of the analysis module.
Collects auto-filled fields from session state and provides text inputs for
manual fields. Offers PDF and CSV download buttons.
"""
from typing import Optional

import pandas as pd
import streamlit as st

from app.constants import (
    FORMAT_LIPIDSEARCH,
    LIPIDSEARCH_DEFAULT_GRADES,
    LIPIDSEARCH_RELAXED_GRADE_CLASSES,
    LIPIDSEARCH_RELAXED_GRADES,
)
from app.models.experiment import ExperimentConfig
from app.models.normalization import NormalizationConfig
from app.services.lsi_report import LSIReportService
from app.services.retention_time_model import DEFAULT_MIN_DEVIATION, DEFAULT_THRESHOLD
from app.ui.filter_guidance import filter_changes
from app.ui.sample_labels import labeler


def display_lsi_report_section(
    df: pd.DataFrame,
    experiment: ExperimentConfig,
    format_type: str,
    bqc_label: Optional[str],
) -> None:
    """Display LSI compliance report generator UI.

    Placed at the bottom of the analysis module. Collects auto-filled data
    from session state and lets the user optionally fill in manual fields.

    Args:
        df: The data the analysis module ran on.
        experiment: Experiment configuration.
        format_type: Data format string.
        bqc_label: BQC condition label, or None.
    """
    st.markdown("---")
    with st.expander("LSI Compliance Report"):
        st.markdown(
            "The [Lipidomics Standards Initiative (LSI)]"
            "(https://lipidomicstandards.org/) recommends standardized reporting "
            "for lipidomics studies. This section generates a pre-filled LSI "
            "compliance checklist based on your analysis. Fields that LipidCruncher "
            "cannot determine are left blank for you to fill in."
        )

        # ── Collect auto-filled fields ──
        auto_fields = _collect_auto_fields(df, experiment, format_type, bqc_label)

        # ── Preview auto-filled fields ──
        with st.expander("Preview auto-filled fields", expanded=False):
            for item, value in auto_fields.items():
                st.markdown(f"**{item}:** {value}")

        # ── Manual fields ──
        manual_fields = _render_manual_fields()

        # ── Download buttons ──
        st.markdown("#### Download Report")
        col1, col2 = st.columns(2)
        csv_str = LSIReportService.generate_checklist_csv(
            auto_fields, manual_fields
        )

        with col1:
            if st.button("Generate PDF Report", key="lsi_generate_pdf"):
                try:
                    pdf_bytes = LSIReportService.generate_checklist_pdf(
                        auto_fields, manual_fields
                    )
                    st.session_state["lsi_pdf_bytes"] = pdf_bytes
                    st.session_state["lsi_pdf_source"] = csv_str
                except Exception as e:
                    st.error(f"Failed to generate PDF: {e}")

            # A PDF generated before a field or setting changed is out of date.
            if st.session_state.get("lsi_pdf_source") != csv_str:
                st.session_state["lsi_pdf_bytes"] = None

            if st.session_state.get("lsi_pdf_bytes"):
                st.download_button(
                    label="Download LSI Report (PDF)",
                    data=st.session_state["lsi_pdf_bytes"],
                    file_name="lsi_compliance_report.pdf",
                    mime="application/pdf",
                    key="lsi_download_pdf",
                )

        with col2:
            st.download_button(
                label="Download LSI Report (CSV)",
                data=csv_str.encode("utf-8"),
                file_name="lsi_compliance_report.csv",
                mime="text/csv",
                key="lsi_download_csv",
            )


def _collect_auto_fields(
    df: pd.DataFrame,
    experiment: ExperimentConfig,
    format_type: str,
    bqc_label: Optional[str],
) -> dict:
    """Gather auto-filled fields from session state and configs."""
    # Normalization config: the one the last successful run used
    norm_result = st.session_state.get("normalization_result")
    norm_config: Optional[NormalizationConfig] = (
        norm_result.config if norm_result is not None else None
    )

    # The tests each analysis page ran
    statistics = st.session_state.get("analysis_statistics")

    # Internal standards
    intsta_df = st.session_state.get("intsta_df")

    # Cleaning parameters
    cleaning_params = _build_cleaning_params(format_type, bqc_label)

    # QC summary
    qc_summary = _build_qc_summary(bqc_label)

    return LSIReportService.collect_auto_fields(
        format_type=format_type,
        experiment=experiment,
        normalization_config=norm_config,
        statistics=statistics,
        cleaned_df=df,
        intsta_df=intsta_df,
        bqc_label=bqc_label,
        cleaning_params=cleaning_params,
        qc_summary=qc_summary,
        filter_changes=filter_changes(experiment, bqc_label, format_type),
    )


def _build_cleaning_params(format_type: str, bqc_label: Optional[str]) -> dict:
    """Extract data cleaning parameters from session state."""
    params: dict = {}

    if format_type == FORMAT_LIPIDSEARCH:
        grade_config = st.session_state.get("grade_config")
        if grade_config is None:
            params["Grade filter (LipidSearch)"] = (
                f"Default: {', '.join(LIPIDSEARCH_DEFAULT_GRADES)} for all classes; "
                f"{', '.join(LIPIDSEARCH_RELAXED_GRADES)} for "
                f"{', '.join(LIPIDSEARCH_RELAXED_GRADE_CLASSES)}"
            )
        else:
            params["Grade filter (LipidSearch)"] = "; ".join(
                f"{cls}: {', '.join(grades)}"
                for cls, grades in grade_config.grade_config.items()
            )

    quality_config = st.session_state.get("last_quality_config")
    if quality_config is not None:
        params["Quality filter (MS-DIAL)"] = str(quality_config)

    # Zero filtering thresholds
    detection = st.session_state.get("_preserved_zero_filter_detection_threshold")
    if detection is not None:
        params["Zero filter detection threshold"] = f"{detection:,.10g}"
    non_bqc = st.session_state.get("_preserved_non_bqc_zero_threshold")
    bqc = st.session_state.get("_preserved_bqc_zero_threshold")
    if non_bqc is not None:
        params["Zero filter threshold (non-BQC)"] = f"{non_bqc}%"
    if bqc_label and bqc is not None:
        params["Zero filter threshold (BQC)"] = f"{bqc}%"

    return params


def _build_qc_summary(bqc_label: Optional[str]) -> dict:
    """Extract QC metrics from session state."""
    summary: dict = {}

    cov_threshold = st.session_state.get("qc_cov_threshold")
    if bqc_label and cov_threshold is not None:
        if st.session_state.get("_preserved_bqc_filter_choice") == "Yes":
            cov_filter = f"Applied: lipids with CoV ≥ {cov_threshold}% removed"
            kept = st.session_state.get("bqc_lipids_to_keep") or []
            if kept:
                cov_filter += f", except {len(kept)} kept by choice"
        else:
            cov_filter = "Not applied"
        summary["BQC CoV filter"] = cov_filter

    if st.session_state.get("qc_rt_check_plot") is not None:
        removed = st.session_state.get("qc_rt_check_removed") or []
        kept = st.session_state.get("qc_rt_check_kept") or []
        if removed or kept:
            threshold = st.session_state.get("_preserved_rt_check_threshold", DEFAULT_THRESHOLD)
            min_deviation = st.session_state.get(
                "_preserved_rt_check_min_deviation", DEFAULT_MIN_DEVIATION,
            )
            rt_check = (
                f"Applied: {len(removed)} species more than {threshold:g} SD and at "
                f"least {min_deviation:g} mins off their class's trend removed"
            )
            if kept:
                rt_check += f", except {len(kept)} kept by choice"
        else:
            rt_check = "Not applied"
        summary["Retention time check"] = rt_check

    samples_removed = st.session_state.get("qc_samples_removed", [])
    if samples_removed:
        # Removed before exclusion renumbered the survivors: pre-PCA labels.
        shown = labeler('qc_input')
        summary["Outlier samples removed (PCA)"] = ", ".join(
            shown(sample) for sample in samples_removed
        )
    else:
        summary["Outlier samples removed (PCA)"] = "None"

    return summary


def _render_manual_fields() -> dict:
    """Render text inputs for manual fields and return filled values."""
    manual_fields: dict = {}

    # Initialize session state for manual fields
    if "lsi_manual_fields" not in st.session_state:
        st.session_state["lsi_manual_fields"] = {}

    saved = st.session_state["lsi_manual_fields"]

    field_defs = LSIReportService.get_manual_field_definitions()

    with st.expander("Fill in additional fields (optional)", expanded=False):
        st.markdown(
            "These fields describe your wet-lab and instrument setup. "
            "Fill in what you can — blank fields will be marked as "
            "'to be filled' in the report."
        )

        current_category = ""
        for field_def in field_defs:
            category = field_def["category"]
            item = field_def["item"]
            description = field_def["description"]

            if category != current_category:
                current_category = category
                st.markdown(f"**{category}**")

            value = st.text_input(
                item,
                value=saved.get(item, ""),
                help=description,
                key=f"lsi_manual_{item}",
            )

            if value.strip():
                manual_fields[item] = value.strip()
                saved[item] = value.strip()
            else:
                saved.pop(item, None)

    st.session_state["lsi_manual_fields"] = saved
    return manual_fields
