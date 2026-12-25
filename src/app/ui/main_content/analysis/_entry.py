"""
Entry point for Module 3: Visualize and Analyze UI.

Provides 9 analysis features accessed via radio selector:
1. Abundance Bar Chart (class level)
2. Abundance Pie Charts (class level)
3. Saturation Plots (class level, requires detailed FA)
4. Chain Length Distribution (class level)
5. Fatty Acid Composition Heatmaps (class level)
6. Pathway Visualization (class level, requires detailed FA)
7. Volcano Plot (species level)
8. Lipidomic Heatmap (species level)
9. Individual Lipid Panels (species level, any number of conditions)
"""

from typing import Any, Dict, Optional

import pandas as pd
import streamlit as st

from app.adapters.streamlit_adapter import StreamlitAdapter
from app.models.experiment import ExperimentConfig
from app.services.report_generator import generate_pdf_report, build_metadata_from_experiment
from app.ui.color_scheme import current_palette
from app.ui.filter_guidance import filter_changes
from app.ui.main_content.lsi_report import display_lsi_report_section
from app.ui.sample_labels import display_names_for, names_for
from app.workflows.analysis import AnalysisWorkflow
from app.ui.content import STATISTICAL_TESTING_DOCS, SATURATION_PROFILE_DOCS

from app.ui.main_content.analysis._bar_chart import _display_bar_chart
from app.ui.main_content.analysis._pie_charts import _display_pie_charts
from app.ui.main_content.analysis._saturation import _display_saturation_plots
from app.ui.main_content.analysis._chain_length import _display_chain_length_plots
from app.ui.main_content.analysis._fach import _display_fach_heatmaps
from app.ui.main_content.analysis._pathway import _display_pathway_viz
from app.ui.main_content.analysis._volcano import _display_volcano_plot
from app.ui.main_content.analysis._heatmap import _display_lipidomic_heatmap
from app.ui.main_content.analysis._lipid_panels import _display_lipid_panels


# ═══════════════════════════════════════════════════════════════════════
# Analysis Radio Options
# ═══════════════════════════════════════════════════════════════════════

ANALYSIS_OPTIONS = [
    "Class Level Breakdown - Bar Chart",
    "Class Level Breakdown - Pie Charts",
    "Class Level Breakdown - Saturation Plots (requires detailed fatty acid composition)",
    "Class Level Breakdown - Chain Length Distribution",
    "Class Level Breakdown - Fatty Acid Composition Heatmaps",
    "Class Level Breakdown - Pathway Visualization (requires detailed fatty acid composition)",
    "Species Level Breakdown - Volcano Plot",
    "Species Level Breakdown - Individual Lipid Panels",
    "Species Level Breakdown - Lipidomic Heatmap",
]

# Dispatch table: analysis option → rendering function.
# Avoids fragile index-based routing (ANALYSIS_OPTIONS[0], [1], ...).
_ANALYSIS_DISPATCH = {
    ANALYSIS_OPTIONS[0]: lambda df, exp, bqc: _display_bar_chart(df, exp, bqc),
    ANALYSIS_OPTIONS[1]: lambda df, exp, bqc: _display_pie_charts(df, exp),
    ANALYSIS_OPTIONS[2]: lambda df, exp, bqc: _display_saturation_plots(df, exp),
    ANALYSIS_OPTIONS[3]: lambda df, exp, bqc: _display_chain_length_plots(df, exp),
    ANALYSIS_OPTIONS[4]: lambda df, exp, bqc: _display_fach_heatmaps(df, exp),
    ANALYSIS_OPTIONS[5]: lambda df, exp, bqc: _display_pathway_viz(df, exp),
    ANALYSIS_OPTIONS[6]: lambda df, exp, bqc: _display_volcano_plot(df, exp),
    ANALYSIS_OPTIONS[7]: lambda df, exp, bqc: _display_lipid_panels(df, exp, bqc),
    ANALYSIS_OPTIONS[8]: lambda df, exp, bqc: _display_lipidomic_heatmap(df, exp),
}


# ═══════════════════════════════════════════════════════════════════════
# Entry Point
# ═══════════════════════════════════════════════════════════════════════


def display_analysis_module(
    df: pd.DataFrame,
    experiment: ExperimentConfig,
    bqc_label: Optional[str],
    format_type: str,
) -> None:
    """Display Module 3: Visualize and Analyze.

    Args:
        df: DataFrame with concentration[sample] columns, LipidMolec, ClassKey.
        experiment: Experiment configuration.
        bqc_label: BQC condition label, or None.
        format_type: Data format string.
    """
    st.subheader("Visualize and Analyze")

    errors = AnalysisWorkflow.validate_inputs(df, experiment)
    if errors:
        for err in errors:
            st.error(err)
        return

    # Pages not shown keep their figures for the reports; drop them all when
    # what they were drawn from (data, setup, shown sample names, colors)
    # changed.
    StreamlitAdapter.track_inputs(
        'analysis', df, experiment, bqc_label, names_for('qc'), current_palette(),
    )

    with st.expander("📊 About Statistical Testing"):
        st.markdown(STATISTICAL_TESTING_DOCS)

    with st.expander("📊 About Saturation Profile Calculations"):
        st.markdown(SATURATION_PROFILE_DOCS)

    analysis_type = st.radio(
        "Select Analysis",
        ANALYSIS_OPTIONS,
        key='analysis_radio',
    )

    handler = _ANALYSIS_DISPATCH.get(analysis_type)
    if handler is not None:
        handler(df, experiment, bqc_label)

    # PDF Report Download
    _display_pdf_report_section(experiment, format_type, bqc_label)

    # LSI Compliance Report
    display_lsi_report_section(df, experiment, format_type, bqc_label)


# ═══════════════════════════════════════════════════════════════════════
# PDF Report
# ═══════════════════════════════════════════════════════════════════════


def _collect_qc_plots() -> Dict[str, Any]:
    """Collect QC plots from session state for PDF report."""
    qc_plots: Dict[str, Any] = {}

    fig1 = st.session_state.get('qc_box_plot_fig1')
    if fig1 is not None:
        qc_plots['box_plot_fig1'] = fig1

    fig2 = st.session_state.get('qc_box_plot_fig2')
    if fig2 is not None:
        qc_plots['box_plot_fig2'] = fig2

    bqc = st.session_state.get('qc_bqc_plot')
    if bqc is not None:
        qc_plots['bqc_plot'] = bqc

    rt = st.session_state.get('qc_retention_time_plot')
    if rt is not None:
        qc_plots['retention_time_plot'] = rt

    rt_check = st.session_state.get('qc_rt_check_plot')
    if rt_check is not None:
        qc_plots['retention_time_check_plot'] = rt_check

    pca = st.session_state.get('qc_pca_plot')
    if pca is not None:
        qc_plots['pca_plot'] = pca

    corr = st.session_state.get('qc_correlation_plots', {})
    if corr:
        qc_plots['correlation_plots'] = corr

    return qc_plots


def _display_pdf_report_section(
    experiment: ExperimentConfig,
    format_type: str,
    bqc_label: Optional[str],
) -> None:
    """Display PDF report generation and download section."""
    analysis_plots = st.session_state.get('analysis_all_plots', {})
    qc_plots = _collect_qc_plots()
    standards_plots = st.session_state.get('standards_consistency_figs', [])

    if not analysis_plots and not qc_plots and not standards_plots:
        return

    st.markdown("---")
    st.subheader("Download PDF Report")
    st.markdown(
        "Generate a PDF report containing all internal standards, QC and "
        "analysis plots created during this session."
    )

    if st.button("Generate PDF Report", key="generate_pdf_report"):
        try:
            with st.spinner("Generating PDF report..."):
                metadata = build_metadata_from_experiment(
                    experiment, format_type,
                    display_names=display_names_for('qc'),
                    filter_changes=filter_changes(experiment, bqc_label, format_type),
                )
                pdf_buffer = generate_pdf_report(
                    analysis_plots=analysis_plots,
                    metadata=metadata,
                    qc_plots=qc_plots,
                    standards_plots=standards_plots,
                )

            st.download_button(
                label="Download PDF Report",
                data=pdf_buffer,
                file_name="lipidcruncher_report.pdf",
                mime="application/pdf",
                key="download_pdf_report",
            )
        except Exception as e:
            st.error(f"Failed to generate PDF report: {e}")
