"""
Quality Check module UI (Module 2).

Displays 6 QC sections in expanders:
1. Box Plots — missing values + concentration distributions
2. BQC Assessment — CoV analysis with filtering (if BQC samples exist)
3. Retention Time — mass vs retention time (LipidSearch/MS-DIAL only)
4. Retention Time Consistency — species off their class's retention time
   trend, with filtering (LipidSearch/MS-DIAL only)
5. Pairwise Correlation — correlation heatmaps per condition
6. PCA Analysis — PCA plot with sample removal

Data flow:
    continuation_df → box_plots (read-only) → bqc (may filter lipids) → qc_df
    qc_df → rt (read-only) → rt consistency (may filter lipids)
          → correlation (read-only)
          → pca (may remove samples) → final_df, updated_experiment
"""
from typing import Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st

from app.constants import COV_THRESHOLD_DEFAULT, resolve_format_enum
from app.models.sample_frame import SampleFrame
from app.services.filter_guidance import FilterGuidanceService
from app.services.retention_time_model import (
    DEFAULT_MIN_DEVIATION,
    DEFAULT_THRESHOLD,
    MIN_COMPOSITIONS,
    MIN_SPECIES,
)
from app.workflows.quality_check import QualityCheckWorkflow, QualityCheckConfig
from app.adapters.streamlit_adapter import StreamlitAdapter
from app.ui.color_scheme import current_palette
from app.ui.download_utils import csv_download_button, named_dataframe
from app.ui.filter_guidance import show_notices
from app.ui.sample_labels import display_names_for, labeler, names_for, qc_input_names
from app.ui.st_helpers import (
    display_export_buttons,
    data_selection_header,
    results_header,
    settings_header,
    persist_widget,
)
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from app.models.experiment import ExperimentConfig


# =============================================================================
# Entry Point
# =============================================================================

def display_quality_check_module(
    continuation_df: pd.DataFrame,
    experiment: 'ExperimentConfig',
    bqc_label: Optional[str],
    format_type,
) -> Tuple[pd.DataFrame, 'ExperimentConfig']:
    """Display the full Quality Check module.

    Args:
        continuation_df: DataFrame with concentration[sample] columns.
        experiment: ExperimentConfig.
        bqc_label: BQC condition label or None.
        format_type: DataFormat enum or format string.

    Returns:
        Tuple of (qc_df, updated_experiment).
    """
    st.subheader("Quality Check and Anomaly Detection Module")

    # Resolve format_type to DataFormat enum
    format_enum = resolve_format_enum(format_type)

    # The samples after PCA exclusion, set by the PCA section if it excludes
    # any (exclusion renumbers the survivors); None means none excluded.
    st.session_state.qc_frame = None
    st.session_state.qc_samples_removed = []

    # Validate inputs
    errors = QualityCheckWorkflow.validate_inputs(continuation_df, experiment)
    if errors:
        for error in errors:
            st.error(error)
        return continuation_df, experiment

    # Working copy — start fresh from continuation_df each rerun
    qc_df = continuation_df.copy()

    # Section 1: Box Plots (read-only)
    _display_box_plots(qc_df, experiment)

    # Section 2: BQC Assessment (may filter lipids)
    qc_df = _display_bqc_assessment(qc_df, experiment, bqc_label)

    # Section 3: Retention Time (read-only)
    config = QualityCheckConfig(format_type=format_enum)
    _display_retention_time_plots(qc_df, config)

    # Section 4: Retention Time Consistency (may filter lipids)
    qc_df = _display_retention_time_check(qc_df, config)

    # Section 5: Correlation (read-only)
    _display_correlation_analysis(qc_df, experiment, bqc_label)

    # Section 6: PCA (may remove samples)
    qc_df, experiment = _display_pca_analysis(qc_df, experiment)

    # Store final state
    st.session_state.qc_continuation_df = qc_df

    return qc_df, experiment


# =============================================================================
# Section 1: Box Plots
# =============================================================================

def _display_box_plots(df: pd.DataFrame, experiment: 'ExperimentConfig') -> None:
    """Display missing values distribution and concentration box plots."""
    with st.expander('View Distributions of AUC: Scan Data & Detect Atypical Patterns'):
        st.markdown(
            "Assess data quality and identify anomalies. "
            "Two diagnostic visualizations help detect technical issues or outliers."
        )
        st.markdown(
            "**What to look for:** Similar patterns across replicates indicate "
            "good reproducibility. Large differences may signal quality issues."
        )

        # Compute box plots (cached)
        fig1, fig2, mean_area_df, zero_values_percent_list, current_samples = (
            StreamlitAdapter.run_box_plots(
                df, experiment, display_names_for('qc_input'),
                palette=current_palette(),
            )
        )

        # Store for PDF report
        st.session_state.qc_box_plot_fig1 = fig1
        st.session_state.qc_box_plot_fig2 = fig2

        if not current_samples:
            st.warning("No concentration columns found for the current samples.")
            return

        # --- Results ---
        results_header()

        # Missing Values Distribution
        st.markdown("###### Missing Values Distribution")
        st.markdown(
            "Percentage of zero values per sample. "
            "High percentages may indicate lower sensitivity or technical issues."
        )

        st.plotly_chart(fig1, width='stretch')

        # Download buttons
        missing_values_df = pd.DataFrame({
            "Sample": current_samples,
            "Percentage Missing": zero_values_percent_list,
        })
        display_export_buttons(
            fig1, missing_values_df,
            "missing_values_distribution.svg", "missing_values_data.csv",
            "qc_missing_values_svg", "qc_missing_values_csv",
            sample_names=names_for('qc_input'),
        )

        st.markdown("---")

        # Box Plot of Non-Zero Concentrations
        st.markdown("###### Concentration Distribution")
        st.markdown(
            "Log10-transformed non-zero concentrations. "
            "Box = IQR (25th-75th percentile), line = median, points = outliers."
        )

        st.plotly_chart(fig2, width='stretch')

        # Download buttons
        display_export_buttons(
            fig2, mean_area_df,
            "box_plot.svg", "box_plot_data.csv",
            "qc_box_plot_svg", "qc_box_plot_csv",
            sample_names=names_for('qc_input'),
        )


# =============================================================================
# Section 2: BQC Quality Assessment
# =============================================================================

def _display_bqc_assessment(
    df: pd.DataFrame,
    experiment: 'ExperimentConfig',
    bqc_label: Optional[str],
) -> pd.DataFrame:
    """Display BQC quality assessment and optional filtering.

    Returns the (potentially filtered) DataFrame.
    """
    if bqc_label is None or bqc_label not in experiment.conditions_list:
        return df

    # Expanded by default so the CoV filter is the first thing users see
    # on this page and have to consciously act on.
    with st.expander("Quality Check Using BQC Samples", expanded=True):
        st.markdown(
            "Evaluate measurement reliability using Batch Quality Control (BQC) samples. "
            "Lower CoV = more consistent measurements."
        )
        st.markdown("**Coefficient of Variation (CoV):**")
        st.code("CoV = (Standard_Deviation / Mean) × 100%", language=None)
        st.markdown("Blue points are below threshold (reliable), red points are above (variable).")
        st.markdown(
            "The BQC samples are repeated measurements of the same pooled sample, so CoV "
            "shows measurement noise, not biology. Low-abundance lipids usually have higher "
            f"CoV. {COV_THRESHOLD_DEFAULT}% is a common rule of thumb for the threshold, not "
            "a fixed standard."
        )

        cov_threshold, scatter_plot, prepared_df, reliable_data_percent = (
            _render_bqc_scatter(df, experiment, bqc_label)
        )

        filtered_df = _render_bqc_filtering(df, prepared_df, cov_threshold)
        if filtered_df is not None:
            return filtered_df

    return df


def _render_bqc_scatter(
    df: pd.DataFrame,
    experiment: 'ExperimentConfig',
    bqc_label: str,
) -> tuple:
    """Render BQC settings, scatter plot, reliability assessment, and download buttons.

    Returns (cov_threshold, scatter_plot, prepared_df, reliable_data_percent).
    """
    # --- Settings ---
    settings_header()

    cov_threshold = st.number_input(
        'CoV Threshold (%)',
        min_value=10,
        max_value=1000,
        value=st.session_state.get('qc_cov_threshold', 30),
        step=1,
        help="Points above threshold highlighted in red.",
        key='bqc_cov_threshold'
    )
    st.session_state.qc_cov_threshold = cov_threshold
    show_notices(FilterGuidanceService.cov_threshold_notices(cov_threshold))

    # --- Results ---
    results_header()

    bqc_sample_index = experiment.conditions_list.index(bqc_label)
    scatter_plot, prepared_df, reliable_data_percent = (
        StreamlitAdapter.run_bqc_scatter(
            df, experiment, bqc_sample_index, cov_threshold,
        )
    )

    st.plotly_chart(scatter_plot, width='stretch')

    # Store for PDF report
    st.session_state.qc_bqc_plot = scatter_plot

    # Reliability assessment
    if reliable_data_percent >= 80:
        st.success(f"{reliable_data_percent:.1f}% of datapoints are reliable (CoV < {cov_threshold}%).")
    elif reliable_data_percent >= 50:
        st.warning(f"{reliable_data_percent:.1f}% of datapoints are reliable (CoV < {cov_threshold}%).")
    else:
        st.error(f"Less than 50% of datapoints are reliable (CoV < {cov_threshold}%).")

    # Download buttons
    cov_data = prepared_df[['LipidMolec', 'cov', 'mean']].dropna()
    display_export_buttons(
        scatter_plot, cov_data,
        "bqc_quality_check.svg", "cov_plot_data.csv",
        "qc_bqc_svg", "bqc_csv_download",
    )

    return cov_threshold, scatter_plot, prepared_df, reliable_data_percent


def _render_bqc_filtering(
    df: pd.DataFrame,
    prepared_df: pd.DataFrame,
    cov_threshold: int,
) -> Optional[pd.DataFrame]:
    """Render BQC filtering UI: filter choice, high-CoV table, apply filter, results.

    Returns filtered DataFrame if filtering was applied, None otherwise.
    """
    if prepared_df is None or prepared_df.empty:
        return None

    st.markdown("---")
    st.markdown("##### 🔧 Data Filtering")

    filter_options = ("No", "Yes")
    restored_value = StreamlitAdapter.restore_widget_value(
        'bqc_filter_choice', '_preserved_bqc_filter_choice', 'No'
    )
    filter_cov = st.radio(
        f"Filter lipids with CoV ≥ {cov_threshold}%?",
        filter_options,
        index=filter_options.index(restored_value) if restored_value in filter_options else 0,
        horizontal=True,
        key='bqc_filter_choice'
    )
    StreamlitAdapter.save_widget_value('bqc_filter_choice', '_preserved_bqc_filter_choice')

    # Identify high-CoV lipids
    high_cov_lipids = QualityCheckWorkflow.high_cov_lipids(prepared_df, cov_threshold)
    high_cov_mask = prepared_df['LipidMolec'].isin(high_cov_lipids)

    lipids_to_keep = []
    if filter_cov == "Yes" and high_cov_lipids:
        # Show high-CoV lipids table
        cov_filtered_df = prepared_df.loc[
            high_cov_mask, ['LipidMolec', 'ClassKey', 'cov', 'mean']
        ].copy()
        cov_filtered_df['cov'] = cov_filtered_df['cov'].round(2)
        cov_filtered_df['mean'] = cov_filtered_df['mean'].round(4)

        st.markdown("###### Lipids Above Threshold")
        st.dataframe(cov_filtered_df, width='stretch')

        lipids_to_keep = st.multiselect(
            "Keep despite high CoV:",
            options=cov_filtered_df['LipidMolec'].tolist(),
            format_func=lambda x: (
                f"{x} (CoV: "
                f"{cov_filtered_df[cov_filtered_df['LipidMolec'] == x]['cov'].iloc[0]}%)"
            ),
            help="Select lipids to retain in the dataset.",
            key='bqc_lipids_to_keep'
        )
    elif filter_cov == "No":
        # Keep all high-CoV lipids (no filtering)
        lipids_to_keep = high_cov_lipids

    # Apply BQC filter via workflow
    result = QualityCheckWorkflow.apply_bqc_filter(
        df=df,
        high_cov_lipids=high_cov_lipids,
        lipids_to_keep=lipids_to_keep,
    )

    # Summary
    if result.removed_count > 0:
        st.warning(
            f"Removed {result.removed_count} lipids "
            f"({result.removed_percentage:.1f}% of dataset)."
        )
    else:
        st.success("No lipids removed.")

    if filter_cov == "Yes":
        show_notices(FilterGuidanceService.cov_kept_notices(cov_threshold, len(lipids_to_keep)))

    # Show filtered dataset
    st.markdown("###### Filtered Dataset")
    named_dataframe(
        result.filtered_df, sample_names=names_for('qc_input'),
        width='stretch',
    )

    csv_download_button(
        result.filtered_df, "filtered_data.csv", key="bqc_filtered_download",
        sample_names=names_for('qc_input'),
    )

    return result.filtered_df


# =============================================================================
# Section 3: Retention Time Plots
# =============================================================================

def _display_retention_time_plots(df: pd.DataFrame, config: QualityCheckConfig) -> None:
    """Display retention time plots (LipidSearch/MS-DIAL only)."""
    # The report gets only a plot drawn in this run (none after an early return).
    st.session_state.qc_retention_time_plot = None
    rt_result = QualityCheckWorkflow.check_retention_time_availability(df, config)
    if not rt_result.available:
        return

    with st.expander('Retention Time Analysis'):
        st.markdown(
            "Verify lipid identification quality by plotting retention time vs. "
            "calculated mass for each lipid class."
        )
        st.markdown(
            "**What to look for:** Lipids within each class should cluster together, "
            "and classes should follow expected elution order (e.g., TGs elute last "
            "due to high hydrophobicity). Outliers may indicate misidentifications."
        )
        st.markdown(
            "In Individual Mode, species flagged by the Retention Time Consistency "
            "Check below are shown in red."
        )

        # --- Settings ---
        settings_header()

        rt_options = ['Comparison Mode', 'Individual Mode']
        restored_mode = persist_widget(
            'rt_viewing_mode', '_preserved_rt_viewing_mode', 'Comparison Mode',
            options=rt_options,
        )
        mode = st.radio(
            'Viewing Mode',
            rt_options,
            index=rt_options.index(restored_mode),
            horizontal=True,
            key='rt_viewing_mode'
        )
        StreamlitAdapter.save_widget_value('rt_viewing_mode', '_preserved_rt_viewing_mode')

        if mode == 'Individual Mode':
            results_header()

            plots = StreamlitAdapter.run_retention_time_single(df, _rt_check_flags(df))
            for idx, (plot, retention_df) in enumerate(plots, 1):
                # Store first individual plot for PDF report (fallback)
                if idx == 1:
                    st.session_state.qc_retention_time_plot = plot
                st.plotly_chart(plot, width='stretch')

                display_export_buttons(
                    plot, retention_df,
                    f"retention_time_plot_{idx}.svg", f"retention_plot_{idx}.csv",
                    f'qc_rt_svg_individual_{idx}', f"rt_csv_individual_{idx}",
                )
                st.markdown("---")

        elif mode == 'Comparison Mode':
            # --- Data Selection ---
            data_selection_header()

            all_classes = rt_result.lipid_classes
            selected_classes = st.multiselect(
                'Lipid Classes',
                all_classes,
                default=all_classes[:min(5, len(all_classes))],
                key='rt_class_selection'
            )

            if not selected_classes:
                st.warning("Please select at least one lipid class.")
                return

            # --- Results ---
            results_header()

            plot, retention_df = StreamlitAdapter.run_retention_time_multi(df, selected_classes)
            if plot:
                # Store comparison plot for PDF report (preferred over individual)
                st.session_state.qc_retention_time_plot = plot
                st.plotly_chart(plot, width='stretch')

                display_export_buttons(
                    plot, retention_df,
                    "retention_time_comparison.svg", "retention_time_comparison.csv",
                    'qc_rt_svg_comparison', "rt_csv_comparison",
                )


def _rt_check_flags(df: pd.DataFrame) -> Optional[Dict[str, float]]:
    """The species the consistency check below flags at its current settings,
    each with its deviation (minutes); None without retention times."""
    threshold = StreamlitAdapter.restore_widget_value(
        'rt_check_threshold', '_preserved_rt_check_threshold', DEFAULT_THRESHOLD,
    )
    min_deviation = StreamlitAdapter.restore_widget_value(
        'rt_check_min_deviation', '_preserved_rt_check_min_deviation', DEFAULT_MIN_DEVIATION,
    )
    result = StreamlitAdapter.run_retention_time_check(df, float(threshold), float(min_deviation))
    if result is None:
        return None
    flagged = result.species[result.species['Flagged']]
    return dict(zip(flagged['LipidMolec'], flagged['Deviation']))


# =============================================================================
# Section 4: Retention Time Consistency
# =============================================================================

_ALL_CLASSES = 'All classes'


def _display_retention_time_check(df: pd.DataFrame, config: QualityCheckConfig) -> pd.DataFrame:
    """Flag species off their class's retention time trend; optionally remove them.

    Returns the (potentially filtered) DataFrame.
    """
    # For the reports; set again below when the check runs.
    st.session_state.qc_rt_check_plot = None
    st.session_state.qc_rt_check_removed = []
    st.session_state.qc_rt_check_kept = []
    if not QualityCheckWorkflow.check_retention_time_availability(df, config).available:
        return df

    with st.expander('Retention Time Consistency Check'):
        st.markdown(
            "On reversed-phase LC, retention time within a lipid class rises with "
            "chain length and falls with double bonds. This check fits that trend "
            "for each class, with ether (O-), plasmalogen (P-) and hydroxylated "
            "species fitted apart, and flags species far from it. A flagged species "
            "may be misidentified (for example an isobaric species assigned to the "
            "wrong class) or noise. Flagged species are only marked; nothing is "
            "removed unless you choose to."
        )
        st.markdown(
            "A species is flagged when it is more than the threshold number of "
            "robust standard deviations **and** at least the minimum deviation from "
            f"its class's trend. A class needs at least {MIN_SPECIES} species and "
            f"{MIN_COMPOSITIONS} carbon:double bond combinations. Species with the "
            "same carbons and double bonds get the same prediction, so this check "
            "cannot tell them apart."
        )
        st.markdown(
            "Each species is compared with its class's trend fitted **without** it, "
            "so a species at the edge of its class cannot pull the trend toward "
            "itself. Flagged species marked **low signal** are among the weakest "
            "quarter of all species by mean abundance: a faint peak's retention "
            "time is less precise, so its flag may reflect the peak rather than a "
            "misidentification."
        )

        # --- Settings ---
        settings_header()
        threshold_col, deviation_col = st.columns(2)
        with threshold_col:
            threshold = st.number_input(
                'Threshold (robust SD)',
                min_value=1.0, max_value=10.0, step=0.5,
                value=float(StreamlitAdapter.restore_widget_value(
                    'rt_check_threshold', '_preserved_rt_check_threshold', DEFAULT_THRESHOLD,
                )),
                help="Flag species more than this many robust standard deviations "
                     "from their class's trend.",
                key='rt_check_threshold',
            )
        with deviation_col:
            min_deviation = st.number_input(
                'Minimum deviation (mins)',
                min_value=0.0, max_value=5.0, step=0.05,
                value=float(StreamlitAdapter.restore_widget_value(
                    'rt_check_min_deviation', '_preserved_rt_check_min_deviation',
                    DEFAULT_MIN_DEVIATION,
                )),
                help="Never flag a species closer than this to its class's trend, "
                     "however tight the class.",
                key='rt_check_min_deviation',
            )
        StreamlitAdapter.save_widget_value('rt_check_threshold', '_preserved_rt_check_threshold')
        StreamlitAdapter.save_widget_value(
            'rt_check_min_deviation', '_preserved_rt_check_min_deviation',
        )
        show_notices(FilterGuidanceService.rt_check_setting_notices(threshold, min_deviation))

        # --- Results ---
        results_header()
        result = StreamlitAdapter.run_retention_time_check(df, threshold, min_deviation)
        if result is None:
            st.info("No species has a retention time.")
            return df
        groups = result.groups
        modelled = groups[groups['Model'] != '']
        if modelled.empty:
            st.info("No lipid class has enough species to fit a retention time trend.")
            _rt_check_groups_table(groups)
            return df

        species = result.species
        n_modelled = int(species['PredictedRt'].notna().sum())
        flagged = result.flagged_lipids
        n_low = int((species['Flagged'] & species['LowSignal']).sum())
        message = (
            f"{len(flagged)} of {n_modelled} species in {len(modelled)} modelled "
            f"classes flagged ({len(flagged) / n_modelled:.1%})"
            + (f", {n_low} of them low signal." if n_low else ".")
        )
        (st.warning if flagged else st.success)(message)

        ranked = modelled.sort_values(['Flagged', 'Species'], ascending=False)['Group']
        group = st.selectbox(
            'Class', [_ALL_CLASSES] + ranked.tolist(), key='rt_check_group',
            help="Classes are listed with the most flagged species first.",
        )
        plot = StreamlitAdapter.run_retention_time_check_plot(
            species, None if group == _ALL_CLASSES else group,
        )
        # The PDF report shows every class, whichever is on screen.
        st.session_state.qc_rt_check_plot = (
            plot if group == _ALL_CLASSES
            else StreamlitAdapter.run_retention_time_check_plot(species, None)
        )
        st.plotly_chart(plot, width='stretch')
        display_export_buttons(
            plot, species,
            "retention_time_check.svg", "retention_time_check.csv",
            'qc_rt_check_svg', 'rt_check_csv',
        )

        if flagged:
            st.markdown("###### Flagged Species")
            table = species[species['Flagged']]
            table = table.reindex(table['Score'].abs().sort_values(ascending=False).index)
            st.dataframe(
                table[['LipidMolec', 'Group', 'BaseRt', 'PredictedRt', 'Deviation', 'Score',
                       'LowSignal']],
                hide_index=True, width='stretch',
                column_config={
                    'LipidMolec': 'Species',
                    'Group': 'Class',
                    'BaseRt': st.column_config.NumberColumn('Observed (mins)', format='%.2f'),
                    'PredictedRt': st.column_config.NumberColumn('Predicted (mins)', format='%.2f'),
                    'Deviation': st.column_config.NumberColumn('Deviation (mins)', format='%+.2f'),
                    'Score': st.column_config.NumberColumn('Deviation (SD)', format='%+.1f'),
                    'LowSignal': st.column_config.CheckboxColumn(
                        'Low signal',
                        help="Among the weakest quarter of species by mean abundance.",
                    ),
                },
            )

        _rt_check_groups_table(groups)
        return _render_rt_check_filtering(df, species, flagged)


def _rt_check_groups_table(groups: pd.DataFrame) -> None:
    st.markdown("###### Classes")
    st.dataframe(
        groups, hide_index=True, width='stretch',
        column_config={
            'Group': 'Class',
            'Model': st.column_config.TextColumn(
                'Trend', help="Terms fitted: C = carbons, DB = double bonds.",
            ),
            'Spread': st.column_config.NumberColumn(
                'Spread (mins)', format='%.3f',
                help="Robust standard deviation of the species around the trend.",
            ),
            'Note': 'Not modelled because',
        },
    )


def _render_rt_check_filtering(
    df: pd.DataFrame,
    species: pd.DataFrame,
    flagged: List[str],
) -> pd.DataFrame:
    """Render the remove-flagged choice. Returns the (potentially filtered) DataFrame."""
    if not flagged:
        return df

    st.markdown("---")
    st.markdown("##### 🔧 Data Filtering")

    filter_options = ("No", "Yes")
    restored = StreamlitAdapter.restore_widget_value(
        'rt_check_filter_choice', '_preserved_rt_check_filter_choice', 'No',
    )
    choice = st.radio(
        "Remove flagged species?",
        filter_options,
        index=filter_options.index(restored) if restored in filter_options else 0,
        horizontal=True,
        key='rt_check_filter_choice',
    )
    StreamlitAdapter.save_widget_value('rt_check_filter_choice', '_preserved_rt_check_filter_choice')
    if choice == "No":
        return df

    deviation = species.set_index('LipidMolec')['Deviation']
    restored_keep = StreamlitAdapter.restore_widget_value(
        'rt_check_keep', '_preserved_rt_check_keep', [],
    )
    lipids_to_keep = st.multiselect(
        "Keep despite flag:",
        options=flagged,
        default=[lipid for lipid in restored_keep if lipid in flagged],
        format_func=lambda lipid: f"{lipid} ({deviation[lipid]:+.2f} mins)",
        help="Select flagged species to retain in the dataset.",
        key='rt_check_keep',
    )
    StreamlitAdapter.save_widget_value('rt_check_keep', '_preserved_rt_check_keep')

    result = QualityCheckWorkflow.exclude_rt_flagged(df, flagged, lipids_to_keep)
    st.session_state.qc_rt_check_removed = [
        lipid for lipid in flagged if lipid not in lipids_to_keep
    ]
    st.session_state.qc_rt_check_kept = list(lipids_to_keep)
    if result.removed_count > 0:
        st.warning(
            f"Removed {result.removed_count} species "
            f"({result.removed_percentage:.1f}% of dataset)."
        )
    else:
        st.success("No species removed.")
    show_notices(FilterGuidanceService.rt_check_kept_notices(len(lipids_to_keep)))
    return result.filtered_df


# =============================================================================
# Section 5: Pairwise Correlation
# =============================================================================

def _replicate_type(condition: str, bqc_label: Optional[str]) -> str:
    """Correlation sample type: BQC samples are technical replicates."""
    return 'technical replicates' if condition == bqc_label else 'biological replicates'


def _display_correlation_analysis(
    df: pd.DataFrame,
    experiment: 'ExperimentConfig',
    bqc_label: Optional[str],
) -> None:
    """Display pairwise correlation heatmaps."""
    with st.expander('Pairwise Correlation Analysis'):
        st.markdown(
            "Assess reproducibility by calculating Pearson correlation "
            "coefficients between sample replicates."
        )
        st.markdown(
            "**Interpretation:** Values close to 1 = similar patterns (good). "
            "Blue = higher correlation, Red = lower correlation."
        )

        # Get eligible conditions (>1 replicate)
        eligible = QualityCheckWorkflow.get_eligible_correlation_conditions(experiment)
        if not eligible:
            st.error(
                "No conditions with multiple replicates found. "
                "Correlation analysis requires at least two replicates."
            )
            return

        # --- Data Selection ---
        data_selection_header()

        selected_condition = st.selectbox(
            'Condition',
            eligible,
            key='corr_condition'
        )

        # Only the BQC condition holds technical replicates (pooled aliquots);
        # every other condition's samples are biological replicates.
        sample_type = _replicate_type(selected_condition, bqc_label)
        if sample_type == 'technical replicates':
            st.info("**Sample type:** Technical replicates (BQC samples)")
        else:
            st.info("**Sample type:** Biological replicates")

        # --- Results ---
        results_header()

        condition_index = experiment.conditions_list.index(selected_condition)
        display_names = display_names_for('qc_input')
        fig, correlation_df = StreamlitAdapter.run_correlation(
            df, experiment, condition_index, sample_type, display_names,
        )

        st.pyplot(fig)

        # Store for potential PDF generation. Redraw the other conditions'
        # stored heatmaps too (cached), so a "Show samples as" flip relabels
        # every heatmap the PDF will contain, not just the one on screen.
        st.session_state.qc_correlation_plots[selected_condition] = fig
        for condition in list(st.session_state.qc_correlation_plots):
            if condition != selected_condition and condition in eligible:
                st.session_state.qc_correlation_plots[condition], _ = (
                    StreamlitAdapter.run_correlation(
                        df, experiment,
                        experiment.conditions_list.index(condition),
                        _replicate_type(condition, bqc_label), display_names,
                    )
                )

        # Download buttons. Name the index so the CSV keeps its row labels.
        display_export_buttons(
            fig, correlation_df.rename_axis('Sample'),
            f"correlation_plot_{selected_condition}.svg",
            f"correlation_matrix_{selected_condition}.csv",
            'qc_corr_svg', "corr_csv_download",
            is_matplotlib=True,
            sample_names=names_for('qc_input'),
        )

        # Correlation matrix table
        st.markdown("###### Correlation Coefficients")
        named_dataframe(
            correlation_df.rename_axis('Sample'),
            sample_names=names_for('qc_input'),
            width='stretch', hide_index=True,
        )


# =============================================================================
# Section 6: PCA Analysis
# =============================================================================

def _qc_input_frame(df: pd.DataFrame, experiment: 'ExperimentConfig') -> SampleFrame:
    """The samples Module 1 handed over, as frozen at Next.

    Built from ``df`` when the page runs without main_app's handoff.
    """
    frame = st.session_state.get('qc_input_frame')
    if frame is None:
        frame = SampleFrame.from_upload(df, experiment, qc_input_names())
    return frame


def _display_pca_analysis(
    df: pd.DataFrame,
    experiment: 'ExperimentConfig',
) -> Tuple[pd.DataFrame, 'ExperimentConfig']:
    """Display PCA analysis with optional sample removal.

    Returns (updated_df, updated_experiment).
    """
    # The report gets only a plot drawn in this run (none after an early return).
    st.session_state.qc_pca_plot = None
    with st.expander("Principal Component Analysis (PCA)"):
        st.markdown(
            "Visualize sample clustering based on lipid profiles. "
            "Each point = one sample, ellipses = 95% confidence intervals."
        )
        st.markdown(
            "**Interpretation:** Clustered points = similar profiles. "
            "Separated clusters = distinct conditions. "
            "Outliers fall outside ellipses."
        )

        # --- Settings ---
        settings_header()
        combined_removal = _pca_exclusion_pickers(experiment)

        if combined_removal:
            remaining_count = len(experiment.full_samples_list) - len(combined_removal)
            if remaining_count < 2:
                st.error('At least two samples required for PCA.')
                return df, experiment

            # Apply removal via workflow
            removal_result = QualityCheckWorkflow.remove_samples(
                df, experiment, combined_removal
            )
            st.session_state.qc_frame = _qc_input_frame(df, experiment).renumbered(
                removal_result.updated_df,
                removal_result.updated_experiment,
                removal_result.old_to_new,
            )
            df = removal_result.updated_df
            experiment = removal_result.updated_experiment
            st.session_state.qc_samples_removed = combined_removal

            st.warning(
                f"⚠️ {len(combined_removal)} sample(s) excluded from "
                f"**all downstream analyses**, not just PCA."
            )
            st.success(f"Proceeding with {remaining_count} samples.")

        # --- Results ---
        results_header()
        _pca_results(df, experiment)

    return df, experiment


def _pca_exclusion_pickers(experiment: 'ExperimentConfig') -> List[str]:
    """Group and sample exclusion pickers; returns the samples to drop
    (group members first, then the individually picked ones, no repeats)."""
    restored_groups = StreamlitAdapter.restore_widget_value(
        'pca_groups_remove', '_preserved_pca_groups_remove', []
    )
    valid_restored_groups = [
        c for c in restored_groups if c in experiment.conditions_list
    ]
    groups_to_remove = st.multiselect(
        'Exclude Groups (optional)',
        experiment.conditions_list,
        default=valid_restored_groups if valid_restored_groups else [],
        help=(
            "Exclude an entire condition/group (e.g. Blanks, a control "
            "condition) from all downstream analyses."
        ),
        key='pca_groups_remove'
    )
    StreamlitAdapter.save_widget_value('pca_groups_remove', '_preserved_pca_groups_remove')

    group_samples = []
    for cond in groups_to_remove:
        group_samples.extend(experiment.samples_for(cond))

    restored_pca = StreamlitAdapter.restore_widget_value(
        'pca_samples_remove', '_preserved_pca_samples_remove', []
    )
    # Filter preserved values to only include currently valid samples
    valid_restored = [s for s in restored_pca if s in experiment.full_samples_list]
    # Values stay s-labels; only the shown text follows the switch.
    samples_to_remove = st.multiselect(
        'Exclude Samples (optional)',
        experiment.full_samples_list,
        default=valid_restored if valid_restored else [],
        format_func=labeler('qc_input'),
        help=(
            "Exclude suspected outliers, or technical runs you don't want "
            "in the analysis (e.g. pooled QC, blanks). Excluded samples "
            "are dropped from all downstream analyses."
        ),
        key='pca_samples_remove'
    )
    StreamlitAdapter.save_widget_value('pca_samples_remove', '_preserved_pca_samples_remove')

    combined_removal = list(group_samples)
    for s in samples_to_remove:
        if s not in combined_removal:
            combined_removal.append(s)
    return combined_removal


def _pca_results(df: pd.DataFrame, experiment: 'ExperimentConfig') -> None:
    """Draw the PCA plot, keep it for the report, offer the downloads."""
    pca_plot, pca_df = StreamlitAdapter.run_pca(
        df, experiment, display_names_for('qc'), palette=current_palette(),
    )
    st.plotly_chart(pca_plot, width='stretch')
    st.session_state.qc_pca_plot = pca_plot

    display_export_buttons(
        pca_plot, pca_df,
        "pca_plot.svg", "pca_data.csv",
        "qc_pca_svg", "pca_csv_download",
        sample_names=names_for('qc'),
    )
