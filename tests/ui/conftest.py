"""
Shared fixtures and wrapper functions for UI tests.

Wrapper functions are used with AppTest.from_function() to test UI components
without importing main_app.py (which has st.set_page_config() at module level).
"""

import io
import pytest
from streamlit.testing.v1 import AppTest

# Pre-load app modules to avoid circular import when AppTest runs scripts.
# Without this, the first AppTest.from_function().run() can trigger a circular
# import between app.constants and app.services.data_cleaning.base.
# Import format_detection first (no dependencies on constants), then constants.
import app.services.format_detection  # noqa: F401
import app.constants  # noqa: F401


DEFAULT_TIMEOUT = 15


# =============================================================================
# Wrapper Functions
# =============================================================================

def landing_page_script():
    """Render landing page only."""
    from app.adapters.streamlit_adapter import StreamlitAdapter
    StreamlitAdapter.initialize_session_state()
    import app.ui.landing_page as lp
    lp.PDF2IMAGE_AVAILABLE = False  # Avoid PDF conversion timeouts
    from app.ui.landing_page import display_landing_page
    display_landing_page()


def format_and_upload_script():
    """Format selectbox + file upload + standardization."""
    import streamlit as st
    from app.adapters.streamlit_adapter import StreamlitAdapter
    StreamlitAdapter.initialize_session_state()
    from app.ui.sidebar.file_upload import display_format_selection, display_file_upload
    from app.ui.sidebar.column_mapping import standardize_uploaded_data
    data_format = display_format_selection()
    raw_df = display_file_upload(data_format)
    if raw_df is not None:
        if st.session_state.get('standardized_df') is None:
            std_df = standardize_uploaded_data(raw_df, data_format)
            st.session_state.standardized_df = std_df
        st.text(f"data_loaded:{raw_df.shape[0]}x{raw_df.shape[1]}")
    else:
        st.text("no_data")


def full_sidebar_script():
    """Format + upload + experiment + grouping + BQC + confirm."""
    import streamlit as st
    from app.adapters.streamlit_adapter import StreamlitAdapter
    StreamlitAdapter.initialize_session_state()
    from app.ui.sidebar.file_upload import display_format_selection, display_file_upload
    from app.ui.sidebar.column_mapping import standardize_uploaded_data, display_column_mapping
    from app.ui.sidebar.sample_grouping import display_sample_grouping
    data_format = display_format_selection()
    raw_df = display_file_upload(data_format)
    if raw_df is not None:
        if st.session_state.get('standardized_df') is None:
            std_df = standardize_uploaded_data(raw_df, data_format)
            if std_df is not None:
                st.session_state.standardized_df = std_df
        std_df = st.session_state.get('standardized_df')
        if std_df is not None:
            mapping_valid, modified_df = display_column_mapping(std_df, data_format)
            if mapping_valid:
                if modified_df is not None:
                    std_df = modified_df
                    st.session_state.standardized_df = std_df
                experiment, bqc_label = display_sample_grouping(std_df, data_format)
                if experiment is not None:
                    st.text(f"confirmed:{experiment.n_conditions}c")
                else:
                    st.text("not_confirmed")
    else:
        st.text("no_data")


def sample_name_editor_script():
    """Seed + render the sidebar sample display-name editor.

    Mirrors the seeding done in display_sample_grouping (from column_mapping)
    followed by the editable-names table, so tests can assert that meaningful
    file headers carry into st.session_state.sample_names.
    """
    import streamlit as st
    import pandas as pd
    from app.adapters.streamlit_adapter import StreamlitAdapter
    StreamlitAdapter.initialize_session_state()
    from app.models.experiment import ExperimentConfig
    from app.ui.sample_names import build_names_from_mapping
    from app.ui.sidebar.sample_grouping import _display_sample_name_editor

    st.session_state.column_mapping = pd.DataFrame({
        'standardized_name': ['LipidMolec', 'intensity[s1]', 'intensity[s2]'],
        'original_name': ['Lipid', 'mouse liver #5', 'mouse liver #2'],
    })
    experiment = ExperimentConfig(
        n_conditions=1, conditions_list=['WT'], number_of_samples_list=[2],
    )
    # Seeding step (as in display_sample_grouping).
    if st.session_state.get('sample_names') is None:
        st.session_state.sample_names = build_names_from_mapping(
            st.session_state.get('column_mapping')
        )
    _display_sample_name_editor(experiment)
    st.text(f"sample_names:{st.session_state.get('sample_names')}")


def msdial_override_sample_names_script():
    """Reproduce the MS-DIAL sample-override + display-name seeding path.

    Regression for the stale-names bug: sample_names is seeded from the
    original (blank-included) mapping, then an override drops the blank. The
    override must invalidate sample_names so display_sample_grouping re-seeds
    from the corrected mapping instead of keeping the shifted, blank-first map.
    """
    import streamlit as st
    import pandas as pd
    from app.adapters.streamlit_adapter import StreamlitAdapter
    StreamlitAdapter.initialize_session_state()
    from app.services.data_standardization import MSDIALFeatures
    from app.ui.sample_names import build_names_from_mapping
    from app.ui.sidebar.column_mapping import _apply_msdial_sample_override

    original_samples = [
        'Blank', 'fads2_1', 'fads2_2', 'fads2_3', 'WT_1', 'WT_2', 'WT_3',
    ]
    data = {'LipidMolec': ['PC 16:0_18:1', 'PE 18:0_20:4'], 'ClassKey': ['PC', 'PE']}
    for i in range(1, len(original_samples) + 1):
        data[f'intensity[s{i}]'] = [1000.0 * i, 2000.0 * i]
    df = pd.DataFrame(data)

    mapping_rows = [{'standardized_name': 'LipidMolec', 'original_name': 'Metabolite name'}]
    for i, orig in enumerate(original_samples, 1):
        mapping_rows.append({'standardized_name': f'intensity[s{i}]', 'original_name': orig})
    st.session_state.column_mapping = pd.DataFrame(mapping_rows)
    st.session_state.msdial_features = MSDIALFeatures(
        raw_sample_columns=list(original_samples),
        normalized_sample_columns=list(original_samples),
        actual_columns=list(original_samples),
    )

    # Seed stale names from the original (blank-included) mapping.
    st.session_state.sample_names = build_names_from_mapping(st.session_state.column_mapping)

    # User drops the blank via the override.
    _apply_msdial_sample_override(df, original_samples[1:], st.session_state.msdial_features)

    # Re-seed exactly as display_sample_grouping does.
    if st.session_state.get('sample_names') is None:
        st.session_state.sample_names = build_names_from_mapping(st.session_state.column_mapping)

    st.text(f"sample_names:{st.session_state.get('sample_names')}")


def app_page_script():
    """Full app page without set_page_config (for Back to Home tests)."""
    import streamlit as st
    from app.adapters.streamlit_adapter import StreamlitAdapter
    StreamlitAdapter.initialize_session_state()
    import app.ui.landing_page as lp
    lp.PDF2IMAGE_AVAILABLE = False
    from app.ui.landing_page import display_logo
    from app.ui.format_requirements import display_format_requirements
    from app.ui.sidebar import display_format_selection, display_file_upload
    _, center, _ = st.columns([1, 3, 1])
    data_format = display_format_selection()
    with center:
        display_logo(centered=True)
        display_format_requirements(data_format)
    raw_df = display_file_upload(data_format)
    if raw_df is None:
        with center:
            st.info("Upload a dataset or load sample data to begin.")
            if st.button("← Back to Home"):
                st.session_state.page = 'landing'
                st.rerun()


def msdial_data_type_script():
    """MS-DIAL data type radio only."""
    import streamlit as st
    from app.adapters.streamlit_adapter import StreamlitAdapter
    StreamlitAdapter.initialize_session_state()
    from app.ui.main_content.data_processing import display_msdial_data_type_selection
    display_msdial_data_type_selection()
    use_norm = st.session_state.get('msdial_use_normalized', False)
    st.text(f"use_normalized:{use_norm}")


def override_preservation_script():
    """Data type radio + override tracking (Group 7, test 2)."""
    import streamlit as st
    from app.adapters.streamlit_adapter import StreamlitAdapter
    StreamlitAdapter.initialize_session_state()
    from app.ui.main_content.data_processing import display_msdial_data_type_selection
    display_msdial_data_type_selection()
    override = st.session_state.get('_msdial_override_samples')
    st.text(f"override:{override}")
    st.text(f"std_df_cleared:{st.session_state.get('standardized_df') is None}")
    st.text(f"col_mapping_cleared:{st.session_state.get('column_mapping') is None}")
    st.text(f"n_intensity_cleared:{st.session_state.get('n_intensity_cols') is None}")
    st.text(f"pre_regroup_cleared:{st.session_state.get('_pre_regroup_df') is None}")
    st.text(f"col_order_cleared:{st.session_state.get('original_column_order') is None}")
    st.text(f"sample_names:{st.session_state.get('sample_names')}")
    st.text(f"norm_df_cleared:{st.session_state.get('normalized_df') is None}")
    st.text(f"cleaned_df_cleared:{st.session_state.get('cleaned_df') is None}")
    st.text(f"experiment:{st.session_state.get('experiment')}")
    st.text(f"standards_source:{st.session_state.get('standards_source')}")
    st.text(f"non_bqc_threshold:{st.session_state.get('_preserved_non_bqc_zero_threshold')}")


def override_reset_script():
    """Reset button + override tracking (Group 7, test 3)."""
    import streamlit as st
    from app.adapters.streamlit_adapter import StreamlitAdapter
    StreamlitAdapter.initialize_session_state()
    override = st.session_state.get('_msdial_override_samples')
    st.text(f"override:{override}")
    if st.button("Reset", key='reset_btn'):
        StreamlitAdapter.reset_data_state()
        st.rerun()


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture
def landing_app():
    """Landing page rendered and ready for assertions."""
    return AppTest.from_function(landing_page_script, default_timeout=DEFAULT_TIMEOUT).run()


@pytest.fixture
def format_upload_app():
    """Format selectbox + file upload rendered (no data loaded)."""
    return AppTest.from_function(format_and_upload_script, default_timeout=DEFAULT_TIMEOUT).run()


@pytest.fixture
def full_sidebar_app():
    """Full sidebar rendered (no data loaded)."""
    return AppTest.from_function(full_sidebar_script, default_timeout=DEFAULT_TIMEOUT).run()


@pytest.fixture
def sample_name_editor_app():
    """Sidebar sample-name editor seeded from meaningful column headers."""
    return AppTest.from_function(sample_name_editor_script, default_timeout=DEFAULT_TIMEOUT).run()


@pytest.fixture
def msdial_override_sample_names_app():
    """MS-DIAL sample override drops the blank; names re-seed from new mapping."""
    return AppTest.from_function(
        msdial_override_sample_names_script, default_timeout=DEFAULT_TIMEOUT
    ).run()


@pytest.fixture
def generic_sidebar_app(full_sidebar_app):
    """Generic data loaded + 3x4=12 experiment config matching 12-sample dataset.

    Auto-population from sample data metadata sets 3 conditions (WT, ADGAT-DKO, BQC)
    with 4 samples each and BQC=Yes.
    """
    at = full_sidebar_app
    at.sidebar.button(key='load_sample').click().run()
    # Auto-population sets 3 conditions x 4 samples = 12 (matches Generic dataset)
    return at


@pytest.fixture
def msdial_features_dict():
    """MS-DIAL feature detection results for pre-populating session state."""
    from app.services.data_standardization import MSDIALFeatures
    return MSDIALFeatures(
        has_normalized_data=True,
        raw_sample_columns=['s1', 's2', 's3', 's4', 's5', 's6', 's7'],
        normalized_sample_columns=['s1', 's2', 's3', 's4', 's5', 's6', 's7'],
        has_quality_score=True,
        has_msms_matched=False,
    )


@pytest.fixture
def msdial_data_type_app(msdial_features_dict):
    """MS-DIAL data type selection with pre-populated features."""
    at = AppTest.from_function(msdial_data_type_script, default_timeout=DEFAULT_TIMEOUT)
    at.session_state['msdial_features'] = msdial_features_dict
    return at.run()


# =============================================================================
# Module 2: Quality Check — Wrapper Functions
# =============================================================================

def qc_module_script():
    """Run QC module with test data from session state.

    Expects session state keys:
        _test_df: DataFrame with concentration[s] columns
        _test_experiment: ExperimentConfig
        _test_bqc_label: Optional BQC label string
        _test_format_type: Format string (default 'Generic Format')
    """
    import streamlit as st
    from app.adapters.streamlit_adapter import StreamlitAdapter
    StreamlitAdapter.initialize_session_state()
    from app.ui.main_content.quality_check import display_quality_check_module

    df = st.session_state['_test_df']
    experiment = st.session_state['_test_experiment']
    bqc_label = st.session_state.get('_test_bqc_label')
    format_type = st.session_state.get('_test_format_type', 'Generic Format')

    qc_df, updated_exp = display_quality_check_module(
        continuation_df=df,
        experiment=experiment,
        bqc_label=bqc_label,
        format_type=format_type,
    )
    st.text(f"qc_rows:{qc_df.shape[0]}")
    st.text(f"qc_samples:{len(updated_exp.full_samples_list)}")


# =============================================================================
# Module 2: Quality Check — Data Builders
# =============================================================================

def make_qc_dataframe(n_lipids=20, n_samples=6, with_rt=False):
    """Build a QC-ready DataFrame with concentration columns.

    Args:
        n_lipids: Number of lipid rows.
        n_samples: Number of sample columns (concentration[s1]..concentration[sN]).
        with_rt: Whether to include BaseRt and CalcMass columns (for RT tests).

    Returns:
        DataFrame with LipidMolec, ClassKey, and concentration columns.
    """
    import numpy as np
    import pandas as pd

    np.random.seed(42)
    half = n_lipids // 2
    classes = ['PC'] * half + ['PE'] * (n_lipids - half)
    lipids = [f'{cls}({i}:0)' for i, cls in enumerate(classes)]

    data = {
        'LipidMolec': lipids,
        'ClassKey': classes,
    }
    if with_rt:
        data['BaseRt'] = np.random.uniform(1, 30, n_lipids).tolist()
        data['CalcMass'] = np.random.uniform(500, 1000, n_lipids).tolist()

    for i in range(1, n_samples + 1):
        data[f'concentration[s{i}]'] = np.random.uniform(500, 5000, n_lipids).tolist()

    return pd.DataFrame(data)


RT_CHECK_OUTLIERS = ('PC 34:2', 'PC 38:4')


def make_qc_rt_check_dataframe():
    """A QC DataFrame whose retention times follow a per-class trend.

    30 PC and 20 PE species on RT = 0.6 x carbons - 0.9 x double bonds
    (PE a minute earlier) plus a little noise; the two RT_CHECK_OUTLIERS
    sit 3 min late. 6 samples, LipidSearch-style columns.
    """
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(0)
    rows = []
    for cls, carbons, offset in (('PC', range(30, 42, 2), 0.0), ('PE', range(32, 40, 2), -1.0)):
        for c in carbons:
            for d in range(5):
                rows.append((f'{cls} {c}:{d}', cls, 0.6 * c - 0.9 * d + offset))
    df = pd.DataFrame(rows, columns=['LipidMolec', 'ClassKey', 'BaseRt'])
    df['BaseRt'] += rng.normal(0, 0.05, len(df))
    df.loc[df['LipidMolec'].isin(RT_CHECK_OUTLIERS), 'BaseRt'] += 3
    df['CalcMass'] = rng.uniform(600, 900, len(df))
    for i in range(1, 7):
        df[f'concentration[s{i}]'] = rng.uniform(500, 5000, len(df))
    return df


def make_qc_bqc_dataframe(n_lipids=20, high_cov_count=3):
    """Build a QC DataFrame with BQC condition and some high-CoV lipids.

    Experiment layout: Control(s1-s3), Treatment(s4-s6), BQC(s7-s8).
    First `high_cov_count` lipids have extreme values in BQC samples
    to guarantee CoV > 30%.

    Returns:
        DataFrame with 8 sample columns.
    """
    import numpy as np
    import pandas as pd

    np.random.seed(42)
    half = n_lipids // 2
    classes = ['PC'] * half + ['PE'] * (n_lipids - half)
    lipids = [f'{cls}({i}:0)' for i, cls in enumerate(classes)]

    data = {
        'LipidMolec': lipids,
        'ClassKey': classes,
    }
    for i in range(1, 9):
        data[f'concentration[s{i}]'] = np.random.uniform(500, 5000, n_lipids).tolist()

    df = pd.DataFrame(data)

    # Make first `high_cov_count` lipids have very high CoV in BQC samples (s7, s8)
    for j in range(high_cov_count):
        df.loc[j, 'concentration[s7]'] = 10.0
        df.loc[j, 'concentration[s8]'] = 50000.0

    return df


# =============================================================================
# Module 2: Quality Check — Fixtures
# =============================================================================

# =============================================================================
# Module Navigation — Wrapper Functions
# =============================================================================

def normalization_ui_script():
    """Module 1 normalization step on a small Generic dataset, no standards.

    Emits ``normalized:<bool>`` so tests can see whether normalized_df is set
    after the step ran with the current widget state.
    """
    import pandas as pd
    import streamlit as st
    from app.adapters.streamlit_adapter import StreamlitAdapter
    from app.constants import FORMAT_GENERIC
    from app.models.experiment import ExperimentConfig
    from app.ui.main_content.normalization import display_normalization_ui
    StreamlitAdapter.initialize_session_state()

    cleaned_df = pd.DataFrame({
        'LipidMolec': ['PC(16:0_18:1)', 'PE(18:0_20:4)'],
        'ClassKey': ['PC', 'PE'],
        'intensity[s1]': [1e6, 2e6],
        'intensity[s2]': [1.1e6, 2.1e6],
        'intensity[s3]': [1.2e6, 2.2e6],
        'intensity[s4]': [1.3e6, 2.3e6],
    })
    experiment = ExperimentConfig(
        n_conditions=2, conditions_list=['Control', 'Treated'],
        number_of_samples_list=[2, 2],
    )
    display_normalization_ui(cleaned_df, None, experiment, FORMAT_GENERIC)
    st.text(f"normalized:{st.session_state.get('normalized_df') is not None}")


def module1_nav_script():
    """Module 1 with navigation buttons (Next + Back to Home).

    Renders navigation buttons that appear when normalized_df is in session state.
    The buttons call the same adapter navigation actions as main_app.py.

    Expects session state keys:
        normalized_df: DataFrame (optional — controls Next button visibility)
        module: str (default 'Data Cleaning, Filtering, & Normalization')
    """
    import streamlit as st
    from app.adapters.streamlit_adapter import StreamlitAdapter
    StreamlitAdapter.initialize_session_state()

    current_module = st.session_state.get('module', 'Data Cleaning, Filtering, & Normalization')
    st.text(f"module:{current_module}")

    normalized_df = st.session_state.get('normalized_df')
    if normalized_df is not None:
        st.text(f"normalized_rows:{normalized_df.shape[0]}")
        if st.button("Next: Quality Check & Analysis →", key='next_module'):
            StreamlitAdapter.go_to_quality_check()
            st.rerun()

    if st.button("← Back to Home", key='back_home_m1'):
        StreamlitAdapter.back_to_home()
        st.rerun()


def module2_nav_script():
    """Module 2 with navigation buttons (Back to Data Processing + Back to Home).

    The buttons call the same adapter navigation actions as main_app.py
    (without QC rendering).

    Expects session state keys:
        normalized_df: DataFrame (required — Module 2 entry gate)
        module: str = 'Quality Check & Analysis'
    """
    import streamlit as st
    from app.adapters.streamlit_adapter import StreamlitAdapter
    StreamlitAdapter.initialize_session_state()

    continuation_df = st.session_state.get('normalized_df')
    if continuation_df is None:
        st.error("No normalized data available. Please complete Module 1 first.")
        if st.button("← Back to Data Processing", key='back_m1_error'):
            st.session_state.module = "Data Cleaning, Filtering, & Normalization"
            st.rerun()
        return

    current_module = st.session_state.get('module', 'unknown')
    st.text(f"module:{current_module}")
    st.text(f"normalized_rows:{continuation_df.shape[0]}")

    # Only store QC result when actually in Module 2 (not after navigating away)
    if current_module == 'Quality Check & Analysis':
        st.session_state.qc_continuation_df = continuation_df

    col1, col2 = st.columns(2)
    with col1:
        if st.button("← Back to Data Processing", key='back_m1'):
            StreamlitAdapter.back_to_data_processing()
            st.rerun()
    with col2:
        if st.button("← Back to Home", key='back_home_m2'):
            StreamlitAdapter.back_to_home()
            st.rerun()


def reset_with_overlapping_widget_script():
    """Renders a widget whose key overlaps a SessionState field, then a
    Back-to-Home button that calls reset_data_state().

    Reproduces the regression where reset_data_state() raised
    StreamlitAPIException because it tried to assign to a session_state key
    (norm_method_selection) after the widget with that key had been
    instantiated in the same script run.

    The test seeds normalized_df via at.session_state before at.run() —
    don't re-seed it inside the script, or the post-reset rerun will
    repopulate it and mask the cleanup.
    """
    import streamlit as st
    from app.adapters.streamlit_adapter import StreamlitAdapter
    StreamlitAdapter.initialize_session_state()

    # Render the widget that triggered the bug — its key matches a
    # SessionState field name. Both norm_method_selection and
    # protein_input_method are the dangerous overlap pair.
    st.radio(
        'Normalization method',
        options=['None', 'Internal Standard'],
        key='norm_method_selection',
    )
    st.radio(
        'Protein input method',
        options=['Upload CSV', 'Manual entry'],
        key='protein_input_method',
    )

    if st.button('← Back to Home', key='back_home_reset'):
        st.session_state.page = 'landing'
        StreamlitAdapter.reset_data_state()
        st.rerun()


# =============================================================================
# Module Navigation — Fixtures
# =============================================================================

@pytest.fixture
def module1_nav_app():
    """Module 1 navigation with normalized_df pre-populated."""
    import pandas as pd

    at = AppTest.from_function(module1_nav_script, default_timeout=DEFAULT_TIMEOUT)
    # Minimal normalized DataFrame
    df = pd.DataFrame({
        'LipidMolec': ['PC(16:0)', 'PE(18:1)'],
        'ClassKey': ['PC', 'PE'],
        'concentration[s1]': [100.0, 200.0],
        'concentration[s2]': [150.0, 250.0],
    })
    at.session_state['normalized_df'] = df
    return at.run()


@pytest.fixture
def module2_nav_app():
    """Module 2 navigation with normalized_df and QC state pre-populated."""
    import pandas as pd

    at = AppTest.from_function(module2_nav_script, default_timeout=DEFAULT_TIMEOUT)
    df = pd.DataFrame({
        'LipidMolec': ['PC(16:0)', 'PE(18:1)'],
        'ClassKey': ['PC', 'PE'],
        'concentration[s1]': [100.0, 200.0],
        'concentration[s2]': [150.0, 250.0],
    })
    at.session_state['normalized_df'] = df
    at.session_state['module'] = 'Quality Check & Analysis'
    # Pre-populate QC state to verify it gets cleared
    at.session_state['qc_continuation_df'] = df.copy()
    at.session_state['qc_bqc_plot'] = 'fake_plot'
    at.session_state['qc_cov_threshold'] = 50
    at.session_state['qc_correlation_plots'] = {'Control': 'fake_corr'}
    at.session_state['qc_pca_plot'] = 'fake_pca'
    at.session_state['qc_samples_removed'] = ['s1']
    return at.run()


# =============================================================================
# Module 1: Main Content — Wrapper Functions
# =============================================================================

def zero_filtering_script():
    """Zero filtering UI with test data from session state.

    Expects session state keys:
        _test_cleaned_df: DataFrame with intensity[s] columns
        _test_experiment: ExperimentConfig
        _test_bqc_label: Optional BQC label string
        _test_data_format: Format string (default 'Generic Format')
    """
    import streamlit as st
    from app.adapters.streamlit_adapter import StreamlitAdapter
    StreamlitAdapter.initialize_session_state()
    from app.ui.zero_filtering import display_zero_filtering_config

    df = st.session_state['_test_cleaned_df']
    experiment = st.session_state['_test_experiment']
    bqc_label = st.session_state.get('_test_bqc_label')
    data_format = st.session_state.get('_test_data_format', 'Generic Format')

    result = display_zero_filtering_config(df, experiment, bqc_label, data_format)
    if result and result[0] is not None:
        st.text(f"filtered_rows:{result[0].shape[0]}")
        st.text(f"removed:{len(result[1])}")
    else:
        st.text("no_result")


def internal_standards_script():
    """Internal standards management UI with test data from session state.

    Expects session state keys:
        _test_cleaned_df: DataFrame with intensity[s] columns
        _test_auto_detected_df: Optional auto-detected standards DataFrame
        _test_experiment: Optional ExperimentConfig (for consistency plots)
    """
    import streamlit as st
    from app.adapters.streamlit_adapter import StreamlitAdapter
    StreamlitAdapter.initialize_session_state()
    from app.ui.main_content.internal_standards import display_manage_internal_standards

    cleaned_df = st.session_state['_test_cleaned_df']
    auto_detected_df = st.session_state.get('_test_auto_detected_df')

    # Set experiment in session state for consistency plots
    if '_test_experiment' in st.session_state:
        st.session_state.experiment = st.session_state['_test_experiment']

    result = display_manage_internal_standards(cleaned_df, auto_detected_df)
    # As main_app does: the chosen standards leave the main data.
    from app.workflows.data_ingestion import DataIngestionWorkflow
    st.session_state.cleaned_df = DataIngestionWorkflow.analysis_frame(cleaned_df, result)
    if result is not None and not result.empty:
        st.text(f"standards_count:{len(result)}")
    else:
        st.text("no_standards")


def normalization_script():
    """Normalization UI with test data from session state.

    Expects session state keys:
        _test_cleaned_df: DataFrame with intensity[s] columns and ClassKey
        _test_intsta_df: Optional internal standards DataFrame
        _test_experiment: ExperimentConfig
        _test_data_format: Format string (default 'Generic Format')
    """
    import streamlit as st
    from app.adapters.streamlit_adapter import StreamlitAdapter
    StreamlitAdapter.initialize_session_state()
    from app.ui.main_content.normalization import display_normalization_ui

    cleaned_df = st.session_state['_test_cleaned_df']
    intsta_df = st.session_state.get('_test_intsta_df')
    experiment = st.session_state['_test_experiment']
    data_format = st.session_state.get('_test_data_format', 'Generic Format')

    result = display_normalization_ui(cleaned_df, intsta_df, experiment, data_format)
    if result is not None:
        st.text(f"normalized_rows:{result.shape[0]}")
    else:
        st.text("not_normalized")


def grade_filtering_script():
    """Grade filtering UI with test data from session state.

    Expects session state keys:
        _test_df: DataFrame with ClassKey and TotalGrade columns
    """
    import streamlit as st
    from app.adapters.streamlit_adapter import StreamlitAdapter
    StreamlitAdapter.initialize_session_state()
    from app.ui.main_content.data_processing import display_grade_filtering_config

    df = st.session_state['_test_df']
    config = display_grade_filtering_config(df)
    if config is not None:
        st.text(f"custom_config:{len(config)}")
        if 'PC' in config:
            st.text("pc_grades:" + ",".join(config['PC']))
    else:
        st.text("default_config")


def quality_filtering_script():
    """Quality filtering UI with MS-DIAL features in session state.

    Expects session state keys:
        msdial_features: dict with 'has_quality_score' and 'has_msms_matched'
    """
    import streamlit as st
    from app.adapters.streamlit_adapter import StreamlitAdapter
    StreamlitAdapter.initialize_session_state()
    from app.ui.main_content.data_processing import display_quality_filtering_config

    config = display_quality_filtering_config()
    if config is not None:
        st.text(f"threshold:{config['total_score_threshold']}")
        st.text(f"msms:{config['require_msms']}")
    else:
        st.text("no_quality_config")


def column_mapping_script():
    """Column mapping display with test data from session state.

    Expects session state keys:
        _test_df: Standardized DataFrame
        _test_data_format: Format string
        column_mapping: DataFrame with Original/Standardized columns
    """
    import streamlit as st
    from app.adapters.streamlit_adapter import StreamlitAdapter
    StreamlitAdapter.initialize_session_state()
    from app.ui.sidebar.column_mapping import display_column_mapping

    df = st.session_state['_test_df']
    data_format = st.session_state.get('_test_data_format', 'Generic Format')

    success, modified_df = display_column_mapping(df, data_format)
    st.text(f"mapping_success:{success}")
    if modified_df is not None:
        st.text(f"modified_cols:{modified_df.shape[1]}")


# =============================================================================
# Module 1: Main Content — Data Builders
# =============================================================================

def make_cleaned_dataframe(n_lipids=20, n_samples=6, classes=None):
    """Build a cleaned DataFrame with intensity columns for Module 1 tests.

    Args:
        n_lipids: Number of lipid rows.
        n_samples: Number of sample columns (intensity[s1]..intensity[sN]).
        classes: Optional list of class names (length n_lipids). Default: half PC, half PE.

    Returns:
        DataFrame with LipidMolec, ClassKey, and intensity columns.
    """
    import numpy as np
    import pandas as pd

    np.random.seed(42)
    if classes is None:
        half = n_lipids // 2
        classes = ['PC'] * half + ['PE'] * (n_lipids - half)
    lipids = [f'{cls}({i}:0)' for i, cls in enumerate(classes)]

    data = {
        'LipidMolec': lipids,
        'ClassKey': classes,
    }
    for i in range(1, n_samples + 1):
        data[f'intensity[s{i}]'] = np.random.uniform(500, 5000, n_lipids).tolist()

    return pd.DataFrame(data)


def make_intsta_dataframe(standards=None):
    """Build an internal standards DataFrame.

    Args:
        standards: Optional list of (lipid_name, class_name) tuples.
            Default: [('PC(15:0_18:1)+D7:(s)', 'PC'), ('PE(15:0_18:1)+D7:(s)', 'PE')]

    Returns:
        DataFrame with LipidMolec, ClassKey, and intensity columns.
    """
    import numpy as np
    import pandas as pd

    np.random.seed(99)
    if standards is None:
        standards = [
            ('PC(15:0_18:1)+D7:(s)', 'PC'),
            ('PE(15:0_18:1)+D7:(s)', 'PE'),
        ]

    data = {
        'LipidMolec': [s[0] for s in standards],
        'ClassKey': [s[1] for s in standards],
    }
    for i in range(1, 7):
        data[f'intensity[s{i}]'] = np.random.uniform(100, 1000, len(standards)).tolist()

    return pd.DataFrame(data)


def make_grade_dataframe(n_lipids=15, classes=None):
    """Build a DataFrame with ClassKey and TotalGrade columns for grade filtering tests.

    Returns:
        DataFrame with LipidMolec, ClassKey, TotalGrade, and intensity columns.
    """
    import numpy as np
    import pandas as pd

    np.random.seed(42)
    if classes is None:
        classes = ['PC'] * 5 + ['PE'] * 5 + ['LPC'] * 3 + ['SM'] * 2
        n_lipids = len(classes)
    grades = ['A', 'B', 'C', 'D', 'A'] * (n_lipids // 5 + 1)
    grades = grades[:n_lipids]
    lipids = [f'{cls}({i}:0)' for i, cls in enumerate(classes)]

    data = {
        'LipidMolec': lipids,
        'ClassKey': classes,
        'TotalGrade': grades,
    }
    for i in range(1, 7):
        data[f'intensity[s{i}]'] = np.random.uniform(500, 5000, n_lipids).tolist()

    return pd.DataFrame(data)


# =============================================================================
# Module 1: Main Content — Fixtures
# =============================================================================

@pytest.fixture
def zero_filter_generic_app():
    """Zero filtering: Generic format, 2x3=6 samples, no BQC."""
    from app.models.experiment import ExperimentConfig

    at = AppTest.from_function(zero_filtering_script, default_timeout=DEFAULT_TIMEOUT)
    at.session_state['_test_cleaned_df'] = make_cleaned_dataframe(n_lipids=20, n_samples=6)
    at.session_state['_test_experiment'] = ExperimentConfig(
        n_conditions=2,
        conditions_list=['Control', 'Treatment'],
        number_of_samples_list=[3, 3],
    )
    at.session_state['_test_bqc_label'] = None
    at.session_state['_test_data_format'] = 'Generic Format'
    return at.run()


@pytest.fixture
def zero_filter_bqc_app():
    """Zero filtering: Generic format, with BQC, Control(3)+Treatment(3)+BQC(2)=8."""
    from app.models.experiment import ExperimentConfig

    at = AppTest.from_function(zero_filtering_script, default_timeout=DEFAULT_TIMEOUT)
    at.session_state['_test_cleaned_df'] = make_cleaned_dataframe(n_lipids=20, n_samples=8)
    at.session_state['_test_experiment'] = ExperimentConfig(
        n_conditions=3,
        conditions_list=['Control', 'Treatment', 'BQC'],
        number_of_samples_list=[3, 3, 2],
    )
    at.session_state['_test_bqc_label'] = 'BQC'
    at.session_state['_test_data_format'] = 'Generic Format'
    return at.run()


@pytest.fixture
def zero_filter_lipidsearch_app():
    """Zero filtering: LipidSearch format, 2x3=6 samples, no BQC."""
    from app.models.experiment import ExperimentConfig

    at = AppTest.from_function(zero_filtering_script, default_timeout=DEFAULT_TIMEOUT)
    at.session_state['_test_cleaned_df'] = make_cleaned_dataframe(n_lipids=20, n_samples=6)
    at.session_state['_test_experiment'] = ExperimentConfig(
        n_conditions=2,
        conditions_list=['Control', 'Treatment'],
        number_of_samples_list=[3, 3],
    )
    at.session_state['_test_bqc_label'] = None
    at.session_state['_test_data_format'] = 'LipidSearch'
    return at.run()


@pytest.fixture
def intsta_with_standards_app():
    """Internal standards management: auto-detected standards present."""
    from app.models.experiment import ExperimentConfig

    at = AppTest.from_function(internal_standards_script, default_timeout=DEFAULT_TIMEOUT)
    at.session_state['_test_cleaned_df'] = make_cleaned_dataframe(n_lipids=20, n_samples=6)
    at.session_state['_test_auto_detected_df'] = make_intsta_dataframe()
    at.session_state['_test_experiment'] = ExperimentConfig(
        n_conditions=2,
        conditions_list=['Control', 'Treatment'],
        number_of_samples_list=[3, 3],
    )
    return at.run()


@pytest.fixture
def intsta_no_standards_app():
    """Internal standards management: no auto-detected standards."""
    at = AppTest.from_function(internal_standards_script, default_timeout=DEFAULT_TIMEOUT)
    at.session_state['_test_cleaned_df'] = make_cleaned_dataframe(n_lipids=20, n_samples=6)
    at.session_state['_test_auto_detected_df'] = None
    return at.run()


@pytest.fixture
def norm_with_standards_app():
    """Normalization: with internal standards, Generic format, 2x3=6 samples."""
    from app.models.experiment import ExperimentConfig

    at = AppTest.from_function(normalization_script, default_timeout=DEFAULT_TIMEOUT)
    at.session_state['_test_cleaned_df'] = make_cleaned_dataframe(n_lipids=20, n_samples=6)
    at.session_state['_test_intsta_df'] = make_intsta_dataframe()
    at.session_state['_test_experiment'] = ExperimentConfig(
        n_conditions=2,
        conditions_list=['Control', 'Treatment'],
        number_of_samples_list=[3, 3],
    )
    at.session_state['_test_data_format'] = 'Generic Format'
    return at.run()


@pytest.fixture
def norm_no_standards_app():
    """Normalization: no internal standards, Generic format, 2x3=6 samples."""
    from app.models.experiment import ExperimentConfig

    at = AppTest.from_function(normalization_script, default_timeout=DEFAULT_TIMEOUT)
    at.session_state['_test_cleaned_df'] = make_cleaned_dataframe(n_lipids=20, n_samples=6)
    at.session_state['_test_intsta_df'] = None
    at.session_state['_test_experiment'] = ExperimentConfig(
        n_conditions=2,
        conditions_list=['Control', 'Treatment'],
        number_of_samples_list=[3, 3],
    )
    at.session_state['_test_data_format'] = 'Generic Format'
    return at.run()


@pytest.fixture
def grade_filtering_app():
    """Grade filtering: LipidSearch data with ClassKey and TotalGrade."""
    at = AppTest.from_function(grade_filtering_script, default_timeout=DEFAULT_TIMEOUT)
    at.session_state['_test_df'] = make_grade_dataframe()
    return at.run()


@pytest.fixture
def quality_filtering_app():
    """Quality filtering: MS-DIAL with quality score available."""
    at = AppTest.from_function(quality_filtering_script, default_timeout=DEFAULT_TIMEOUT)
    from app.services.data_standardization import MSDIALFeatures
    at.session_state['msdial_features'] = MSDIALFeatures(
        has_quality_score=True,
        has_msms_matched=True,
        raw_sample_columns=['s1', 's2', 's3'],
        normalized_sample_columns=[],
    )
    return at.run()


@pytest.fixture
def column_mapping_generic_app():
    """Column mapping: Generic format with mapping DataFrame."""
    import pandas as pd

    at = AppTest.from_function(column_mapping_script, default_timeout=DEFAULT_TIMEOUT)
    cleaned_df = make_cleaned_dataframe(n_lipids=10, n_samples=4)
    at.session_state['_test_df'] = cleaned_df
    at.session_state['_test_data_format'] = 'Generic Format'
    # The column names the standardization service gives the mapping.
    at.session_state['column_mapping'] = pd.DataFrame({
        'original_name': ['LipidMolec', 'col1', 'col2', 'col3', 'col4'],
        'standardized_name': ['LipidMolec', 'intensity[s1]', 'intensity[s2]', 'intensity[s3]', 'intensity[s4]'],
    })
    return at.run()


@pytest.fixture
def column_mapping_generic_rt_app():
    """Column mapping: Generic format whose upload had a retention time column."""
    import pandas as pd

    at = AppTest.from_function(column_mapping_script, default_timeout=DEFAULT_TIMEOUT)
    at.session_state['_test_df'] = make_cleaned_dataframe(n_lipids=10, n_samples=4)
    at.session_state['_test_data_format'] = 'Generic Format'
    at.session_state['column_mapping'] = pd.DataFrame({
        'original_name': ['LipidMolec', 'col1', 'col2', 'col3', 'col4', 'RT'],
        'standardized_name': ['LipidMolec', 'intensity[s1]', 'intensity[s2]', 'intensity[s3]',
                              'intensity[s4]', 'BaseRt'],
    })
    return at.run()


@pytest.fixture
def column_mapping_msdial_app():
    """Column mapping: MS-DIAL format with override available."""
    import pandas as pd

    at = AppTest.from_function(column_mapping_script, default_timeout=DEFAULT_TIMEOUT)
    cleaned_df = make_cleaned_dataframe(n_lipids=10, n_samples=4)
    at.session_state['_test_df'] = cleaned_df
    at.session_state['_test_data_format'] = 'MS-DIAL'
    at.session_state['column_mapping'] = pd.DataFrame({
        'Original': ['Metabolite name', 's1', 's2', 's3', 's4'],
        'Standardized': ['LipidMolec', 'intensity[s1]', 'intensity[s2]', 'intensity[s3]', 'intensity[s4]'],
    })
    at.session_state['msdial_features'] = {
        'has_normalized_data': False,
        'raw_sample_columns': ['s1', 's2', 's3', 's4'],
        'normalized_sample_columns': [],
        'has_quality_score': True,
        'has_msms_matched': False,
        'actual_columns': ['Metabolite name', 'Total score', 's1', 's2', 's3', 's4'],
    }
    return at.run()


@pytest.fixture
def qc_generic_app():
    """QC module: Generic format, no BQC, 2x3=6 samples, 20 lipids."""
    from app.models.experiment import ExperimentConfig

    at = AppTest.from_function(qc_module_script, default_timeout=DEFAULT_TIMEOUT)
    at.session_state['_test_df'] = make_qc_dataframe(n_lipids=20, n_samples=6)
    at.session_state['_test_experiment'] = ExperimentConfig(
        n_conditions=2,
        conditions_list=['Control', 'Treatment'],
        number_of_samples_list=[3, 3],
    )
    at.session_state['_test_bqc_label'] = None
    at.session_state['_test_format_type'] = 'Generic Format'
    return at.run()


@pytest.fixture
def qc_bqc_app():
    """QC module: Generic format, with BQC, Control(3)+Treatment(3)+BQC(2)=8."""
    from app.models.experiment import ExperimentConfig

    at = AppTest.from_function(qc_module_script, default_timeout=DEFAULT_TIMEOUT)
    at.session_state['_test_df'] = make_qc_bqc_dataframe(n_lipids=20, high_cov_count=3)
    at.session_state['_test_experiment'] = ExperimentConfig(
        n_conditions=3,
        conditions_list=['Control', 'Treatment', 'BQC'],
        number_of_samples_list=[3, 3, 2],
    )
    at.session_state['_test_bqc_label'] = 'BQC'
    at.session_state['_test_format_type'] = 'Generic Format'
    return at.run()


@pytest.fixture
def qc_lipidsearch_app():
    """QC module: LipidSearch format, no BQC, 2x3=6 samples, with RT columns."""
    from app.models.experiment import ExperimentConfig

    at = AppTest.from_function(qc_module_script, default_timeout=DEFAULT_TIMEOUT)
    at.session_state['_test_df'] = make_qc_dataframe(
        n_lipids=20, n_samples=6, with_rt=True
    )
    at.session_state['_test_experiment'] = ExperimentConfig(
        n_conditions=2,
        conditions_list=['Control', 'Treatment'],
        number_of_samples_list=[3, 3],
    )
    at.session_state['_test_bqc_label'] = None
    at.session_state['_test_format_type'] = 'LipidSearch'
    return at.run()


@pytest.fixture
def qc_rt_check_app():
    """QC module: LipidSearch format, 2x3=6 samples, retention times on a
    per-class trend with two outliers (make_qc_rt_check_dataframe)."""
    from app.models.experiment import ExperimentConfig

    at = AppTest.from_function(qc_module_script, default_timeout=DEFAULT_TIMEOUT)
    at.session_state['_test_df'] = make_qc_rt_check_dataframe()
    at.session_state['_test_experiment'] = ExperimentConfig(
        n_conditions=2,
        conditions_list=['Control', 'Treatment'],
        number_of_samples_list=[3, 3],
    )
    at.session_state['_test_bqc_label'] = None
    at.session_state['_test_format_type'] = 'LipidSearch'
    return at.run()


@pytest.fixture
def qc_small_app():
    """QC module: Generic format, no BQC, 2x2=4 samples (for PCA removal tests)."""
    from app.models.experiment import ExperimentConfig

    at = AppTest.from_function(qc_module_script, default_timeout=DEFAULT_TIMEOUT)
    at.session_state['_test_df'] = make_qc_dataframe(n_lipids=10, n_samples=4)
    at.session_state['_test_experiment'] = ExperimentConfig(
        n_conditions=2,
        conditions_list=['Control', 'Treatment'],
        number_of_samples_list=[2, 2],
    )
    at.session_state['_test_bqc_label'] = None
    at.session_state['_test_format_type'] = 'Generic Format'
    return at.run()


# =============================================================================
# Module 3: Analysis — Wrapper Functions
# =============================================================================

def analysis_module_script():
    """Run Analysis module with test data from session state.

    Expects session state keys:
        _test_df: DataFrame with concentration[s] columns, LipidMolec, ClassKey
        _test_experiment: ExperimentConfig
        _test_bqc_label: Optional BQC label string
        _test_format_type: Format string (default 'Generic Format')
    """
    import streamlit as st
    from app.adapters.streamlit_adapter import StreamlitAdapter
    StreamlitAdapter.initialize_session_state()
    # Initialize analysis_all_plots dict (normally done by main_app.py routing)
    if not st.session_state.get('analysis_all_plots'):
        st.session_state.analysis_all_plots = {}
    from app.ui.main_content.analysis import display_analysis_module

    df = st.session_state['_test_df']
    experiment = st.session_state['_test_experiment']
    bqc_label = st.session_state.get('_test_bqc_label')
    format_type = st.session_state.get('_test_format_type', 'Generic Format')

    display_analysis_module(
        df=df,
        experiment=experiment,
        bqc_label=bqc_label,
        format_type=format_type,
    )
    st.text("analysis_rendered:ok")


def qc_and_analysis_script():
    """Run the QC module and feed its output to the Analysis module, as
    main_app.py's _display_module2_and_3() does.

    Expects session state keys:
        _test_df: DataFrame with concentration[s] columns, LipidMolec, ClassKey
        _test_experiment: ExperimentConfig
    """
    import streamlit as st
    from app.adapters.streamlit_adapter import StreamlitAdapter
    StreamlitAdapter.initialize_session_state()
    if not st.session_state.get('analysis_all_plots'):
        st.session_state.analysis_all_plots = {}
    from app.ui.main_content.quality_check import display_quality_check_module
    from app.ui.main_content.analysis import display_analysis_module

    qc_df, updated_exp = display_quality_check_module(
        continuation_df=st.session_state['_test_df'],
        experiment=st.session_state['_test_experiment'],
        bqc_label=None,
        format_type='Generic Format',
    )
    display_analysis_module(
        df=qc_df,
        experiment=updated_exp,
        bqc_label=None,
        format_type='Generic Format',
    )


class FakeUpload(io.BytesIO):
    """What st.file_uploader returns for an uploaded file: readable like a
    file, with getvalue(), a name, a size and a file_id."""

    def __init__(self, name: str, data: bytes):
        super().__init__(data)
        self.name = name
        self.size = len(data)
        self.file_id = f"fake-{name}-{len(data)}"


@pytest.fixture
def fake_uploads(monkeypatch):
    """Files to hand to file uploaders, keyed by a fragment of the label.

    AppTest cannot upload files, but it runs the app in this process, so
    every file_uploader (st. and st.sidebar.) goes through the patched
    DeltaGenerator method: the widget still renders, and an uploader whose
    label contains a key of the returned dict gets that FakeUpload.
    """
    import streamlit
    from streamlit.delta_generator import DeltaGenerator

    uploads = {}
    original = DeltaGenerator.file_uploader

    def _file_uploader(self, label, *args, **kwargs):
        rendered = original(self, label, *args, **kwargs)
        for fragment, upload in uploads.items():
            if fragment in label:
                # Each run gets the file unread, as from a real uploader.
                upload.seek(0)
                return upload
        return rendered

    monkeypatch.setattr(DeltaGenerator, 'file_uploader', _file_uploader)
    # st.file_uploader was bound to the main container at import time.
    monkeypatch.setattr(
        streamlit, 'file_uploader',
        lambda *args, **kwargs: _file_uploader(streamlit._main, *args, **kwargs),
    )
    return uploads


@pytest.fixture
def captured_downloads(monkeypatch):
    """Record the data behind every st.download_button, keyed by widget key.

    AppTest runs scripts in this process, so patching the module attribute
    reaches every ``st.download_button`` call the app makes.
    """
    import streamlit

    captured = {}
    original = streamlit.download_button

    def _capture(label, data=None, *args, key=None, **kwargs):
        captured[key] = data
        return original(label, data, *args, key=key, **kwargs)

    monkeypatch.setattr(streamlit, 'download_button', _capture)
    return captured


def module3_nav_script():
    """Combined Module 2+3 navigation buttons (Back to Data Processing + Back to Home).

    The buttons call the same adapter navigation actions as main_app.py's
    _display_module2_and_3() (without rendering).

    Expects session state keys:
        qc_continuation_df: DataFrame (optional — analysis data source)
        normalized_df: DataFrame (fallback data source)
        module: str = 'Quality Check & Analysis'
    """
    import streamlit as st
    from app.adapters.streamlit_adapter import StreamlitAdapter
    StreamlitAdapter.initialize_session_state()

    analysis_df = st.session_state.get('qc_continuation_df')
    if analysis_df is None:
        analysis_df = st.session_state.get('normalized_df')
    if analysis_df is None:
        st.error("No data available. Please complete Module 1 first.")
        if st.button("← Back to Data Processing", key="back_processing_error"):
            st.session_state.module = "Data Cleaning, Filtering, & Normalization"
            st.rerun()
        return

    current_module = st.session_state.get('module', 'unknown')
    st.text(f"module:{current_module}")
    st.text(f"analysis_rows:{analysis_df.shape[0]}")

    col1, col2 = st.columns(2)
    with col1:
        if st.button("← Back to Data Processing", key="back_processing_module2"):
            StreamlitAdapter.back_to_data_processing()
            st.rerun()
    with col2:
        if st.button("← Back to Home", key="back_home_module2"):
            StreamlitAdapter.back_to_home()
            st.rerun()


# =============================================================================
# Module 3: Analysis — Data Builders
# =============================================================================

def make_analysis_dataframe(n_lipids=20, n_samples=6, detailed_fa=False,
                            condition_effect=False):
    """Build an analysis-ready DataFrame with concentration columns.

    Args:
        n_lipids: Number of lipid rows.
        n_samples: Number of sample columns (concentration[s1]..concentration[sN]).
        detailed_fa: Use detailed fatty acid names (e.g., PC(16:0_18:1)) instead
                     of consolidated (e.g., PC(34:1)).
        condition_effect: Give the second half of the samples a large,
            low-variance shift so between-condition tests come out
            significant. The default (independent uniform draws) has too much
            within-group spread to ever trip a p < 0.05 threshold, which
            leaves significance-annotation paths untested.

    Returns:
        DataFrame with LipidMolec, ClassKey, and concentration columns.
    """
    import numpy as np
    import pandas as pd

    np.random.seed(42)
    half = n_lipids // 2
    classes = ['PC'] * half + ['PE'] * (n_lipids - half)

    if detailed_fa:
        lipids = []
        for i, cls in enumerate(classes):
            c1 = 14 + (i % 6)  # chain1: 14-19
            c2 = 16 + (i % 5)  # chain2: 16-20
            d1 = i % 2          # double bonds: 0 or 1
            d2 = (i + 1) % 3    # double bonds: 0, 1, or 2
            lipids.append(f'{cls} {c1}:{d1}_{c2}:{d2}')
    else:
        lipids = [f'{cls} {30 + i}:{i % 3}' for i, cls in enumerate(classes)]

    data = {
        'LipidMolec': lipids,
        'ClassKey': classes,
    }

    # Drawn only in the condition_effect case so the default path consumes
    # the RNG in exactly the same order as before.
    base = np.random.uniform(500, 5000, n_lipids) if condition_effect else None

    for i in range(1, n_samples + 1):
        if condition_effect:
            multiplier = 5.0 if i > n_samples // 2 else 1.0
            values = base * multiplier * np.random.normal(1.0, 0.02, n_lipids)
        else:
            values = np.random.uniform(500, 5000, n_lipids)
        data[f'concentration[s{i}]'] = values.tolist()

    return pd.DataFrame(data)


# =============================================================================
# Module 3: Analysis — Fixtures
# =============================================================================

@pytest.fixture
def analysis_generic_app():
    """Analysis module: Generic format, 2x3=6 samples, 20 lipids, consolidated names."""
    from app.models.experiment import ExperimentConfig

    at = AppTest.from_function(analysis_module_script, default_timeout=DEFAULT_TIMEOUT)
    at.session_state['_test_df'] = make_analysis_dataframe(n_lipids=20, n_samples=6)
    at.session_state['_test_experiment'] = ExperimentConfig(
        n_conditions=2,
        conditions_list=['Control', 'Treatment'],
        number_of_samples_list=[3, 3],
    )
    at.session_state['_test_bqc_label'] = None
    at.session_state['_test_format_type'] = 'Generic Format'
    return at.run()


@pytest.fixture
def analysis_significant_app():
    """Analysis module with a strong between-condition effect, so significance
    annotations are actually drawn on the saturation plots."""
    from app.models.experiment import ExperimentConfig

    at = AppTest.from_function(analysis_module_script, default_timeout=DEFAULT_TIMEOUT)
    at.session_state['_test_df'] = make_analysis_dataframe(
        n_lipids=20, n_samples=6, condition_effect=True,
    )
    at.session_state['_test_experiment'] = ExperimentConfig(
        n_conditions=2,
        conditions_list=['Control', 'Treatment'],
        number_of_samples_list=[3, 3],
    )
    at.session_state['_test_bqc_label'] = None
    at.session_state['_test_format_type'] = 'Generic Format'
    return at.run()


@pytest.fixture
def analysis_detailed_fa_app():
    """Analysis module: Generic format, 2x3=6 samples, 20 lipids, detailed FA names."""
    from app.models.experiment import ExperimentConfig

    at = AppTest.from_function(analysis_module_script, default_timeout=DEFAULT_TIMEOUT)
    at.session_state['_test_df'] = make_analysis_dataframe(
        n_lipids=20, n_samples=6, detailed_fa=True,
    )
    at.session_state['_test_experiment'] = ExperimentConfig(
        n_conditions=2,
        conditions_list=['Control', 'Treatment'],
        number_of_samples_list=[3, 3],
    )
    at.session_state['_test_bqc_label'] = None
    at.session_state['_test_format_type'] = 'Generic Format'
    return at.run()


@pytest.fixture
def analysis_three_cond_app():
    """Analysis module: 3 conditions x 3 samples = 9 samples, 20 lipids."""
    from app.models.experiment import ExperimentConfig

    at = AppTest.from_function(analysis_module_script, default_timeout=DEFAULT_TIMEOUT)
    at.session_state['_test_df'] = make_analysis_dataframe(n_lipids=20, n_samples=9)
    at.session_state['_test_experiment'] = ExperimentConfig(
        n_conditions=3,
        conditions_list=['Control', 'Treatment', 'Vehicle'],
        number_of_samples_list=[3, 3, 3],
    )
    at.session_state['_test_bqc_label'] = None
    at.session_state['_test_format_type'] = 'Generic Format'
    return at.run()


@pytest.fixture
def analysis_single_cond_app():
    """Analysis module: single condition (no pairwise stats possible)."""
    from app.models.experiment import ExperimentConfig

    at = AppTest.from_function(analysis_module_script, default_timeout=DEFAULT_TIMEOUT)
    at.session_state['_test_df'] = make_analysis_dataframe(n_lipids=20, n_samples=3)
    at.session_state['_test_experiment'] = ExperimentConfig(
        n_conditions=1,
        conditions_list=['Control'],
        number_of_samples_list=[3],
    )
    at.session_state['_test_bqc_label'] = None
    at.session_state['_test_format_type'] = 'Generic Format'
    return at.run()


@pytest.fixture
def module3_nav_app():
    """Module 3 navigation with analysis data pre-populated."""
    at = AppTest.from_function(module3_nav_script, default_timeout=DEFAULT_TIMEOUT)
    df = make_analysis_dataframe(n_lipids=10, n_samples=6)
    at.session_state['qc_continuation_df'] = df
    at.session_state['normalized_df'] = df.copy()
    at.session_state['module'] = 'Quality Check & Analysis'
    # Pre-populate analysis state to verify it gets cleared
    at.session_state['analysis_all_plots'] = {'bar': 'fake'}
    return at.run()
