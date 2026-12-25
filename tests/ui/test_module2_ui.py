"""
UI tests for Module 2: Quality Check and Anomaly Detection.

Tests use Streamlit's AppTest framework with wrapper functions from conftest.py.
The QC module is parameterized via session state (_test_df, _test_experiment, etc.)
to test different data scenarios without importing main_app.py.

23 tests across 6 groups covering:
1. Entry point — validation errors, format resolution
2. Box plots — rendering, download buttons
3. BQC assessment — skip/show, threshold, filter yes/no, lipid removal
4. Retention time — hidden for Generic, visible for LipidSearch, modes
4b. Retention time consistency — flags, defaults, remove/keep flagged
5. Correlation — condition selectbox, sample type info
6. PCA — multiselect, sample removal, min-2 error
"""

from streamlit.testing.v1 import AppTest

from tests.ui.conftest import (
    DEFAULT_TIMEOUT,
    RT_CHECK_OUTLIERS,
    qc_module_script,
)


# =============================================================================
# Group 1: Entry Point (2 tests)
# =============================================================================

class TestQCEntryPoint:
    """Tests for QC module entry point — validation and format resolution."""

    def test_validation_errors_displayed(self):
        """Empty DataFrame triggers validation error messages."""
        import pandas as pd
        from app.models.experiment import ExperimentConfig

        at = AppTest.from_function(
            qc_module_script, default_timeout=DEFAULT_TIMEOUT
        )
        at.session_state['_test_df'] = pd.DataFrame()
        at.session_state['_test_experiment'] = ExperimentConfig(
            n_conditions=2,
            conditions_list=['Control', 'Treatment'],
            number_of_samples_list=[3, 3],
        )
        at.run()
        error_values = [e.value for e in at.error]
        assert any("empty" in v.lower() for v in error_values)

    def test_module_renders_without_error(self, qc_generic_app):
        """Valid data renders the QC module without exceptions."""
        at = qc_generic_app
        assert not at.exception
        # Subheader should be rendered
        subheader_values = [s.value for s in at.subheader]
        assert any("Quality Check" in v for v in subheader_values)


# =============================================================================
# Group 2: Box Plots (3 tests)
# =============================================================================

class TestBoxPlots:
    """Tests for box plot section rendering."""

    def test_box_plots_no_exceptions(self, qc_generic_app):
        """Box plots section renders without exceptions."""
        at = qc_generic_app
        assert not at.exception

    def test_box_plots_output_rows(self, qc_generic_app):
        """QC module returns correct row count in output text."""
        at = qc_generic_app
        text_values = [t.value for t in at.text]
        assert any("qc_rows:20" in v for v in text_values)

    def test_box_plots_output_samples(self, qc_generic_app):
        """QC module returns correct sample count in output text."""
        at = qc_generic_app
        text_values = [t.value for t in at.text]
        assert any("qc_samples:6" in v for v in text_values)


# =============================================================================
# Group 3: BQC Assessment (7 tests)
# =============================================================================

class TestBQCAssessment:
    """Tests for BQC quality assessment section."""

    def test_bqc_skipped_no_label(self, qc_generic_app):
        """When bqc_label is None, BQC widgets are not rendered."""
        at = qc_generic_app
        # bqc_cov_threshold and bqc_filter_choice should NOT exist
        bqc_thresholds = [n for n in at.number_input if n.key == 'bqc_cov_threshold']
        bqc_filters = [r for r in at.radio if r.key == 'bqc_filter_choice']
        assert len(bqc_thresholds) == 0
        assert len(bqc_filters) == 0

    def test_bqc_section_is_open_by_default(self, qc_bqc_app):
        """The CoV filter is the first thing users must consider on this page,
        so its section must not start collapsed."""
        at = qc_bqc_app
        bqc = [e for e in at.expander if 'BQC' in e.label]
        assert len(bqc) == 1
        assert bqc[0].proto.expanded is True

    def test_bqc_threshold_default_30(self, qc_bqc_app):
        """BQC CoV threshold input defaults to 30."""
        at = qc_bqc_app
        threshold = at.number_input(key='bqc_cov_threshold')
        assert threshold is not None
        assert threshold.value == 30

    def test_bqc_filter_radio_default_no(self, qc_bqc_app):
        """BQC filter radio defaults to 'No'."""
        at = qc_bqc_app
        radio = at.radio(key='bqc_filter_choice')
        assert radio is not None
        assert radio.value == 'No'

    def test_bqc_no_filter_success_message(self, qc_bqc_app):
        """With filter=No, success message 'No lipids removed' appears."""
        at = qc_bqc_app
        success_values = [s.value for s in at.success]
        assert any("No lipids removed" in v for v in success_values)

    def test_bqc_threshold_stored_in_session(self, qc_bqc_app):
        """CoV threshold is stored in session state."""
        at = qc_bqc_app
        assert at.session_state['qc_cov_threshold'] == 30

    def test_bqc_filter_yes_shows_warning(self, qc_bqc_app):
        """Setting filter to 'Yes' shows removal warning for high-CoV lipids."""
        at = qc_bqc_app
        at.radio(key='bqc_filter_choice').set_value('Yes').run()
        assert not at.exception
        # Should show warning about removed lipids (3 high-CoV lipids)
        warning_values = [w.value for w in at.warning]
        assert any("Removed" in v for v in warning_values)

    def test_bqc_filter_yes_reduces_rows(self, qc_bqc_app):
        """Setting filter to 'Yes' reduces row count from original 20."""
        at = qc_bqc_app
        at.radio(key='bqc_filter_choice').set_value('Yes').run()
        text_values = [t.value for t in at.text]
        # Extract row count — should be less than original 20
        row_texts = [v for v in text_values if v.startswith("qc_rows:")]
        assert len(row_texts) == 1
        row_count = int(row_texts[0].split(":")[1])
        assert row_count < 20


# =============================================================================
# Group 4: Retention Time (4 tests)
# =============================================================================

class TestRetentionTime:
    """Tests for retention time analysis section."""

    def test_rt_hidden_generic(self, qc_generic_app):
        """Generic format does not show retention time radio."""
        at = qc_generic_app
        rt_radios = [r for r in at.radio if r.key == 'rt_viewing_mode']
        assert len(rt_radios) == 0

    def test_rt_visible_lipidsearch(self, qc_lipidsearch_app):
        """LipidSearch format shows retention time viewing mode radio."""
        at = qc_lipidsearch_app
        rt_radio = at.radio(key='rt_viewing_mode')
        assert rt_radio is not None

    def test_rt_default_comparison_mode(self, qc_lipidsearch_app):
        """Default RT viewing mode is 'Comparison Mode'."""
        at = qc_lipidsearch_app
        rt_radio = at.radio(key='rt_viewing_mode')
        assert rt_radio.value == 'Comparison Mode'

    def test_rt_class_selection_exists(self, qc_lipidsearch_app):
        """Class selection multiselect exists in comparison mode."""
        at = qc_lipidsearch_app
        class_select = at.multiselect(key='rt_class_selection')
        assert class_select is not None
        # Should have PC and PE as options (from our test data)
        assert len(class_select.value) > 0

    def test_no_classes_drops_report_figure(self, qc_lipidsearch_app):
        """Regression: with every class deselected the section stopped but
        kept its last plot, which the PDF report then included."""
        at = qc_lipidsearch_app
        assert at.session_state['qc_retention_time_plot'] is not None
        at.multiselect(key='rt_class_selection').set_value([]).run()
        assert not at.exception
        assert 'Please select at least one lipid class.' in [w.value for w in at.warning]
        assert at.session_state['qc_retention_time_plot'] is None

    def test_individual_mode_stores_its_first_plot(self, qc_lipidsearch_app):
        at = qc_lipidsearch_app
        comparison = at.session_state['qc_retention_time_plot']
        at.radio(key='rt_viewing_mode').set_value('Individual Mode').run()
        assert not at.exception
        individual = at.session_state['qc_retention_time_plot']
        assert individual is not None and individual is not comparison


# =============================================================================
# Group 4b: Retention Time Consistency Check
# =============================================================================

def _qc_rows(at) -> int:
    rows = [t.value for t in at.text if t.value.startswith("qc_rows:")]
    return int(rows[0].split(":")[1])


class TestRetentionTimeCheck:
    """The per-class retention time trend check and its filter."""

    def test_hidden_generic(self, qc_generic_app):
        assert not [n for n in qc_generic_app.number_input if n.key == 'rt_check_threshold']

    def test_one_expander_with_the_mass_plots(self, qc_rt_check_app):
        at = qc_rt_check_app
        rt, = [e for e in at.expander if 'Retention Time' in e.label]
        assert rt.label == 'Retention Time Analysis'
        keys = [w.key for w in rt.radio] + [w.key for w in rt.number_input]
        assert {'rt_viewing_mode', 'rt_check_threshold', 'rt_check_min_deviation'} <= set(keys)

    def test_flags_the_outliers(self, qc_rt_check_app):
        at = qc_rt_check_app
        assert not at.exception
        assert any("2 of 50 species" in w.value for w in at.warning)
        tables = [d.value for d in at.dataframe if 'Deviation' in d.value.columns]
        assert sorted(tables[0]['LipidMolec']) == sorted(RT_CHECK_OUTLIERS)

    def test_defaults_flag_only(self, qc_rt_check_app):
        at = qc_rt_check_app
        assert at.number_input(key='rt_check_threshold').value == 3.0
        assert at.number_input(key='rt_check_min_deviation').value == 0.2
        assert at.radio(key='rt_check_filter_choice').value == 'No'
        assert _qc_rows(at) == 50

    def test_remove_flagged(self, qc_rt_check_app):
        at = qc_rt_check_app
        at.radio(key='rt_check_filter_choice').set_value('Yes').run()
        assert not at.exception
        assert _qc_rows(at) == 48
        assert not set(RT_CHECK_OUTLIERS) & set(at.session_state['qc_continuation_df']['LipidMolec'])

    def test_keep_despite_flag(self, qc_rt_check_app):
        at = qc_rt_check_app
        at.radio(key='rt_check_filter_choice').set_value('Yes').run()
        at.multiselect(key='rt_check_keep').set_value([RT_CHECK_OUTLIERS[0]]).run()
        assert not at.exception
        assert _qc_rows(at) == 49
        assert at.session_state['_preserved_rt_check_keep'] == [RT_CHECK_OUTLIERS[0]]

    def test_threshold_changes_flags(self, qc_rt_check_app):
        at = qc_rt_check_app
        # The outliers are 3 min out on a 0.05 min spread: far past any threshold,
        # but a minimum deviation above 3 min spares them.
        at.number_input(key='rt_check_min_deviation').set_value(3.5).run()
        assert not at.exception
        assert any("0 of 50 species" in s.value for s in at.success)
        assert at.session_state['_preserved_rt_check_min_deviation'] == 3.5

    def test_low_signal_outliers_are_marked(self, qc_rt_check_app):
        at = qc_rt_check_app
        df = at.session_state['_test_df'].copy()
        weak = df['LipidMolec'] == RT_CHECK_OUTLIERS[0]
        df.loc[weak, [c for c in df.columns if c.startswith('concentration[')]] = 1.0
        at.session_state['_test_df'] = df
        at.run()
        assert not at.exception
        assert any("1 of them low signal" in w.value for w in at.warning)
        table = next(d.value for d in at.dataframe if 'LowSignal' in d.value.columns)
        assert table.set_index('LipidMolec')['LowSignal'].to_dict() == {
            RT_CHECK_OUTLIERS[0]: True, RT_CHECK_OUTLIERS[1]: False,
        }

    def test_one_class_plot(self, qc_rt_check_app):
        at = qc_rt_check_app
        group = at.selectbox(key='rt_check_group')
        assert group.options[:2] == ['All classes', 'PC']
        group.set_value('PE').run()
        assert not at.exception

    def test_pdf_plot_shows_every_class(self, qc_rt_check_app):
        at = qc_rt_check_app
        assert at.session_state['qc_rt_check_plot'].layout.title.text == 'All classes'
        at.selectbox(key='rt_check_group').set_value('PE').run()
        assert at.session_state['qc_rt_check_plot'].layout.title.text == 'All classes'

    def test_no_pdf_plot_without_retention_times(self, qc_generic_app):
        assert qc_generic_app.session_state['qc_rt_check_plot'] is None

    def test_reports_learn_removed_and_kept(self, qc_rt_check_app):
        at = qc_rt_check_app
        assert at.session_state['qc_rt_check_removed'] == []
        at.radio(key='rt_check_filter_choice').set_value('Yes').run()
        assert sorted(at.session_state['qc_rt_check_removed']) == sorted(RT_CHECK_OUTLIERS)
        at.multiselect(key='rt_check_keep').set_value([RT_CHECK_OUTLIERS[0]]).run()
        assert at.session_state['qc_rt_check_removed'] == [RT_CHECK_OUTLIERS[1]]
        assert at.session_state['qc_rt_check_kept'] == [RT_CHECK_OUTLIERS[0]]
        assert any("1 species kept despite a retention time flag" in w.value
                   for w in at.warning)
        at.radio(key='rt_check_filter_choice').set_value('No').run()
        assert at.session_state['qc_rt_check_removed'] == []
        assert at.session_state['qc_rt_check_kept'] == []

    def test_flags_red_on_class_plots(self, qc_rt_check_app):
        at = qc_rt_check_app
        at.radio(key='rt_viewing_mode').set_value('Individual Mode').run()
        assert not at.exception
        pc = at.session_state['qc_retention_time_plot']
        assert pc.layout.title.text == 'PC'
        red, = [t for t in pc.data if t.name == 'Flagged']
        assert sorted(red.text) == sorted(RT_CHECK_OUTLIERS)
        assert red.marker.color == 'red'
        # The class plots follow the check's settings.
        at.number_input(key='rt_check_min_deviation').set_value(3.5).run()
        assert [t.name for t in at.session_state['qc_retention_time_plot'].data] == ['Consistent']

    def test_changed_setting_noted(self, qc_rt_check_app):
        at = qc_rt_check_app
        at.number_input(key='rt_check_threshold').set_value(4.0).run()
        assert any("threshold: 4 SD (default 3 SD)" in w.value for w in at.warning)


# =============================================================================
# Group 5: Correlation (3 tests)
# =============================================================================

class TestCorrelation:
    """Tests for pairwise correlation analysis section."""

    def test_correlation_condition_selectbox(self, qc_generic_app):
        """Correlation condition selectbox exists with eligible conditions."""
        at = qc_generic_app
        selectbox = at.selectbox(key='corr_condition')
        assert selectbox is not None
        # Both conditions have 3 replicates (>1), so both eligible
        assert 'Control' in selectbox.options
        assert 'Treatment' in selectbox.options

    def test_correlation_bio_replicate_info(self, qc_generic_app):
        """Without BQC, shows biological replicates info."""
        at = qc_generic_app
        info_values = [i.value for i in at.info]
        assert any("Biological replicates" in v for v in info_values)

    def test_correlation_bqc_condition_is_technical(self, qc_bqc_app):
        """The BQC condition's samples are technical replicates (r >= 0.8)."""
        at = qc_bqc_app
        at.selectbox(key='corr_condition').set_value('BQC').run()
        info_values = [i.value for i in at.info]
        assert any("Technical replicates" in v for v in info_values)

    def test_correlation_other_conditions_stay_biological(self, qc_bqc_app):
        """Regression: any experiment with a BQC condition labelled every
        condition "Technical replicates" and judged WT/KO replicates against
        the 0.8 technical threshold instead of 0.7."""
        at = qc_bqc_app
        at.selectbox(key='corr_condition').set_value('Control').run()
        info_values = [i.value for i in at.info]
        assert any("Biological replicates" in v for v in info_values)
        assert not any("Technical replicates" in v for v in info_values)


# =============================================================================
# Group 6: PCA Analysis (4 tests)
# =============================================================================

class TestPCA:
    """Tests for PCA analysis section."""

    def test_pca_multiselect_exists(self, qc_generic_app):
        """PCA sample removal multiselect exists."""
        at = qc_generic_app
        ms = at.multiselect(key='pca_samples_remove')
        assert ms is not None
        # Options should be all samples
        assert 's1' in ms.options
        assert 's6' in ms.options

    def test_pca_stores_plot_in_session(self, qc_generic_app):
        """PCA plot is stored in session state."""
        at = qc_generic_app
        assert at.session_state['qc_pca_plot'] is not None

    def test_pca_group_multiselect_exists(self, qc_generic_app):
        """PCA whole-group exclusion multiselect exists with condition options."""
        at = qc_generic_app
        ms = at.multiselect(key='pca_groups_remove')
        assert ms is not None
        assert 'Control' in ms.options
        assert 'Treatment' in ms.options

    def test_pca_exclude_group_removes_all_its_samples(self, qc_generic_app):
        """Excluding a whole group drops all its samples from downstream analyses."""
        at = qc_generic_app
        at.multiselect(key='pca_groups_remove').set_value(['Control']).run()
        assert not at.exception
        # Control = s1-s3, so all three are excluded.
        assert set(at.session_state['qc_samples_removed']) == {'s1', 's2', 's3'}
        text_values = [t.value for t in at.text]
        assert any("qc_samples:3" in v for v in text_values)

    def test_pca_remove_samples_updates_state(self, qc_generic_app):
        """Removing samples updates qc_samples_removed in session state."""
        at = qc_generic_app
        at.multiselect(key='pca_samples_remove').set_value(['s1']).run()
        assert not at.exception
        assert at.session_state['qc_samples_removed'] == ['s1']
        # Output should show 5 samples remaining
        text_values = [t.value for t in at.text]
        assert any("qc_samples:5" in v for v in text_values)

    def test_pca_removal_persists_the_updated_experiment(self, qc_generic_app):
        """The QC module stores the post-removal ExperimentConfig alongside
        qc_continuation_df. Consumers outside Module 3 (the AI Studio's
        pipeline import) read it from session state; Module 3 gets it as a
        return value, so without this it was never persisted and the pre-QC
        experiment would claim samples the QC frame no longer has."""
        at = qc_generic_app
        at.multiselect(key='pca_samples_remove').set_value(['s1']).run()
        assert not at.exception
        qc_experiment = at.session_state['qc_experiment']
        assert sum(qc_experiment.number_of_samples_list) == 5
        # And it agrees with the frame it is stored beside.
        qc_df = at.session_state['qc_continuation_df']
        conc_cols = [c for c in qc_df.columns if c.startswith('concentration[')]
        assert len(conc_cols) == 5

    def test_pca_min_2_error(self, qc_small_app):
        """Removing all but 1 sample shows min-2 error."""
        at = qc_small_app
        # 4 samples total, remove 3 → only 1 left → error
        at.multiselect(key='pca_samples_remove').set_value(
            ['s1', 's2', 's3']
        ).run()
        assert not at.exception
        error_values = [e.value for e in at.error]
        assert any("At least two samples" in v for v in error_values)

    def test_pca_min_2_error_drops_report_figure(self, qc_small_app):
        """Regression: the error stopped the section before plotting, but
        the PCA plot of the previous selection stayed for the PDF report."""
        at = qc_small_app
        assert at.session_state['qc_pca_plot'] is not None
        at.multiselect(key='pca_samples_remove').set_value(['s1', 's2', 's3']).run()
        assert not at.exception
        assert at.session_state['qc_pca_plot'] is None


class TestQcInputNames:

    def test_empty_processing_names_are_not_replaced_by_upload_names(self):
        """Regression: `processing names or sample_names` treated an
        empty map (every named sample excluded in the sidebar) as missing and
        froze the upload-space names, which are keyed by different s-labels."""
        from app.models.experiment import ExperimentConfig
        from app.models.sample_frame import SampleFrame
        from tests.ui.conftest import make_qc_dataframe

        at = AppTest.from_function(qc_module_script, default_timeout=DEFAULT_TIMEOUT)
        experiment = ExperimentConfig(
            n_conditions=2, conditions_list=['Control', 'Treatment'],
            number_of_samples_list=[3, 3],
        )
        at.session_state['_test_df'] = make_qc_dataframe(n_lipids=20, n_samples=6)
        at.session_state['_test_experiment'] = experiment
        at.session_state['_test_bqc_label'] = None
        at.session_state['_test_format_type'] = 'Generic Format'
        at.session_state['sample_names'] = {'s1': 'Named upload sample'}
        at.session_state['processing_frame'] = SampleFrame.from_upload(
            at.session_state['_test_df'], experiment, {},
        )
        at.run()

        assert not at.exception
        options = at.multiselect(key='pca_samples_remove').options
        assert options == [f's{i}' for i in range(1, 7)]
