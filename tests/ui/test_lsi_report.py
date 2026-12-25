"""
UI tests for the LSI compliance report, driven through the full app.

Each test loads a sample dataset, normalizes it, moves on to Quality Check &
Analysis and reads the report's CSV download, so the auto-filled fields are
checked against what the user actually did in Modules 1 and 2.
"""

import io
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from app.constants import FORMAT_LIPIDSEARCH, MODULE_DATA_PROCESSING, PAGE_APP

DEFAULT_TIMEOUT = 90
MAIN_APP = str(Path(__file__).parents[2] / 'src' / 'main_app.py')


def _run_to_analysis(method, data_format=None, drop_classes=(), setup=None):
    """Sample data → confirm → ``setup(at)`` → normalization ``method`` → Next."""
    at = AppTest.from_file(MAIN_APP, default_timeout=DEFAULT_TIMEOUT)
    at.session_state['page'] = PAGE_APP
    at.run()
    if data_format is not None:
        at.sidebar.selectbox[0].set_value(data_format).run()
    at.sidebar.button(key='load_sample').click().run()
    at.sidebar.checkbox(key='confirm_checkbox').check().run()
    if setup is not None:
        setup(at)
        assert not at.exception, at.exception
    if drop_classes:
        classes = at.multiselect(key='temp_selected_classes')
        classes.set_value([c for c in classes.options if c not in drop_classes]).run()
    at.radio(key='norm_method_selection').set_value(method).run()
    assert not at.exception, at.exception
    [b for b in at.button if b.label.startswith('Next')][0].click().run()
    assert not at.exception, at.exception
    return at


def _report(captured):
    """The report CSV as {item: value}."""
    assert 'lsi_download_csv' in captured, "no LSI CSV download rendered"
    df = pd.read_csv(io.BytesIO(captured['lsi_download_csv']))
    return dict(zip(df['Item'], df['Value']))


class TestNormalizationReported:
    """Regression: the report said "Not configured" whatever normalization
    ran, because it read a session key nothing wrote and a result field
    the normalization result did not have."""

    def test_total_intensity(self, captured_downloads):
        _run_to_analysis('Total Intensity')
        assert _report(captured_downloads)['Normalization method'] == (
            'Total Intensity Normalization'
        )

    def test_none(self, captured_downloads):
        _run_to_analysis('None (pre-normalized data)')
        assert _report(captured_downloads)['Normalization method'] == 'None'

    def test_internal_standards_with_mappings(self, captured_downloads):
        # The sample's PG standard is zero in the BQC samples.
        at = _run_to_analysis('Internal Standards', FORMAT_LIPIDSEARCH, drop_classes={'PG'})
        report = _report(captured_downloads)
        assert report['Normalization method'] == 'Internal Standard Normalization'
        mapping = at.session_state['class_standard_map']
        assert report['Standard-to-class mappings'] == '; '.join(
            f'{cls} → {std}' for cls, std in sorted(mapping.items())
        )


GRADE_ITEM = 'Cleaning: Grade filter (LipidSearch)'


class TestGradeFilterReported:
    """Regression: the grade filter LipidSearch data went through never
    reached the report, which read a grade_config session key nothing
    wrote."""

    def test_default_grades(self, captured_downloads):
        _run_to_analysis('None (pre-normalized data)', FORMAT_LIPIDSEARCH)
        assert _report(captured_downloads)[GRADE_ITEM] == (
            'Default: A, B for all classes; A, B, C for LPC, SM'
        )

    def test_allow_c_for_all_classes(self, captured_downloads):
        def allow_c(at):
            at.radio(key='grade_filter_mode_radio').set_value(
                'Allow C for all classes'
            ).run()

        at = _run_to_analysis(
            'None (pre-normalized data)', FORMAT_LIPIDSEARCH, setup=allow_c,
        )
        entries = _report(captured_downloads)[GRADE_ITEM].split('; ')
        classes = sorted(at.session_state['standardized_df']['ClassKey'].unique())
        assert entries == [f'{cls}: A, B, C' for cls in classes]

    def test_not_reported_for_other_formats(self, captured_downloads):
        _run_to_analysis('None (pre-normalized data)')
        assert GRADE_ITEM not in _report(captured_downloads)


COV_ITEM = 'QC: BQC CoV filter'
BQC_ITEMS = ('Cleaning: Zero filter threshold (BQC)', COV_ITEM)


class TestBqcSettingsReported:
    """Regression: the BQC zero-filter and CoV thresholds were reported (at
    their defaults) for experiments without a BQC condition, next to
    "BQC samples: Not used"."""

    def test_with_bqc(self, captured_downloads):
        _run_to_analysis('None (pre-normalized data)')
        report = _report(captured_downloads)
        assert report['BQC samples'] == 'Label: BQC'
        assert [report[item] for item in BQC_ITEMS] == ['50%', 'Not applied']

    def test_without_bqc(self, captured_downloads):
        def no_bqc(at):
            at.sidebar.radio(key='bqc_radio').set_value('No').run()

        _run_to_analysis('None (pre-normalized data)', setup=no_bqc)
        report = _report(captured_downloads)
        assert report['BQC samples'] == 'Not used'
        assert [item for item in BQC_ITEMS if item in report] == []


RT_CHECK_ITEM = 'QC: Retention time check'
CHANGES_ITEM = 'Filters changed from defaults'


class TestRetentionTimeCheckReported:
    """Species removed by the retention time check must reach the report
    (and the PDF cover, which lists the same filter changes)."""

    def test_not_applied_by_default(self, captured_downloads):
        _run_to_analysis('None (pre-normalized data)', FORMAT_LIPIDSEARCH)
        report = _report(captured_downloads)
        assert report[RT_CHECK_ITEM] == 'Not applied'
        assert 'retention time' not in str(report.get(CHANGES_ITEM, ''))

    def test_removal_reported(self, captured_downloads):
        at = _run_to_analysis('None (pre-normalized data)', FORMAT_LIPIDSEARCH)
        at.radio(key='rt_check_filter_choice').set_value('Yes').run()
        flagged = at.multiselect(key='rt_check_keep').options
        at.multiselect(key='rt_check_keep').set_value(flagged[:1]).run()
        assert not at.exception, at.exception
        report = _report(captured_downloads)
        n = len(flagged) - 1
        assert report[RT_CHECK_ITEM] == (
            f"Applied: {n} species more than 3 SD and at least 0.2 mins off their "
            "class's trend removed, except 1 kept by choice"
        )
        assert report[CHANGES_ITEM].split('; ')[-2:] == [
            f"{n} species removed by the retention time check (more than 3 SD and "
            "at least 0.2 mins off their class's trend)",
            "1 species kept despite a retention time flag",
        ]

    def test_pdf_gets_plot_and_removal(self, monkeypatch):
        import app.ui.main_content.analysis._entry as entry
        captured = {}

        def _fake_report(analysis_plots, metadata, qc_plots=None, **kwargs):
            captured.update(metadata=metadata, qc_plots=qc_plots)
            return b'%PDF-'

        monkeypatch.setattr(entry, 'generate_pdf_report', _fake_report)
        at = _run_to_analysis('None (pre-normalized data)', FORMAT_LIPIDSEARCH)
        at.radio(key='rt_check_filter_choice').set_value('Yes').run()
        at.button(key='generate_pdf_report').click().run()
        assert not at.exception, at.exception
        assert captured['qc_plots']['retention_time_check_plot'] is not None
        n = len(at.session_state['qc_rt_check_removed'])
        assert n > 0
        assert captured['metadata'].filter_changes[-1].startswith(
            f"{n} species removed by the retention time check"
        )


class TestLipidCoverageReported:
    """Regression: the species and class counts came from Module 1's
    cleaned data, so lipids the analysis never saw (classes deselected for
    normalization, lipids the BQC CoV filter removed) were still counted."""

    def test_deselected_class_not_counted(self, captured_downloads):
        at = _run_to_analysis('None (pre-normalized data)', drop_classes={'PG'})
        report = _report(captured_downloads)
        analyzed = at.session_state['qc_continuation_df']
        assert 'PG' not in report['Lipid classes detected'].split(', ')
        assert report['Number of lipid classes'] == str(analyzed['ClassKey'].nunique())
        assert report['Number of lipid species (after filtering)'] == str(len(analyzed))

    def test_cov_filter_counted(self, captured_downloads):
        at = _run_to_analysis('None (pre-normalized data)')
        # Every sample lipid is under the default 30%.
        at.number_input(key='bqc_cov_threshold').set_value(10).run()
        at.radio(key='bqc_filter_choice').set_value('Yes').run()
        assert not at.exception, at.exception
        analyzed = at.session_state['qc_continuation_df']
        assert len(analyzed) < len(at.session_state['normalized_df'])
        assert _report(captured_downloads)[
            'Number of lipid species (after filtering)'
        ] == str(len(analyzed))


class TestCovFilterReported:
    """Regression: the report gave the CoV threshold whether or not the
    filter ran, so data nothing was removed from read as CoV-filtered."""

    def test_applied(self, captured_downloads):
        at = _run_to_analysis('None (pre-normalized data)')
        at.number_input(key='bqc_cov_threshold').set_value(10).run()
        at.radio(key='bqc_filter_choice').set_value('Yes').run()
        assert not at.exception, at.exception
        assert _report(captured_downloads)[COV_ITEM] == (
            'Applied: lipids with CoV ≥ 10% removed'
        )

    def test_applied_with_lipids_kept(self, captured_downloads):
        at = _run_to_analysis('None (pre-normalized data)')
        at.number_input(key='bqc_cov_threshold').set_value(10).run()
        at.radio(key='bqc_filter_choice').set_value('Yes').run()
        keep = at.multiselect(key='bqc_lipids_to_keep')
        # Options are shown as "name (CoV: x%)"; values are the names.
        keep.set_value([o.rsplit(' (CoV:', 1)[0] for o in keep.options[:2]]).run()
        assert not at.exception, at.exception
        assert _report(captured_downloads)[COV_ITEM] == (
            'Applied: lipids with CoV ≥ 10% removed, except 2 kept by choice'
        )


PCA_ITEM = 'QC: Outlier samples removed (PCA)'


class TestPcaExclusionReported:
    """Regression: samples excluded in PCA and then put back stayed listed
    as removed, next to sample counts that included them again."""

    def test_cleared_exclusion_not_reported(self, captured_downloads):
        at = _run_to_analysis('None (pre-normalized data)')
        at.multiselect(key='pca_samples_remove').set_value(['s2']).run()
        assert _report(captured_downloads)[PCA_ITEM] == 's2'

        at.multiselect(key='pca_samples_remove').set_value([]).run()
        assert not at.exception, at.exception
        report = _report(captured_downloads)
        assert report['Total samples'] == '12'
        assert report[PCA_ITEM] == 'None'


ORGANISM = 'Organism / tissue type'


def _back(at):
    """Return to Module 1. Clicking Back trips an AppTest artifact (after
    its st.rerun() the element tree still holds Module 2's widgets, whose
    popped keys the next run cannot read); Back only clears the qc stage,
    which the following Next clears again."""
    at.session_state['module'] = MODULE_DATA_PROCESSING
    at.run()
    assert not at.exception, at.exception


def _next(at):
    [b for b in at.button if b.label.startswith('Next')][0].click().run()
    assert not at.exception, at.exception


def _back_and_next(at):
    _back(at)
    _next(at)


def _renders_pdf_download(at, captured):
    captured.clear()
    at.run()
    return 'lsi_download_pdf' in captured


class TestPdfFollowsTheReport:
    """Regression: a generated PDF stayed downloadable after the report
    changed, so the PDF could disagree with the settings and the CSV."""

    def _generate(self, captured):
        at = _run_to_analysis('None (pre-normalized data)')
        at.button(key='lsi_generate_pdf').click().run()
        assert not at.exception, at.exception
        assert captured['lsi_download_pdf'].startswith(b'%PDF')
        return at

    def test_unchanged_report_keeps_pdf(self, captured_downloads):
        at = self._generate(captured_downloads)
        assert _renders_pdf_download(at, captured_downloads)

    def test_manual_field_edit_drops_pdf(self, captured_downloads):
        at = self._generate(captured_downloads)
        at.text_input(key=f'lsi_manual_{ORGANISM}').input('mouse liver').run()
        assert not _renders_pdf_download(at, captured_downloads)

    def test_normalization_change_drops_pdf(self, captured_downloads):
        at = self._generate(captured_downloads)
        _back(at)
        at.radio(key='norm_method_selection').set_value('Total Intensity').run()
        _next(at)
        assert not _renders_pdf_download(at, captured_downloads)


class TestManualFields:
    def test_kept_across_back_and_next(self, captured_downloads):
        at = _run_to_analysis('None (pre-normalized data)')
        at.text_input(key=f'lsi_manual_{ORGANISM}').input('mouse liver').run()
        _back_and_next(at)
        assert _report(captured_downloads)[ORGANISM] == 'mouse liver'

    def test_cleared_field_stays_cleared(self, captured_downloads):
        """Regression: clearing a field left its old text saved, and it came
        back (into the field and the report) after Back and Next."""
        at = _run_to_analysis('None (pre-normalized data)')
        at.text_input(key=f'lsi_manual_{ORGANISM}').input('mouse liver').run()
        at.text_input(key=f'lsi_manual_{ORGANISM}').input('').run()
        _back_and_next(at)
        assert at.text_input(key=f'lsi_manual_{ORGANISM}').value == ''
        assert _report(captured_downloads)[ORGANISM] == '[TO BE FILLED BY RESEARCHER]'


def _show_analysis(at, word):
    radio = at.radio(key='analysis_radio')
    radio.set_value([o for o in radio.options if word in o][0]).run()
    assert not at.exception, at.exception


def _statistics(report, analysis):
    prefix = f'Statistics ({analysis}): '
    return {k[len(prefix):]: v for k, v in report.items() if k.startswith(prefix)}


class TestStatisticsReported:
    """Regression: the report never listed statistical settings (it read an
    analysis_stat_config key nothing wrote). Each analysis page that tests
    now reports the tests it ran."""

    def test_bar_chart_defaults(self, captured_downloads):
        _run_to_analysis('None (pre-normalized data)')
        stats = _statistics(_report(captured_downloads), 'Abundance bar chart')
        # Generic sample: WT and ADGAT-DKO (BQC is not selected by
        # default), Auto mode, 15 classes.
        assert stats == {
            'tests': "Welch's t-test",
            'number of tests': '15',
            'multiple testing correction': 'Benjamini-Hochberg FDR',
            'data transformation': 'log10',
            'significance': 'adjusted p ≤ 0.05',
        }

    def test_volcano_thresholds(self, captured_downloads):
        at = _run_to_analysis('None (pre-normalized data)')
        _show_analysis(at, 'Volcano')
        at.number_input(key='volcano_p_threshold').set_value(0.01).run()
        stats = _statistics(_report(captured_downloads), 'Volcano plot')
        assert stats['tests'] == "Welch's t-test"
        assert stats['multiple testing correction'] == 'None'
        assert stats['significance'] == (
            'p ≤ 0.01 and fold change > 1.5× up or down (ADGAT-DKO vs WT)'
        )
        # Pages keep each other's entries, like their PDF figures.
        assert _statistics(_report(captured_downloads), 'Abundance bar chart')

    def test_dropped_when_no_longer_tested(self, captured_downloads):
        at = _run_to_analysis('None (pre-normalized data)')
        at.multiselect(key='bar_conditions').set_value(['WT']).run()
        assert not at.exception, at.exception
        assert _statistics(_report(captured_downloads), 'Abundance bar chart') == {}


CHANGES_ITEM = 'Filters changed from defaults'


class TestFilterChangesReported:
    """Settings changed from their defaults are listed, so a reader sees
    what was loosened."""

    def test_none_at_the_defaults(self, captured_downloads):
        _run_to_analysis('None (pre-normalized data)')
        assert _report(captured_downloads)[CHANGES_ITEM] == 'None'

    def test_zero_filter_and_cov_changes(self, captured_downloads):
        def loosen_zero_filter(at):
            at.slider(key='non_bqc_zero_threshold').set_value(90).run()

        at = _run_to_analysis('None (pre-normalized data)', setup=loosen_zero_filter)
        at.number_input(key='bqc_cov_threshold').set_value(40).run()
        assert not at.exception, at.exception
        report = _report(captured_downloads)
        assert report[CHANGES_ITEM] == (
            'Non-BQC zero threshold: 90% (default 75%); BQC CoV threshold: 40% (default 30%)'
        )
        assert report['Cleaning: Zero filter detection threshold'] == '0'

    def test_lipidsearch_grades(self, captured_downloads):
        def allow_c(at):
            at.radio(key='grade_filter_mode_radio').set_value('Allow C for all classes').run()

        _run_to_analysis('None (pre-normalized data)', FORMAT_LIPIDSEARCH, setup=allow_c)
        assert _report(captured_downloads)[CHANGES_ITEM].startswith('Grades allowed: C for ')
