"""AIStudioWorkflow: the AI Studio's data setup, without Streamlit."""
from pathlib import Path

import pandas as pd
import pytest

from app.models.experiment import ExperimentConfig
from app.services.format_detection import DataFormat
from app.workflows.ai_studio import AIStudioWorkflow as W
from tests.conftest import make_skyline_long

SAMPLES = Path(__file__).parents[2] / 'sample_datasets'


def _exp(conditions, counts):
    return ExperimentConfig(conditions_list=conditions, number_of_samples_list=counts)


class TestBlockedStandardFormat:
    @pytest.mark.parametrize('fmt', [
        DataFormat.LIPIDSEARCH, DataFormat.MSDIAL, DataFormat.METABOLOMICS_WORKBENCH,
    ])
    def test_standard_formats_are_blocked(self, fmt):
        assert W.is_blocked_standard_format(fmt.value, None)

    def test_a_pipeline_import_is_never_blocked(self):
        assert not W.is_blocked_standard_format(DataFormat.LIPIDSEARCH.value, 'raw')

    @pytest.mark.parametrize('fmt', [DataFormat.GENERIC.value, None])
    def test_other_files_are_not_blocked(self, fmt):
        assert not W.is_blocked_standard_format(fmt, None)


class TestReadUpload:
    def test_comma_separated(self):
        df, fmt = W.read_upload(b"Lipid,WT_1,KO_1\nPC 34:1,1.0,2.0\n")
        assert list(df.columns) == ['Lipid', 'WT_1', 'KO_1']
        assert df['KO_1'].iloc[0] == 2.0
        assert fmt == DataFormat.GENERIC.value

    def test_tab_separated_with_a_csv_name(self):
        df, _ = W.read_upload(b"Lipid\tWT_1\tKO_1\nPC 34:1\t1.0\t2.0\n")
        assert list(df.columns) == ['Lipid', 'WT_1', 'KO_1']

    def test_lipidsearch(self):
        df, fmt = W.read_upload((SAMPLES / 'lipidsearch5_test_dataset.csv').read_bytes())
        assert fmt == DataFormat.LIPIDSEARCH.value
        assert not df.empty

    def test_workbench_is_recognised_from_its_text(self):
        _, fmt = W.read_upload((SAMPLES / 'mw_test_dataset.csv').read_bytes())
        assert fmt == DataFormat.METABOLOMICS_WORKBENCH.value

    def test_an_empty_table_has_no_format(self):
        df, fmt = W.read_upload(b"Lipid,WT_1\n")
        assert df.empty and fmt is None

    def test_an_unreadable_file_raises(self):
        with pytest.raises(pd.errors.EmptyDataError):
            W.read_upload(b"")


class TestRawImportFrame:
    def test_the_first_available_frame_wins(self):
        a, b, c = pd.DataFrame({'a': [1]}), pd.DataFrame({'b': [1]}), pd.DataFrame({'c': [1]})
        assert W.raw_import_frame(a, b, c) is a
        assert W.raw_import_frame(None, b, c) is b
        assert W.raw_import_frame(None, None, c) is c
        assert W.raw_import_frame(None, None, None) is None


class TestImportSetup:
    SIDEBAR = _exp(['WT', 'KO'], [3, 3])
    HANDOFF = _exp(['WT', 'KO', 'BQC'], [4, 4, 4])
    QC = _exp(['WT', 'KO', 'BQC'], [3, 4, 4])

    def _setup(self, source, handoff=HANDOFF, qc=QC):
        return W.import_setup(source, self.SIDEBAR, 'KO', handoff, 'BQC', qc)

    def test_raw_follows_the_sidebar(self):
        assert self._setup('raw') == (self.SIDEBAR, 'KO')

    def test_normalized_uses_the_handoff(self):
        assert self._setup('normalized') == (self.HANDOFF, 'BQC')

    def test_qc_filtered_uses_the_qc_experiment(self):
        assert self._setup('qc_filtered') == (self.QC, 'BQC')

    def test_before_quality_check_the_sidebar_is_used(self):
        assert self._setup('normalized', handoff=None, qc=None) == (self.SIDEBAR, 'KO')

    def test_a_bqc_condition_pca_removed_is_dropped(self):
        qc = _exp(['WT', 'KO'], [4, 4])
        assert self._setup('qc_filtered', qc=qc) == (qc, None)

    def test_without_an_experiment_the_label_is_kept(self):
        assert W.import_setup('raw', None, 'BQC', None, None, None) == (None, 'BQC')


class TestSampleColumns:
    def test_intensity_comes_before_concentration(self):
        df = pd.DataFrame(columns=['LipidMolec', 'concentration[s1]', 'intensity[s1]'])
        assert W.detect_sample_prefix(df) == 'intensity'
        assert W.detected_sample_columns(df) == ('intensity', ['intensity[s1]'])

    def test_concentration(self):
        df = pd.DataFrame(columns=['LipidMolec', 'concentration[s1]', 'concentration[s2]'])
        assert W.detected_sample_columns(df) == (
            'concentration', ['concentration[s1]', 'concentration[s2]'],
        )

    def test_neither(self):
        df = pd.DataFrame(columns=['Lipid', 'Area[WT_1]', 'intensity'])
        assert W.detect_sample_prefix(df) is None
        assert W.detected_sample_columns(df) == (None, [])


class TestApplyUserExperiment:
    DF = pd.DataFrame({
        'Lipid': ['PC 34:1'], 'WT_1': [1.0], 'KO_1': [2.0], 'WT_2': [3.0], 'KO_2': [4.0],
    })
    TO_COL = {c: c for c in ['WT_1', 'KO_1', 'WT_2', 'KO_2']}

    def test_conditions_become_contiguous_s_blocks(self):
        out, exp = W.apply_user_experiment(
            self.DF, ['WT', 'KO'], [['WT_1', 'WT_2'], ['KO_1', 'KO_2']], self.TO_COL, 'intensity',
        )
        assert list(out.columns) == [
            'Lipid', 'intensity[s1]', 'intensity[s2]', 'intensity[s3]', 'intensity[s4]',
        ]
        assert out.iloc[0, 1:].tolist() == [1.0, 3.0, 2.0, 4.0]
        assert exp == _exp(['WT', 'KO'], [2, 2])
        assert exp.samples_for('KO') == ['s3', 's4']

    def test_unpicked_columns_stay_unless_named_like_samples(self):
        df = pd.DataFrame({
            'LipidMolec': ['a'], 'note': ['x'],
            'intensity[s1]': [1], 'intensity[s2]': [2], 'intensity[s3]': [3],
        })
        out, exp = W.apply_user_experiment(
            df, ['C'], [['s2', 's3']],
            {'s2': 'intensity[s2]', 's3': 'intensity[s3]'}, 'intensity',
        )
        assert list(out.columns) == ['LipidMolec', 'note', 'intensity[s1]', 'intensity[s2]']
        assert out.iloc[0, 2:].tolist() == [2, 3]

    def test_the_output_prefix_is_used(self):
        df = pd.DataFrame({'LipidMolec': ['a'], 'concentration[s1]': [1.0], 'concentration[s2]': [2.0]})
        out, _ = W.apply_user_experiment(
            df, ['B', 'A'], [['s2'], ['s1']],
            {'s1': 'concentration[s1]', 's2': 'concentration[s2]'}, 'concentration',
        )
        assert out.to_dict('list') == {
            'LipidMolec': ['a'], 'concentration[s1]': [2.0], 'concentration[s2]': [1.0],
        }


class TestTheLipidColumn:
    """2026-11-22 feedback: an upload whose lipid column was not named
    LipidMolec failed in `lc` with KeyError: 'LipidMolec'."""
    DF = pd.DataFrame({
        'Molecule': ['PC(16:0_18:1)', 'PE 18:0_20:4', 'TG 16:0_18:1_18:2'],
        'WT_1': [10.0, 20.0, 30.0], 'WT_2': [11.0, 19.0, 33.0], 'WT_3': [9.0, 21.0, 28.0],
        'KO_1': [20.0, 21.0, 60.0], 'KO_2': [22.0, 18.0, 66.0], 'KO_3': [19.0, 20.0, 57.0],
    })
    WT, KO = ['WT_1', 'WT_2', 'WT_3'], ['KO_1', 'KO_2', 'KO_3']

    def _apply(self, df, lipid_column):
        return W.apply_user_experiment(
            df, ['WT', 'KO'], [self.WT, self.KO],
            {c: c for c in self.WT + self.KO}, 'intensity', lipid_column,
        )

    def test_it_becomes_lipidmolec_with_classes_from_the_names(self):
        out, _ = self._apply(self.DF, 'Molecule')
        assert list(out.columns[:2]) == ['LipidMolec', 'ClassKey']
        assert out['LipidMolec'].tolist() == self.DF['Molecule'].tolist()
        assert out['ClassKey'].tolist() == ['PC', 'PE', 'TG']

    def test_lc_compares_and_plots_the_upload(self):
        from app.workflows.pipeline_api import PipelineAPI
        out, exp = self._apply(self.DF, 'Molecule')
        lc = PipelineAPI(out, exp)
        table = lc.compare_species('WT', 'KO')
        assert set(table['LipidMolec']) == set(self.DF['Molecule'])
        assert lc.volcano('WT', 'KO').figure is not None

    def test_a_class_column_of_its_own_is_kept(self):
        df = self.DF.assign(ClassKey=['A', 'B', 'C'])
        out, _ = self._apply(df, 'Molecule')
        assert out['ClassKey'].tolist() == ['A', 'B', 'C']

    def test_an_existing_lipidmolec_is_left_alone(self):
        df = self.DF.assign(LipidMolec=['x', 'y', 'z'])
        out, _ = self._apply(df, 'Molecule')
        assert out['LipidMolec'].tolist() == ['x', 'y', 'z']
        assert 'Molecule' in out.columns


class TestALongFileConverted:
    """2026-12-09: a clean long file goes straight to a column per sample in
    the sidebar, without the Transform round trip."""
    LONG = make_skyline_long()

    def test_one_value_per_lipid_and_sample_converts(self):
        assert W.plain_long_columns(self.LONG, 'Molecule', 'Replicate') == (
            'Molecule', 'Replicate', 'Area',
        )

    def test_the_values_stay_on_their_lipid_and_sample(self):
        wide = W.wide_from_long(self.LONG, 'Molecule', 'Replicate', 'Area')
        assert wide.shape == (15, 13)
        assert list(wide.columns[:4]) == ['Molecule', 'ATGLi_1', 'ATGLi_2', 'ATGLi_3']
        assert wide['Molecule'].iloc[0] == 'MG(P-11:0)'
        # Area = lipid number x 1,000 + replicate number.
        assert wide.loc[2, 'CON_1'] == 3004.0
        assert wide.loc[14, 'WAKEUP_3'] == 15012.0

    def test_the_download_reads_in_the_main_pipeline_as_generic(self):
        """The sidebar offers it for the main pipeline's Generic format."""
        from tests.evals.scorers import generic_read
        read = generic_read(W.wide_from_long(self.LONG, 'Molecule', 'Replicate', 'Area'))
        assert read.shape == (15, 14)
        assert read.loc[read['LipidMolec'] == 'PC 32:1', 'intensity[s4]'].item() == 3004.0

    def test_a_lipid_twice_in_a_sample_is_left_to_transform(self):
        """Several adducts or transitions: summing or picking is the user's call."""
        repeated = pd.concat([self.LONG, self.LONG.head(1)])
        assert W.plain_long_columns(repeated, 'Molecule', 'Replicate') is None

    def test_two_value_columns_are_left_to_transform(self):
        two = self.LONG.assign(Height=self.LONG['Area'] / 2)
        assert W.plain_long_columns(two, 'Molecule', 'Replicate') is None
        # Unless the AI named the intensity column.
        assert W.plain_long_columns(two, 'Molecule', 'Replicate', 'Area')[2] == 'Area'


class TestApplySnapshot:
    def test_equal_inputs_give_equal_snapshots(self):
        args = ('f', 'intensity', ['a', 'b'], ['WT'], [['a', 'b']], None)
        assert W.apply_snapshot(*args) == W.apply_snapshot(*args)
        hash(W.apply_snapshot(*args))

    def test_a_regroup_changes_it(self):
        one = W.apply_snapshot('f', 'intensity', ['a', 'b'], ['WT'], [['a', 'b']], None)
        two = W.apply_snapshot('f', 'intensity', ['a', 'b'], ['WT', 'KO'], [['a'], ['b']], None)
        assert one != two


class TestImportedNormalization:
    """The method behind a pipeline import, which the AI is told."""

    def _result(self, method, success=True):
        from app.models.normalization import NormalizationConfig
        from app.workflows.normalization import NormalizationWorkflowResult
        return NormalizationWorkflowResult(
            success=success, config=NormalizationConfig.model_construct(method=method),
        )

    def test_raw_import_is_unnormalized(self):
        assert W.imported_normalization(
            'raw', self._result('both')) == 'none'

    def test_normalized_and_qc_imports_carry_module1s_method(self):
        for source in ('normalized', 'qc_filtered'):
            assert W.imported_normalization(
                source, self._result('protein')) == 'protein'

    def test_no_successful_result_says_nothing(self):
        assert W.imported_normalization('normalized', None) is None
        assert W.imported_normalization(
            'normalized', self._result('protein', success=False)) is None


class TestQcImportNote:

    def test_nothing_removed(self):
        assert W.qc_import_note(None, 0, 0, 0, 0) == (
            "The Quality Check removed no lipids or samples."
        )

    def test_every_removal_named(self):
        assert W.qc_import_note(30, 2, 12, 1, 1) == (
            "The Quality Check removed lipids with BQC CoV ≥ 30% (except 2 kept "
            "by choice); 12 species flagged by the retention time check (except "
            "1 kept by choice); 1 sample after PCA."
        )

    def test_retention_time_only(self):
        assert W.qc_import_note(None, 0, 5, 0, 2) == (
            "The Quality Check removed 5 species flagged by the retention time "
            "check; 2 samples after PCA."
        )

