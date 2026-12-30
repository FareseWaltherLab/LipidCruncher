"""Unit tests for SampleInferenceService (AI Studio sidebar guesses)."""
import pandas as pd
import pytest

from app.services.sample_inference import SampleInferenceService as S
from tests.conftest import make_skyline_long


class TestNumericColumns:
    def test_text_and_empty_columns_are_not_numeric(self):
        df = pd.DataFrame({
            'lipid': ['PC 34:1', 'PE 36:2'],
            'notes': [None, None],
            'mixed': ['n/a', '3.5'],
            'KO-1': [1.0, 2.0],
        })
        assert S.numeric_columns(df) == ['mixed', 'KO-1']


class TestColumnFamilies:
    def test_groups_bracketed_columns_by_measurement(self):
        cols = ['Area[KO-1]', 'Area[KO-2]', 'Height[KO-1]', 'Height[KO-2]', 'RT', 'Grade[KO-1]']
        assert S.column_families(cols) == {
            'Area': ['Area[KO-1]', 'Area[KO-2]'],
            'Height': ['Height[KO-1]', 'Height[KO-2]'],
        }

    def test_flat_names_have_no_families(self):
        assert S.column_families(['KO-1', 'KO-2', 'RetentionTime']) == {}

    @pytest.mark.parametrize("column, expected", [
        ('Area[KO-1]', 'KO-1'), ('intensity[s3]', 's3'), ('KO-1', 'KO-1'),
    ])
    def test_sample_name_strips_the_measurement(self, column, expected):
        assert S.sample_name(column) == expected


class TestLooksLikeMetadata:
    @pytest.mark.parametrize("name", [
        'RetentionTime', 'PrecursorMZ', 'QualityScore', 'Notes', 'CalcMass',
        'Average Rt(min)', 'm/z', 'RT', 'S/N',
    ])
    def test_metadata_names(self, name):
        assert S.looks_like_metadata(name)

    @pytest.mark.parametrize("name", [
        'KO-1', 'WT_3', 'Heart_1', 'Start_2', 'mut1-1', 'Sample10',
    ])
    def test_sample_names(self, name):
        """'Heart' and 'Start' contain 'rt' but are not the word RT."""
        assert not S.looks_like_metadata(name)


class TestGuessConditions:
    def test_strips_replicate_numbers(self):
        names = ['KO-1', 'KO-2', 'KOWT-1', 'KOWT-2', 'mut1-1', 'mut1-2', 'WT_rep1', 'WT_rep2']
        assert S.guess_conditions(names) == [
            'KO', 'KO', 'KOWT', 'KOWT', 'mut1', 'mut1', 'WT', 'WT',
        ]

    def test_digits_without_separator(self):
        assert S.guess_conditions(['WT1', 'WT2', 'Liver1', 'Liver2']) == [
            'WT', 'WT', 'Liver', 'Liver',
        ]

    @pytest.mark.parametrize("names", [
        ['s1', 's2', 's3', 's4'],          # one condition only
        ['A1', 'B1', 'C1'],                # no condition with two samples
        ['1', '2', '3', '4'],              # nothing left after the number
        ['S1A', 'S2A', 'S1B', 'S2B'],      # no trailing replicate number
    ])
    def test_no_grouping_returns_none(self, names):
        assert S.guess_conditions(names) is None


class TestLipidColumn:
    def test_the_column_of_chains_not_of_classes(self):
        df = pd.DataFrame({
            'Class': ['PC', 'PE'], 'Molecule': ['PC 34:1', 'PE 36:2'], 'S1': [1.0, 2.0],
        })
        assert S.lipid_column(df) == 'Molecule'

    def test_the_first_text_column_without_chains(self):
        df = pd.DataFrame({'name': ['a', 'b'], 'note': ['x', 'y'], 'S1': [1.0, 2.0]})
        assert S.lipid_column(df) == 'name'

    def test_none_without_text(self):
        assert S.lipid_column(pd.DataFrame({'S1': [1.0]})) is None


class TestLongLayout:
    """A file with one row per lipid and sample (a Skyline export) has no
    sample columns: its samples are the values of a column. Regression
    (2026-12-03): the sidebar asked for sample columns and the Transform
    tab called 'Replicate' metadata to remove, so a user could not convert
    one."""

    def test_skyline_export(self):
        layout = S.long_layout(make_skyline_long())
        assert layout.lipid_column == 'Molecule'
        assert layout.sample_column == 'Replicate'
        assert layout.samples[:4] == ('ATGLi_1', 'ATGLi_2', 'ATGLi_3', 'CON_1')
        assert len(layout.samples) == 12
        assert layout.value_columns == ('Area',)
        assert layout.repeated_pairs == 0

    def test_a_class_column_first_is_not_the_lipid_names(self):
        df = make_skyline_long()
        df = df[['Molecule List Name'] + [c for c in df.columns
                                          if c != 'Molecule List Name']]
        layout = S.long_layout(df)
        assert (layout.lipid_column, layout.sample_column) == (
            'Molecule', 'Replicate',
        )

    def test_a_lipid_twice_in_one_sample_is_counted(self):
        df = make_skyline_long()
        again = df.head(2).assign(**{'Precursor Adduct': '[M+H]'})
        layout = S.long_layout(pd.concat([df, again], ignore_index=True))
        assert layout.repeated_pairs == 2
        assert layout.repeated_example == ('MG(P-11:0)', 'ATGLi_1')

    def test_several_intensity_columns_are_all_offered(self):
        df = make_skyline_long().assign(**{'Total Area': 1.0})
        assert S.long_layout(df).value_columns == ('Area', 'Total Area')

    def test_one_row_per_lipid_is_not_long(self):
        df = pd.DataFrame({
            'lipid': ['PC 34:1', 'PE 36:2', 'TG 52:2'],
            'class': ['PC', 'PE', 'TG'],
            'KO-1': [1.0, 2.0, 3.0],
            'KO-2': [4.0, 5.0, 6.0],
        })
        assert S.long_layout(df) is None

    def test_an_adduct_column_is_not_the_samples(self):
        # Every lipid seen as two adducts: two rows each, but the samples
        # are columns.
        df = pd.DataFrame({
            'lipid': ['PC 34:1', 'PC 34:1', 'PE 36:2', 'PE 36:2'],
            'Adduct': ['[M+H]', '[M+Na]', '[M+H]', '[M+Na]'],
            'KO-1': [1.0, 2.0, 3.0, 4.0],
        })
        assert S.long_layout(df) is None


class TestRepeatedPairsWithinAnAdduct:
    """2026-12-23, Wei: a Skyline file with several adducts per lipid and
    isomer peaks within one adduct. The layout says which columns name the
    signal (adduct, m/z) and how many pairs repeat within one of them."""

    @staticmethod
    def _sodium(df):
        return df.assign(**{'Precursor Adduct': '[M+Na]', 'Product Adduct': '[M+Na]',
                            'Precursor Mz': df['Precursor Mz'] + 4.96,
                            'Product Mz': df['Product Mz'] + 4.96})

    @staticmethod
    def _peak(df):
        return df[df['Molecule'] == 'PC(31:1)'].assign(
            **{'Retention Time': 16.6, 'Peak Rank': 2})

    def test_peaks_only(self):
        df = make_skyline_long()
        layout = S.long_layout(
            pd.concat([df, self._peak(df)], ignore_index=True))
        assert layout.form_columns == ()
        assert layout.peak_pairs == layout.repeated_pairs == 12
        assert layout.peak_differ == ('Retention Time',)

    def test_adducts_only(self):
        df = make_skyline_long()
        layout = S.long_layout(
            pd.concat([df, self._sodium(df)], ignore_index=True))
        assert layout.form_columns == (
            'Precursor Mz', 'Precursor Adduct', 'Product Mz', 'Product Adduct')
        assert layout.peak_pairs == 0

    def test_both(self):
        df = make_skyline_long()
        layout = S.long_layout(
            pd.concat([df, self._sodium(df), self._peak(df)], ignore_index=True))
        assert layout.repeated_pairs == 15 * 12
        assert 'Precursor Adduct' in layout.form_columns
        assert 'Retention Time' not in layout.form_columns
        assert layout.peak_pairs == 12
        assert layout.peak_differ == ('Retention Time',)
