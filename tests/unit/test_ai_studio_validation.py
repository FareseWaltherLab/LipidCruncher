"""
Unit tests for AI Studio validation logic.

Tests the format diagnostic (transform tab) — no AI calls needed.
"""
import pandas as pd
import pytest

from app.services.format_detection import DataFormat
from app.workflows.ai_chat import (
    AIChatWorkflow,
)
from tests.conftest import make_skyline_long


# =========================================================================
# Fixtures
# =========================================================================

@pytest.fixture
def lipidsearch_df():
    """DataFrame in LipidSearch 5.0 format."""
    return pd.DataFrame({
        "LipidMolec": ["PC 34:1"],
        "ClassKey": ["PC"],
        "CalcMass": [758.5],
        "BaseRt": [10.1],
        "TotalGrade": ["A"],
        "TotalSmpIDRate(%)": [100],
        "FAKey": ["16:0_18:1"],
        "MeanArea[s1]": [1000.0],
    })


@pytest.fixture
def generic_df():
    """DataFrame in Generic format."""
    return pd.DataFrame({
        "Lipid": ["PC 34:1", "PE 36:2"],
        "Sample1": [100, 200],
        "Sample2": [110, 190],
    })


@pytest.fixture
def unknown_df():
    """DataFrame not matching any supported format."""
    return pd.DataFrame({
        "ID": [1, 2, 3],
        "compound_name": ["PC(34:1)", "PE(36:2)", "SM(42:1)"],
        "formula": ["C42H82", "C41H78", "C25H51"],
        "retention_time": [10.1, 11.2, 9.8],
        "area_1": [1000, 2000, 3000],
        "area_2": [1100, 1900, 3100],
    })


# =========================================================================
# Format Diagnostic Tests
# =========================================================================

class TestDiagnoseFormat:

    def test_lipidsearch_detected_as_supported(self, lipidsearch_df):
        result = AIChatWorkflow.diagnose_format(lipidsearch_df)
        assert result.is_supported is True
        assert result.detected_format == DataFormat.LIPIDSEARCH
        assert "LipidSearch" in result.message

    def test_generic_detected_as_supported(self, generic_df):
        result = AIChatWorkflow.diagnose_format(generic_df)
        assert result.is_supported is True
        assert result.detected_format == DataFormat.GENERIC

    def test_unknown_detected_as_unsupported(self, unknown_df):
        result = AIChatWorkflow.diagnose_format(unknown_df)
        assert result.is_supported is False
        assert result.detected_format == DataFormat.UNKNOWN

    def test_unknown_identifies_lipid_column(self, unknown_df):
        result = AIChatWorkflow.diagnose_format(unknown_df)
        assert result.lipid_name_column == "compound_name"

    def test_unknown_identifies_intensity_columns(self, unknown_df):
        result = AIChatWorkflow.diagnose_format(unknown_df)
        assert "area_1" in result.intensity_columns
        assert "area_2" in result.intensity_columns

    def test_unknown_identifies_metadata_columns(self, unknown_df):
        result = AIChatWorkflow.diagnose_format(unknown_df)
        assert "retention_time" in result.metadata_columns
        assert "formula" in result.metadata_columns

    def test_unknown_message_mentions_columns(self, unknown_df):
        result = AIChatWorkflow.diagnose_format(unknown_df)
        assert "compound_name" in result.message
        assert "area_1" in result.message

    def test_supported_format_has_no_column_analysis(self, lipidsearch_df):
        result = AIChatWorkflow.diagnose_format(lipidsearch_df)
        assert result.lipid_name_column is None
        assert result.intensity_columns == []
        assert result.metadata_columns == []

    def test_empty_dataframe(self):
        result = AIChatWorkflow.diagnose_format(pd.DataFrame())
        assert result.is_supported is False
        assert result.detected_format == DataFormat.UNKNOWN


# =========================================================================
# Format Diagnostic with Session Context
# =========================================================================

class TestDiagnosticInSession:

    def test_unknown_format_adds_preanalysis_to_schema(self, unknown_df):
        diagnostic = AIChatWorkflow.diagnose_format(unknown_df)
        session = AIChatWorkflow.start_transform_session(
            unknown_df, diagnostic
        )
        assert "Pre-Analysis" in session.schema_context
        assert "compound_name" in session.schema_context

    def test_supported_format_no_preanalysis(self, generic_df):
        diagnostic = AIChatWorkflow.diagnose_format(generic_df)
        session = AIChatWorkflow.start_transform_session(
            generic_df, diagnostic
        )
        assert "Pre-Analysis" not in session.schema_context

    def test_no_diagnostic_no_preanalysis(self, generic_df):
        session = AIChatWorkflow.start_transform_session(generic_df)
        assert "Pre-Analysis" not in session.schema_context


class TestLongFormat:
    """Regression (2026-12-03): a Skyline export (one row per lipid and
    replicate) was told its sample columns were Precursor Charge, Area,
    Background, ... and that 'Replicate' was metadata to remove, and the
    AI was told to use that guess."""

    def test_the_diagnostic_names_the_sample_column(self):
        result = AIChatWorkflow.diagnose_format(make_skyline_long())
        assert result.is_supported is False
        assert result.long_layout.sample_column == 'Replicate'
        assert "one row per lipid and sample" in result.message
        assert "the values of `Replicate`" in result.message
        assert "`Area`" in result.message
        assert "Metadata columns to remove" not in result.message
        assert result.intensity_columns == []

    def test_the_ai_is_told_to_pivot_on_it(self):
        df = make_skyline_long()
        session = AIChatWorkflow.start_transform_session(
            df, AIChatWorkflow.diagnose_format(df),
        )
        context = session.schema_context
        assert "long format" in context
        assert "the values of `Replicate`" in context
        assert "**Intensity values**: `Area`" in context
        assert "Metadata columns to remove" not in context
        assert "more than one row" not in context

    def test_a_lipid_twice_in_one_sample_is_raised_with_both(self):
        df = make_skyline_long()
        df = pd.concat(
            [df, df.head(1).assign(**{'Precursor Adduct': '[M+H]'})],
            ignore_index=True,
        )
        diagnostic = AIChatWorkflow.diagnose_format(df)
        assert "`MG(P-11:0)` in `ATGLi_1`" in diagnostic.message
        context = AIChatWorkflow.start_transform_session(
            df, diagnostic,
        ).schema_context
        assert "1 lipid–sample pairs have more than one row" in context
        assert "between the repeated rows, `Precursor Adduct` differs." in context
        assert "Never sum or average them" in context

    def test_a_second_peak_is_named_by_its_retention_time(self):
        """2026-12-25, Wei: repeated rows were separate peaks of one sum
        composition (chains not resolved). The AI was told repeats are
        adducts, so it failed until she explained; summing was right."""
        df = make_skyline_long()
        df = pd.concat(
            [df, df.head(1).assign(**{'Retention Time': 16.2, 'Peak Rank': 2})],
            ignore_index=True,
        )
        context = AIChatWorkflow.start_transform_session(
            df, AIChatWorkflow.diagnose_format(df),
        ).schema_context
        assert "between the repeated rows, `Retention Time`, `Peak Rank` differ" in context
        assert "separate peaks sharing one name" in context
        assert "Only `Retention Time` differs within an adduct" in context
        assert "do not ask about adducts" in context

    def test_adducts_and_peaks_at_once_are_both_raised(self):
        """2026-12-23, Wei: her file had both several adducts per lipid and
        isomer peaks within one adduct. The AI dealt with the adducts, then
        its pivot crashed on the peaks; it should propose both steps first."""
        df = make_skyline_long()
        sodium = df.assign(**{'Precursor Adduct': '[M+Na]', 'Product Adduct': '[M+Na]',
                              'Precursor Mz': df['Precursor Mz'] + 4.96,
                              'Product Mz': df['Product Mz'] + 4.96})
        peak = df.head(12).assign(**{'Retention Time': 16.2, 'Peak Rank': 2})
        df = pd.concat([df, sodium, peak], ignore_index=True)
        diagnostic = AIChatWorkflow.diagnose_format(df)
        assert "for two reasons" in diagnostic.message
        assert "12 pairs are separate peaks" in diagnostic.message
        context = AIChatWorkflow.start_transform_session(df, diagnostic).schema_context
        assert "**two reasons at once**" in context
        assert "12 pairs still repeat, differing in `Retention Time`" in context
        assert "propose both steps" in context
        # The checks Wei's session lacked: before dropping lipids, before pivoting.
        assert "more than 10% of the lipids, say how many" in context
        assert "**Before pivoting**" in context
        assert "internal standard" in context and "mixes ion types" in context

    def test_adducts_only_are_not_called_peaks(self):
        df = make_skyline_long()
        df = pd.concat([df, df.assign(**{'Precursor Adduct': '[M+Na]'})], ignore_index=True)
        diagnostic = AIChatWorkflow.diagnose_format(df)
        assert "another adduct or transition (`Precursor Adduct` differ)" in diagnostic.message
        assert "peaks" not in diagnostic.message
        context = AIChatWorkflow.start_transform_session(df, diagnostic).schema_context
        assert "two reasons" not in context


class TestDiagnosticFollowsTheSidebar:
    """The Transform tab's opening message uses the sidebar's reading of
    the columns: the AI's when there is one (2026-12-08)."""

    def test_a_wide_reading(self):
        from app.services.ai_chat.column_detector import ColumnRoles
        df = pd.DataFrame({
            'feature': ['PC 34:1', 'PE 36:2'],
            'PrecursorMZ': [760.6, 744.6],
            'Peak Rank': [1, 2],
            'KO_1': [1.0, 2.0],
            'KO_2': [3.0, 4.0],
        })
        roles = ColumnRoles(layout='wide', lipid_column='feature',
                            sample_columns=('KO_1', 'KO_2'))
        result = AIChatWorkflow.diagnose_format(df, roles)
        assert result.lipid_name_column == 'feature'
        assert result.intensity_columns == ['KO_1', 'KO_2']
        # The rules would call 'Peak Rank' a sample.
        assert result.metadata_columns == ['PrecursorMZ', 'Peak Rank']
        assert result.long_layout is None

    def test_a_long_reading_with_no_single_intensity_column(self):
        from app.services.ai_chat.column_detector import ColumnRoles
        df = make_skyline_long().assign(**{'Total Area': 1.0})
        roles = ColumnRoles(layout='long', lipid_column='Molecule',
                            sample_column='Replicate')
        result = AIChatWorkflow.diagnose_format(df, roles)
        assert result.long_layout.sample_column == 'Replicate'
        assert "one of `Area`, `Total Area` — tell me which" in result.message

    def test_the_user_overruled_the_long_reading(self):
        result = AIChatWorkflow.diagnose_format(
            make_skyline_long(), long_overruled=True,
        )
        assert result.long_layout is None
        assert "Sample intensity columns" in result.message

    def test_the_session_is_told_the_reading(self):
        from app.services.ai_chat.column_detector import ColumnRoles
        roles = ColumnRoles(layout='long', lipid_column='Molecule',
                            sample_column='Replicate', value_column='Area')
        _, session = AIChatWorkflow.start_transform_chat(
            make_skyline_long(), roles=roles,
        )
        assert "the values of `Replicate`" in session.schema_context
        assert "**Intensity values**: `Area`" in session.schema_context
