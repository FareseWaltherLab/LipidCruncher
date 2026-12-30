"""
Generic format data cleaning.
Also handles Metabolomics Workbench format (same cleaning logic).
Pure logic - no Streamlit dependencies.
"""
import pandas as pd
from typing import List, Optional, Tuple

from ...models.experiment import ExperimentConfig
from .base import BaseDataCleaner
from .exceptions import EmptyDataError

# How a lipid name on several rows with different values is combined (rows
# that repeat a name with identical values are always dropped):
# separate peaks of one species (isomers whose chains are not resolved) are
# summed; the same species measured twice (another adduct or polarity) keeps
# its row with the largest total over the samples.
REPEATS_SUM = 'sum'
REPEATS_LARGEST = 'largest'

# Repeated names listed in a message, at most.
_NAMES_SHOWN = 5


class GenericCleaner(BaseDataCleaner):
    """
    Cleaner for Generic format data.

    Also handles Metabolomics Workbench format as the cleaning
    logic is identical after column standardization.

    Handles:
    - Column extraction
    - Invalid lipid row removal
    - Duplicate removal
    - All-zero row removal
    """

    @staticmethod
    def clean(
        df: pd.DataFrame,
        experiment: ExperimentConfig,
        config: Optional[str] = None,
    ) -> Tuple[pd.DataFrame, List[str]]:
        """
        Clean Generic format data.

        Args:
            df: Generic DataFrame (already column-standardized).
            experiment: Experiment configuration.
            config: How a name on several rows with different values is
                combined: REPEATS_SUM, REPEATS_LARGEST, or None to keep its
                first row (the app asks the user; see repeated_names).

        Returns:
            Tuple of (cleaned_df, messages_list).

        Raises:
            EmptyDataError: If dataset is empty or becomes empty after cleaning.
        """
        messages = []
        initial_count = len(df)

        # Validate input
        if GenericCleaner.is_effectively_empty(df):
            raise EmptyDataError(
                "Dataset is empty. Please upload a valid data file with lipid species."
            )

        # Step 1: Extract relevant columns
        df = GenericCleaner._extract_columns(df, experiment.full_samples_list)

        # Step 2: Remove invalid lipid rows
        df, msg = GenericCleaner._step_remove_invalid_rows(df)
        if msg:
            messages.append(msg)

        # Step 3: Convert intensity columns to numeric
        df = GenericCleaner.convert_columns_to_numeric(df, experiment.full_samples_list)

        # Step 4: Combine repeated names
        df, step_messages = GenericCleaner._step_remove_duplicates(df, config)
        messages.extend(step_messages)

        # Step 5: Remove all-zero rows
        df, msg = GenericCleaner._step_remove_zero_rows(df)
        if msg:
            messages.append(msg)

        if df.empty:
            raise EmptyDataError(
                "No lipid species with non-zero intensity values found."
            )

        messages.append(GenericCleaner._make_summary_message(initial_count, len(df)))
        return df.reset_index(drop=True), messages

    # ==================== Cleaning Steps ====================

    @staticmethod
    def repeated_names(df: pd.DataFrame, experiment: ExperimentConfig) -> List[str]:
        """Lipid names on several rows with different values, in the order
        they first appear, as cleaning would meet them (after name
        standardization, which can give two spellings one name)."""
        df = GenericCleaner._extract_columns(df, experiment.full_samples_list)
        df, _ = GenericCleaner._step_remove_invalid_rows(df)
        df = GenericCleaner.convert_columns_to_numeric(df, experiment.full_samples_list)
        df = df.drop_duplicates(subset=GenericCleaner._value_columns(df))
        return df.loc[df['LipidMolec'].duplicated(), 'LipidMolec'].unique().tolist()

    @staticmethod
    def _value_columns(df: pd.DataFrame) -> List[str]:
        """Columns that make two rows the same measurement: all but the
        retention time, so rows differing only in it are duplicates."""
        return [c for c in df.columns if c != 'BaseRt']

    @staticmethod
    def _step_remove_duplicates(
        df: pd.DataFrame, policy: Optional[str],
    ) -> Tuple[pd.DataFrame, List[str]]:
        """Drop rows repeating a name with identical values, then combine a
        name's remaining rows as ``policy`` says (see REPEATS_SUM)."""
        messages = []
        pre_count = len(df)
        values = GenericCleaner._value_columns(df)
        df = df.drop_duplicates(subset=values)
        if len(df) < pre_count:
            messages.append(
                f"Removed {pre_count - len(df)} duplicate rows (identical values)"
            )

        repeated = df['LipidMolec'].duplicated(keep=False)
        if not repeated.any():
            return df, messages
        names = df.loc[repeated, 'LipidMolec'].unique().tolist()
        shown = ", ".join(names[:_NAMES_SHOWN]) + (", ..." if len(names) > _NAMES_SHOWN else "")
        sample_cols = [c for c in df.columns if c.startswith('intensity[')]
        if policy == REPEATS_SUM:
            keys = [c for c in values if c not in sample_cols]
            summed = df.groupby(keys, sort=False, as_index=False, dropna=False)[sample_cols].sum()
            if 'BaseRt' in df.columns:
                # A summed name keeps the retention time of its largest row.
                total = df[sample_cols].sum(axis=1)
                largest = total.groupby([df[k] for k in keys], sort=False, dropna=False).idxmax()
                summed = summed.merge(df.loc[largest.to_numpy(), keys + ['BaseRt']], on=keys, how='left')
            df = summed
            messages.append(f"Summed the rows of {len(names)} repeated names: {shown}")
        elif policy == REPEATS_LARGEST:
            total = df[sample_cols].sum(axis=1)
            df = df.loc[total.groupby(df['LipidMolec'], sort=False).idxmax().sort_values()]
            messages.append(
                f"Kept the row with the largest total of {len(names)} repeated names: {shown}"
            )
        else:
            df = df.drop_duplicates(subset=['LipidMolec'])
            messages.append(
                f"Removed duplicate rows of {len(names)} repeated names, keeping "
                f"each one's first row: {shown}"
            )
        return df, messages

    # ==================== Column Extraction ====================

    @staticmethod
    def _extract_columns(
        df: pd.DataFrame,
        full_samples_list: List[str]
    ) -> pd.DataFrame:
        """
        Extract relevant columns for Generic format.

        Keeps: LipidMolec, ClassKey, intensity columns, and BaseRt if the
        upload had a retention time column.
        """
        col_map = {col.lower(): col for col in df.columns}
        columns_to_keep = []
        rename_dict = {}

        # Required columns
        columns_to_keep, rename_dict = GenericCleaner._add_required_columns(
            col_map, columns_to_keep, rename_dict
        )

        # Intensity columns
        columns_to_keep, rename_dict = GenericCleaner._add_intensity_columns(
            df, full_samples_list, columns_to_keep, rename_dict
        )

        if 'BaseRt' in df.columns:
            columns_to_keep.append('BaseRt')

        result_df = df[columns_to_keep].copy()
        return result_df.rename(columns=rename_dict)
