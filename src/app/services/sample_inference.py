"""Guesses for the AI Studio sidebar on a file of unknown format.

Which columns hold sample values, and which condition each sample belongs
to. Every guess is only a default the user reviews and edits.
"""

import re
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd

from app.services.format_detection import GENERIC_METADATA_NAME_PATTERNS

# 'Area[KO-1]': a measurement name with the sample in brackets.
_FAMILY = re.compile(r'^(?P<family>[^\[\]]+)\[(?P<sample>[^\[\]]+)\]$')

# A trailing replicate number, with an optional separator and 'rep' or
# 'replicate' before it: 'KO-1', 'KO_rep2', 'WT 3', 'WT3'.
_REPLICATE_SUFFIX = re.compile(
    r'(?:[\s_\-.]+(?:rep(?:licate)?)?[\s_\-.]*)?\d+$', re.IGNORECASE,
)

# Words in a column name that say it holds the measured values of a
# long-format file: 'Area', 'Total Area', 'Intensity'.
_VALUE_WORDS = frozenset({
    'area', 'intensity', 'height', 'abundance', 'value', 'concentration',
    'amount', 'response', 'quantity',
})

# A sum composition or chain ('34:1'): marks a column of lipid names.
_CHAIN = re.compile(r'\d+:\d+')

# Names of columns that say which signal a row is (adduct, transition,
# charge, polarity, m/z), as opposed to per-peak measurements.
_SIGNAL_FORM = re.compile(r'adduct|transition|fragment|charge|polarity|\bion\b|m/?z', re.I)
# A retention time column.
_RETENTION = re.compile(r'retention|\brt\b', re.I)


@dataclass(frozen=True)
class LongLayout:
    """A file with one row per lipid and sample (long format), so the
    samples are the values of a column rather than columns.

    Attributes:
        lipid_column: The column of lipid names.
        sample_column: The column whose values name the samples.
        samples: Those values, in the order they first appear.
        value_columns: The columns that may hold the intensities: those
            named for it ('Area', 'Intensity', ...), else every numeric
            column that is not metadata. Exactly one means it is known.
        repeated_pairs: Lipid–sample pairs on more than one row: the same
            lipid as another adduct or transition, or separate peaks (often
            isomers) sharing one name.
        repeated_example: One such pair, (lipid, sample).
        repeated_differ: The other columns whose values differ between
            repeated rows (an adduct column, or only a retention time),
            which say why the lipid repeats.
        form_columns: Those of ``repeated_differ`` that say which signal a
            row is: an adduct, transition, charge, polarity or m/z (text
            columns, or named so).
        peak_pairs: Lipid–sample pairs still on more than one row within
            one value of ``form_columns`` (all repeated pairs when there are
            none): separate peaks sharing a name, as in a file with both
            several adducts and isomer peaks.
        peak_differ: The retention time columns that differ between those
            rows.
    """
    lipid_column: str
    sample_column: str
    samples: Tuple[str, ...]
    value_columns: Tuple[str, ...]
    repeated_pairs: int = 0
    repeated_example: Optional[Tuple[str, str]] = None
    repeated_differ: Tuple[str, ...] = ()
    form_columns: Tuple[str, ...] = ()
    peak_pairs: int = 0
    peak_differ: Tuple[str, ...] = ()


class SampleInferenceService:
    """Static guesses about sample columns and conditions."""

    @staticmethod
    def numeric_columns(df: pd.DataFrame) -> List[str]:
        """Columns holding at least one number; only these can be samples."""
        return [
            c for c in df.columns
            if pd.to_numeric(df[c], errors='coerce').notna().any()
        ]

    @staticmethod
    def column_families(columns: Sequence[str]) -> Dict[str, List[str]]:
        """Group 'Name[sample]' columns by Name.

        'Area[KO-1]' and 'Area[KO-2]' fall under 'Area'. A name with a single
        column is not a family and is left out.
        """
        families: Dict[str, List[str]] = {}
        for c in columns:
            match = _FAMILY.match(str(c))
            if match:
                families.setdefault(match['family'], []).append(c)
        return {name: cols for name, cols in families.items() if len(cols) > 1}

    @staticmethod
    def sample_name(column: str) -> str:
        """'Area[KO-1]' → 'KO-1'; any other column name is returned as is."""
        match = _FAMILY.match(str(column))
        return match['sample'] if match else str(column)

    @staticmethod
    def looks_like_metadata(name: str) -> bool:
        """Whether a column name looks like per-lipid metadata (RT, m/z,
        score, ...) rather than a sample.

        Uses the Generic detector's name patterns, matched on words so that
        'PrecursorMZ' and 'Notes' match but 'Heart_1' does not match 'rt'.
        A pattern of four or more letters also matches a longer word that
        starts with it ('note' → 'Notes').
        """
        spaced = re.sub(r'([a-z])([A-Z])', r'\1 \2', str(name)).lower()
        words = [w for w in re.split(r'[^a-z0-9/]+', spaced) if w]
        joined = f" {' '.join(words)} "
        for pattern in GENERIC_METADATA_NAME_PATTERNS:
            if ' ' in pattern:
                if f' {pattern} ' in joined:
                    return True
            elif any(
                w == pattern or (len(pattern) >= 4 and w.startswith(pattern))
                for w in words
            ):
                return True
        return False

    @staticmethod
    def guess_conditions(sample_names: Sequence[str]) -> Optional[List[str]]:
        """Guess each sample's condition by dropping a trailing replicate
        number: 'KO-1', 'KO_rep2', 'WT3' → 'KO', 'KO', 'WT'.

        Returns None when the names show no grouping: a name that is only a
        number, fewer than two conditions, or no condition with two samples.
        """
        guesses = [
            _REPLICATE_SUFFIX.sub('', str(name)).strip() for name in sample_names
        ]
        if not all(guesses):
            return None
        counts = Counter(guesses)
        if len(counts) < 2 or max(counts.values()) < 2:
            return None
        return guesses

    @staticmethod
    def lipid_column(df: pd.DataFrame):
        """The column of lipid names, by ``long_layout``'s rule: the text
        column whose distinct values most often hold a chain ('34:1'; the
        first text column if none do). None if no column holds text."""
        distinct = {
            c: pd.Series(df[c].dropna().unique()).astype(str)
            for c in df.columns if df[c].dtype == object
        }
        text = [c for c, v in distinct.items() if v.str.contains('[A-Za-z]').any()]
        if not text:
            return None
        return max(text, key=lambda c: distinct[c].str.contains(_CHAIN).mean())

    @staticmethod
    def long_layout(df: pd.DataFrame) -> Optional[LongLayout]:
        """Whether the file has one row per lipid and sample, and how.

        The lipid names are the text column whose distinct values most often
        hold a chain ('34:1'; the first text column if none do), and most lipids
        must be on more than one row. The samples are the other text
        column, not named like metadata, of which a lipid's rows carry more
        than half the values (the most values, if several do): a Skyline
        export's 'Replicate'. A class column fails this, as each lipid has
        one class.

        Returns:
            The layout, or None for a file with a row per lipid.
        """
        # Distinct values only: string tests on every row of a long file
        # take seconds, and the sidebar runs this on every rerun.
        distinct = {
            c: pd.Series(df[c].dropna().unique()).astype(str)
            for c in df.columns if df[c].dtype == object
        }
        text = [c for c, v in distinct.items() if v.str.contains('[A-Za-z]').any()]
        if len(text) < 2:
            return None
        lipid = max(text, key=lambda c: distinct[c].str.contains(_CHAIN).mean())
        if df[lipid].value_counts().median() < 2:
            return None

        sample, most = None, 1
        for col in text:
            if col == lipid or SampleInferenceService.looks_like_metadata(col):
                continue
            n = df[col].nunique()
            per_lipid = df.groupby(lipid)[col].nunique().mean()
            if n > most and per_lipid / n > 0.5:
                sample, most = col, n
        if sample is None:
            return None
        return SampleInferenceService.long_layout_of(df, lipid, sample)

    @staticmethod
    def long_layout_of(
        df: pd.DataFrame, lipid, sample, value_columns: Optional[Sequence] = None,
    ) -> LongLayout:
        """The long layout with these lipid and sample columns (found by
        ``long_layout``, or read by the AI): its samples, its intensity
        columns (``value_columns`` if given, else those named for it, else
        every numeric column that is not metadata) and its repeated
        lipid-sample pairs."""
        if value_columns is None:
            numeric = [
                c for c in df.columns
                if c not in (lipid, sample)
                and pd.api.types.is_numeric_dtype(df[c])
                and not SampleInferenceService.looks_like_metadata(c)
            ]
            named = [
                c for c in numeric
                if _VALUE_WORDS & set(re.split(r'[^a-z]+', str(c).lower()))
            ]
            value_columns = named or numeric
        pairs = df.groupby([lipid, sample]).size()
        repeated = pairs[pairs > 1]
        differ: Tuple[str, ...] = ()
        form: Tuple[str, ...] = ()
        peak_pairs, peak_differ = 0, ()
        if len(repeated):
            rows = df[df.set_index([lipid, sample]).index.isin(repeated.index)]
            others = [c for c in df.columns
                      if c not in (lipid, sample) and c not in value_columns]
            varying = rows.groupby([lipid, sample])[others].nunique(dropna=False).max()
            differ = tuple(c for c in others if varying[c] > 1)
            form = tuple(
                c for c in differ
                if not pd.api.types.is_numeric_dtype(df[c]) or _SIGNAL_FORM.search(str(c))
            )
            keys = [lipid, sample, *form]
            within = rows.groupby(keys, dropna=False).size()
            within = within[within > 1]
            peak_pairs = within.droplevel(list(range(2, len(keys)))).index.nunique()
            if peak_pairs:
                peaks = rows.set_index(keys).index.isin(within.index)
                retention = [c for c in differ if c not in form and _RETENTION.search(str(c))]
                spread = rows[peaks].groupby(keys, dropna=False)[retention].nunique().max()
                peak_differ = tuple(str(c) for c in retention if spread[c] > 1)
        return LongLayout(
            lipid_column=str(lipid),
            sample_column=str(sample),
            samples=tuple(str(s) for s in df[sample].dropna().unique()),
            value_columns=tuple(str(c) for c in value_columns),
            repeated_pairs=len(repeated),
            repeated_example=(
                tuple(str(v) for v in repeated.index[0]) if len(repeated)
                else None
            ),
            repeated_differ=tuple(str(c) for c in differ),
            form_columns=tuple(str(c) for c in form),
            peak_pairs=peak_pairs,
            peak_differ=peak_differ,
        )
