"""Validate the retention time model on a data file.

Loads the file the way the app does (LipidSearch 5.0, LipidSearch 5.2 with
its Alignment Setting file, or MS-DIAL; default cleaning settings), runs the
retention time check (services/retention_time_model.py) and reports, for a
range of thresholds:

  - how many species it flags in the file as uploaded;
  - how many planted errors it catches: each run shifts 5 % of the species
    in every modelled class by a multiple of that class's spread (at least
    0.3 min), up or down at random;
  - with --known-wrong, how many of the listed species it flags.

Usage:
  python scripts/rt_model_validation.py DATA [--alignment FILE]
      [--known-wrong FILE] [--min-deviation MIN] [--reps N] [--flags OUT.csv]

--known-wrong takes one lipid name per line, as LipidCruncher or the search
software writes it (PC 16:0_18:1 or PC(16:0_18:1)). --flags writes every
species with its prediction, deviation and score, worst first.
"""
import argparse
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from app.models.experiment import ExperimentConfig  # noqa: E402
from app.services.data_standardization import DataStandardizationService  # noqa: E402
from app.services.format_detection import DataFormat, FormatDetectionService  # noqa: E402
from app.services.lipid_names import standardize_lipid_name  # noqa: E402
from app.services.lipidsearch_alignment import has_grouped_per_file_columns  # noqa: E402
from app.services.retention_time_model import (  # noqa: E402
    DEFAULT_MIN_DEVIATION,
    DEFAULT_THRESHOLD,
    RetentionTimeModelService,
)
from app.services.standardization.lipidsearch import standardize_with_alignment  # noqa: E402
from app.workflows.data_ingestion import DataIngestionWorkflow, IngestionConfig  # noqa: E402

THRESHOLDS = (2.0, 2.5, 3.0, 3.5, 4.0)
MULTIPLES = (3, 5, 8)
PLANTED_FRACTION = 0.05
MIN_PLANTED_SHIFT = 0.3


def load(path: str, alignment: str = None) -> pd.DataFrame:
    """The cleaned data, read and cleaned as the app does."""
    text = Path(path).read_text(encoding='utf-8')
    raw = pd.read_csv(io.StringIO(text), sep=FormatDetectionService.sniff_delimiter(text))
    data_format = FormatDetectionService.detect_format(raw)
    if data_format not in (DataFormat.LIPIDSEARCH, DataFormat.MSDIAL):
        raise SystemExit(
            f'{path}: read as {data_format.value}; only LipidSearch and MS-DIAL '
            'exports have retention times'
        )

    if data_format == DataFormat.LIPIDSEARCH and has_grouped_per_file_columns(raw):
        if not alignment:
            raise SystemExit(f'{path}: a dual-polarity LipidSearch 5.2 export needs --alignment')
        result = standardize_with_alignment(raw, Path(alignment).read_text(encoding='utf-8'))
    else:
        result = DataStandardizationService.validate_and_standardize(raw, data_format)
    if not result.success:
        raise SystemExit(f'{path}: {result.message}')

    # Cleaning only needs the sample count; the grouping is irrelevant here.
    conditions = result.lipidsearch_conditions or ['All']
    counts = result.lipidsearch_samples_per_condition or [result.n_intensity_cols]
    experiment = ExperimentConfig(
        n_conditions=len(conditions), conditions_list=conditions,
        number_of_samples_list=counts,
    )
    ingested = DataIngestionWorkflow.run(
        result.standardized_df, IngestionConfig(experiment=experiment, data_format=data_format),
    )
    if not ingested.is_valid:
        raise SystemExit(f'{path}: {"; ".join(ingested.validation_errors)}')
    return ingested.cleaned_df


def flags(species: pd.DataFrame, threshold: float, min_deviation: float) -> pd.Series:
    """Which species a threshold flags (the service's rule, from its scores)."""
    return (species['Score'].abs() > threshold) & (species['Deviation'].abs() >= min_deviation)


def planted_catch(
    df: pd.DataFrame, min_deviation: float, reps: int, seed: int,
) -> pd.DataFrame:
    """Share of planted errors flagged, per threshold (rows) and multiple (columns)."""
    rng = np.random.default_rng(seed)
    base = RetentionTimeModelService.check(df)
    spread = base.groups.set_index('Group')['Spread']
    modelled = base.species[base.species['PredictedRt'].notna()]
    caught = {(t, m): 0 for t in THRESHOLDS for m in MULTIPLES}
    planted_total = {m: 0 for m in MULTIPLES}
    for multiple in MULTIPLES:
        for _ in range(reps):
            shifts = {}
            for group, members in modelled.groupby('Group'):
                n = max(1, round(PLANTED_FRACTION * len(members)))
                size = max(multiple * spread[group], MIN_PLANTED_SHIFT)
                for lipid in rng.choice(members['LipidMolec'], n, replace=False):
                    shifts[lipid] = size * rng.choice([-1, 1])
            shifted = df.copy()
            shifted['BaseRt'] = shifted['BaseRt'] + shifted['LipidMolec'].map(shifts).fillna(0)
            species = RetentionTimeModelService.check(shifted).species
            planted = species['LipidMolec'].isin(shifts)
            planted_total[multiple] += int(planted.sum())
            for threshold in THRESHOLDS:
                caught[threshold, multiple] += int((flags(species, threshold, min_deviation) & planted).sum())
    return pd.DataFrame(
        {f'caught {m}x': [caught[t, m] / planted_total[m] for t in THRESHOLDS] for m in MULTIPLES},
        index=THRESHOLDS,
    )


def read_known_wrong(path: str) -> list:
    names = [line.strip() for line in Path(path).read_text(encoding='utf-8').splitlines()]
    return [standardize_lipid_name(n) for n in names if n]


def report(df, min_deviation, reps, seed, known_wrong=None) -> str:
    result = RetentionTimeModelService.check(df, min_deviation=min_deviation)
    species = result.species
    modelled = species['PredictedRt'].notna()
    flagged = species['Flagged']
    lines = [
        f'{len(species)} species with a retention time, {modelled.sum()} modelled '
        f'in {(result.groups["Model"] != "").sum()} groups. At the default threshold, '
        f'{(flagged & species["LowSignal"]).sum()} of {flagged.sum()} flagged species are '
        'low signal (25 % if unrelated).',
        '',
        'Groups:',
        result.groups.round(3).to_string(index=False),
        '',
    ]

    table = pd.DataFrame(index=pd.Index(THRESHOLDS, name='threshold (SD)'))
    table['flagged as uploaded'] = [
        f'{flags(species, t, min_deviation).sum()} ({flags(species, t, min_deviation).sum() / modelled.sum():.1%})'
        for t in THRESHOLDS
    ]
    catch = planted_catch(df, min_deviation, reps, seed)
    for column in catch.columns:
        table[column] = catch[column].map('{:.0%}'.format)

    if known_wrong:
        present = species['LipidMolec'].isin(known_wrong)
        missing = sorted(set(known_wrong) - set(species['LipidMolec']))
        table['known wrong flagged'] = [
            f'{(flags(species, t, min_deviation) & present).sum()} of {present.sum()}'
            for t in THRESHOLDS
        ]
    lines += [
        f'Minimum deviation {min_deviation} min. Planted errors: {PLANTED_FRACTION:.0%} of each '
        f'modelled class shifted by N x its spread (at least {MIN_PLANTED_SHIFT} min), '
        f'{reps} runs each.',
        table.to_string(),
    ]

    if known_wrong:
        listed = species[present].copy()
        listed['flagged at default'] = flags(listed, DEFAULT_THRESHOLD, min_deviation)
        lines += [
            '',
            'Known wrong species:',
            listed[['LipidMolec', 'Group', 'BaseRt', 'PredictedRt', 'Deviation', 'Score',
                    'LowSignal', 'flagged at default']].round(2).to_string(index=False),
        ]
        if missing:
            lines += ['', f'Not in the cleaned data ({len(missing)}): ' + ', '.join(missing)]
    return '\n'.join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('data')
    parser.add_argument('--alignment', help='LipidSearch 5.2 Alignment Setting file')
    parser.add_argument('--known-wrong', help='file of known misassigned species, one per line')
    parser.add_argument('--min-deviation', type=float, default=DEFAULT_MIN_DEVIATION)
    parser.add_argument('--reps', type=int, default=5)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--flags', help='write every species and its score to this CSV')
    args = parser.parse_args(argv)

    df = load(args.data, args.alignment)
    known_wrong = read_known_wrong(args.known_wrong) if args.known_wrong else None
    print(report(df, args.min_deviation, args.reps, args.seed, known_wrong))
    if args.flags:
        species = RetentionTimeModelService.check(df, min_deviation=args.min_deviation).species
        species.reindex(species['Score'].abs().sort_values(ascending=False).index).to_csv(
            args.flags, index=False,
        )
    return 0


if __name__ == '__main__':
    sys.exit(main())
