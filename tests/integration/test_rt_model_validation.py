"""The retention time model validation script, run on the sample datasets."""

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    'rt_model_validation', ROOT / 'scripts' / 'rt_model_validation.py',
)
rt_model_validation = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rt_model_validation)

LIPIDSEARCH = str(ROOT / 'sample_datasets' / 'lipidsearch5_test_dataset.csv')


def test_report_with_known_wrong_species(tmp_path, capsys):
    known = tmp_path / 'known_wrong.txt'
    # One the model flags, one it does not (in the search software's own
    # notation), one absent from the data.
    known.write_text('SM d44:6\nPC(16:0_18:1)\nPC 99:9\n')
    out_csv = tmp_path / 'flags.csv'
    rt_model_validation.main([
        LIPIDSEARCH, '--known-wrong', str(known), '--reps', '1', '--flags', str(out_csv),
    ])
    report = capsys.readouterr().out

    assert 'Groups:' in report
    table = report[report.index('threshold (SD)'):report.index('Known wrong species:')]
    for threshold in rt_model_validation.THRESHOLDS:
        assert f'\n{threshold} ' in table
    assert '1 of 2' in table
    assert 'Not in the cleaned data (1): PC 99:9' in report

    flags = pd.read_csv(out_csv)
    assert flags['Score'].dropna().abs().is_monotonic_decreasing
    assert flags.loc[flags['LipidMolec'] == 'SM d44:6', 'Flagged'].item()


def test_planted_errors_are_caught_more_as_they_grow():
    df = rt_model_validation.load(LIPIDSEARCH)
    catch = rt_model_validation.planted_catch(df, min_deviation=0.2, reps=1, seed=0)
    at_default = catch.loc[3.0]
    assert at_default['caught 3x'] < at_default['caught 5x'] <= at_default['caught 8x']
    assert at_default['caught 8x'] > 0.8


def test_refuses_a_format_without_retention_times():
    with pytest.raises(SystemExit, match='only LipidSearch and MS-DIAL'):
        rt_model_validation.load(str(ROOT / 'sample_datasets' / 'generic_test_dataset.csv'))
