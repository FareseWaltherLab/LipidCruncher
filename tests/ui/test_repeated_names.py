"""Full app: a Generic upload with a lipid name on several rows.

Before 2026-12-25 the Generic cleaner kept each repeated name's first row
and dropped the rest, with only "Removed N duplicate entries" to show for
it. For separate peaks of one species (isomers, Wei's Skyline data) that
lost signal and could flip a fold change. Now the user is shown the names
and chooses: sum them, or keep the row with the largest total.
"""
import io
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from app.constants import PAGE_APP
from tests.ui.conftest import DEFAULT_TIMEOUT, FakeUpload

MAIN_APP = str(Path(__file__).parents[2] / 'src' / 'main_app.py')

# PC 34:1 twice with different values (KO's second peak is large), PE 36:2
# twice with identical values.
CSV = (
    b"Lipid,WT1,WT2,KO1,KO2\n"
    b"PC 34:1,1000,1100,900,950\n"
    b"PC 34:1,400,380,900,880\n"
    b"PE 36:2,800,790,600,610\n"
    b"PE 36:2,800,790,600,610\n"
    b"PC 32:0,300,310,280,290\n"
    b"TG 52:2,500,520,700,710\n"
)
CHOICE = 'repeated_names_choice'


def _uploaded(fake_uploads, csv=CSV):
    at = AppTest.from_file(MAIN_APP, default_timeout=DEFAULT_TIMEOUT)
    at.session_state['page'] = PAGE_APP
    at.run()
    fake_uploads['Upload'] = FakeUpload('mine.csv', csv)
    at.run()
    at.sidebar.number_input(key='n_samples_0').set_value(2).run()
    at.sidebar.number_input(key='n_samples_1').set_value(2).run()
    at.sidebar.checkbox(key='confirm_checkbox').check().run()
    assert not at.exception, at.exception
    return at


def _pc_34_1(at):
    df = at.session_state['ingestion_result'].cleaned_df.set_index('LipidMolec')
    return df.loc['PC 34:1', [f'intensity[s{i}]' for i in range(1, 5)]].tolist()


def test_processing_waits_for_a_choice(fake_uploads):
    at = _uploaded(fake_uploads)
    warning = next(w.value for w in at.warning if 'more than one row' in w.value)
    assert '**1 lipid name appears on more than one row with different values:** PC 34:1.' in warning
    assert at.radio(key=CHOICE).value is None
    assert any('Choose how to combine' in i.value for i in at.info)
    assert at.session_state['ingestion_result'] is None


def test_sum(fake_uploads):
    at = _uploaded(fake_uploads)
    at.radio(key=CHOICE).set_value(at.radio(key=CHOICE).options[0]).run()
    assert not at.exception, at.exception
    assert _pc_34_1(at) == [1400, 1480, 1800, 1830]
    cleaned = at.session_state['ingestion_result'].cleaned_df
    assert list(cleaned['LipidMolec']).count('PE 36:2') == 1


def test_keep_the_largest(fake_uploads):
    at = _uploaded(fake_uploads)
    at.radio(key=CHOICE).set_value(at.radio(key=CHOICE).options[1]).run()
    assert not at.exception, at.exception
    assert _pc_34_1(at) == [1000, 1100, 900, 950]
    assert at.session_state['_preserved_repeated_names_choice'] == at.radio(key=CHOICE).options[1]


def test_identical_rows_alone_ask_nothing(fake_uploads):
    at = _uploaded(fake_uploads, CSV.replace(b"PC 34:1,400,380,900,880\n", b""))
    assert not [w for w in at.warning if 'more than one row' in w.value]
    assert at.session_state['ingestion_result'] is not None


def test_the_choice_reaches_the_reports(fake_uploads, captured_downloads):
    """The PDF cover and the LSI report share this list of filter changes."""
    at = _uploaded(fake_uploads)
    at.radio(key=CHOICE).set_value(at.radio(key=CHOICE).options[0]).run()
    at.radio(key='norm_method_selection').set_value('None (pre-normalized data)').run()
    [b for b in at.button if b.label.startswith('Next')][0].click().run()
    assert not at.exception, at.exception
    report = pd.read_csv(io.BytesIO(captured_downloads['lsi_download_csv']))
    changes = dict(zip(report['Item'], report['Value']))['Filters changed from defaults']
    assert "1 repeated lipid name: rows summed (separate peaks of one species)" in changes

