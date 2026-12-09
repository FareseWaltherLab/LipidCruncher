"""The eval cases' datasets: each case's frame and experiment.

Shared by the eval run (test_eval_suite.py) and the offline checks of the
cases (test_scorers.py), which compute every expected answer without an
API call.
"""
import os

import pandas as pd

from app.models.experiment import ExperimentConfig

from tests.conftest import make_skyline_long
from tests.evals import cases as C
from tests.evals import reference_analysis as ref

FIXTURES = os.path.join(os.path.dirname(__file__), "..", "fixtures")


def load_dataset(name: str):
    """Return (df, experiment) for a case's dataset."""
    if name == C.CANONICAL:
        return ref.load_canonical(), ExperimentConfig(
            conditions_list=["WT", "KO"], number_of_samples_list=[3, 3],
        )
    if name in (C.CHAIN_MOLECULAR, C.CHAIN_CONSOLIDATED):
        df = pd.read_csv(os.path.join(FIXTURES, f"{name}.csv"))
        # A single condition over all four samples. An experiment must
        # exist, otherwise `lc` would refuse for lack of one and the
        # refusal case would pass for entirely the wrong reason.
        return df, ExperimentConfig(
            conditions_list=["All"], number_of_samples_list=[4],
        )
    if name == C.RAW_REPEATS:
        # Four lipids seen again as [M+HCOO]-, at a tenth of the signal:
        # 28 rows, 24 lipids.
        df = ref.load_canonical().assign(MainIon="M+H")
        again = df.head(4).assign(MainIon="M+HCOO")
        conc = [c for c in df.columns if c.startswith("concentration[")]
        again[conc] = again[conc] * 0.1
        return pd.concat([df, again], ignore_index=True), ExperimentConfig(
            conditions_list=["WT", "KO"], number_of_samples_list=[3, 3],
        )
    if name == C.PG_CORRELATION:
        return ref.load_pg_correlation(), ExperimentConfig(
            conditions_list=["All"], number_of_samples_list=[21],
        )
    if name == C.CANONICAL_BQC:
        return ref.load_canonical_bqc(), ExperimentConfig(
            conditions_list=["WT", "KO", "BQC"], number_of_samples_list=[3, 3, 2],
        )
    if name == C.SUSPECT:
        return ref.load_canonical_suspect(), ExperimentConfig(
            conditions_list=["WT", "KO"], number_of_samples_list=[3, 3],
        )
    if name == C.THREE_GROUPS:
        df = ref.load_canonical()
        for ko, new in zip(("s4", "s5", "s6"), ("s7", "s8", "s9")):
            df[f"concentration[{new}]"] = df[f"concentration[{ko}]"] * 0.5
        return df, ExperimentConfig(
            conditions_list=["WT", "KO", "KO2"], number_of_samples_list=[3, 3, 3],
        )
    if name == C.UNEQUAL:
        return ref.load_unequal(), ExperimentConfig(
            conditions_list=["WT", "KO"], number_of_samples_list=[3, 4],
        )
    if name == C.SKYLINE_LONG:
        # Raw, pre-Generic data: the Transform tab needs no experiment.
        return make_skyline_long(), None
    if name == C.APP:
        return None, None
    if name == C.STUDIO:
        # Raw, pre-Generic data: the Transform tab needs no experiment.
        return pd.read_csv(os.path.join(FIXTURES, "ai_studio_test_dataset.csv")), None
    raise KeyError(f"Unknown dataset {name!r}")
