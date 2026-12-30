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
    if name == C.SUSPECT_TOTALS:
        return ref.load_canonical_totals(), ExperimentConfig(
            conditions_list=["WT", "KO"], number_of_samples_list=[3, 3],
        )
    if name == C.SUSPECT_STANDARDS:
        return ref.load_canonical_standards(), ExperimentConfig(
            conditions_list=["WT", "KO"], number_of_samples_list=[3, 3],
        )
    if name == C.THREE_GROUPS:
        df = ref.load_canonical()
        for ko, new in zip(("s4", "s5", "s6"), ("s7", "s8", "s9")):
            df[f"concentration[{new}]"] = df[f"concentration[{ko}]"] * 0.5
        return df, ExperimentConfig(
            conditions_list=["WT", "KO", "KO2"], number_of_samples_list=[3, 3, 3],
        )
    if name == C.QC_FIRST:
        df = ref.load_canonical()
        wt_mean = df[[f"concentration[s{i}]" for i in (1, 2, 3)]].mean(axis=1)
        moved = {f"concentration[s{i}]": f"concentration[s{i + 2}]" for i in range(1, 7)}
        df = df.rename(columns=moved)
        for ko, new in zip((6, 7, 8), (9, 10, 11)):
            df[f"concentration[s{new}]"] = df[f"concentration[s{ko}]"] * 0.5
        qc = pd.DataFrame({"concentration[s1]": 2 * wt_mean, "concentration[s2]": 2.1 * wt_mean})
        names = [c for c in df.columns if not c.startswith("concentration[")]
        samples = [f"concentration[s{i}]" for i in range(3, 12)]
        df = pd.concat([df[names], qc, df[samples]], axis=1)
        return df, ExperimentConfig(
            conditions_list=["QC", "WT", "KO", "KO2"], number_of_samples_list=[2, 3, 3, 3],
        )
    if name == C.UNEQUAL:
        return ref.load_unequal(), ExperimentConfig(
            conditions_list=["WT", "KO"], number_of_samples_list=[3, 4],
        )
    if name == C.RAW_IMPORT:
        return ref.load_raw_import(), ExperimentConfig(
            conditions_list=["WT", "KO"], number_of_samples_list=[3, 4],
        )
    if name == C.BQC_NOISY:
        return ref.load_bqc_noisy(), ExperimentConfig(
            conditions_list=["WT", "KO", "BQC"], number_of_samples_list=[3, 3, 3],
        )
    if name == C.THREE_MIXED:
        return ref.load_three_mixed(), ExperimentConfig(
            conditions_list=["WT", "KO", "KO2"], number_of_samples_list=[3, 3, 3],
        )
    if name == C.EXCLUDED:
        return ref.load_excluded_sample(), ExperimentConfig(
            conditions_list=["WT", "KO"], number_of_samples_list=[3, 2],
        )
    if name == C.SINGLE_KO:
        return ref.load_single_ko(), ExperimentConfig(
            conditions_list=["WT", "KO"], number_of_samples_list=[3, 1],
        )
    if name == C.RT_TREND:
        return ref.load_rt_trend(), ExperimentConfig(
            conditions_list=["WT", "KO"], number_of_samples_list=[3, 3],
        )
    if name in _UPLOADS:
        # Raw, pre-Generic data: the Transform tab needs no experiment.
        return _UPLOADS[name](), None
    if name == C.APP:
        return None, None
    if name == C.STUDIO:
        # Raw, pre-Generic data: the Transform tab needs no experiment.
        return pd.read_csv(os.path.join(FIXTURES, "ai_studio_test_dataset.csv")), None
    raise KeyError(f"Unknown dataset {name!r}")


def _skyline_isomers() -> pd.DataFrame:
    """make_skyline_long with a second peak for PC(31:1), PC(33:1) and
    PC(35:1): the same adduct, 1.5 min later, Peak Rank 2, a third of the
    first peak's area."""
    df = make_skyline_long()
    again = df[df["Molecule"].isin(["PC(31:1)", "PC(33:1)", "PC(35:1)"])].copy()
    again["Retention Time"] += 1.5
    again["Peak Rank"] = 2
    again["Area"] = (again["Area"] / 3).round(1)
    return pd.concat([df, again], ignore_index=True)


def _skyline_mixed() -> pd.DataFrame:
    """A Skyline export like Wei's (2026-12-23): every lipid as [M+NH4],
    PC(31:1)-PC(40:1) also as [M+Na] (a fifth of the area), PC(41:1)-
    PC(44:1) only as [M+Na] (4 of 15 lipids; [M+NH4] carries most PC
    signal), a second [M+NH4] peak for PC(31:1) and PC(33:1) (1.5 min
    later, a third of the area), and a PC standard seen only as [M+Na]."""
    df = make_skyline_long()
    number = df["Molecule"].str.extract(r"PC\((\d+):")[0].astype(float)

    def sodium(rows):
        return rows.assign(**{
            "Precursor Adduct": "[M+Na]", "Product Adduct": "[M+Na]",
            "Precursor Mz": rows["Precursor Mz"] + 4.96,
            "Product Mz": rows["Product Mz"] + 4.96,
        })

    both = df[number.between(31, 40)]
    late = df[number >= 41]
    only_sodium = sodium(late).assign(Area=(late["Area"] / 5).round(1))
    also_sodium = sodium(both).assign(Area=(both["Area"] / 5).round(1))
    peaks = df[df["Molecule"].isin(["PC(31:1)", "PC(33:1)"])].copy()
    peaks["Retention Time"] += 1.5
    peaks["Peak Rank"] = 2
    peaks["Area"] = (peaks["Area"] / 3).round(1)
    standard = sodium(df[df["Molecule"] == "PC(31:1)"]).assign(
        Molecule="PC 15:0_18:1(d7)", Area=5000.0,
    )
    return pd.concat(
        [df[~(number >= 41)], only_sodium, also_sodium, peaks, standard],
        ignore_index=True,
    )


# Uploads for the Transform tab, which needs no experiment.
_UPLOADS = {
    C.SKYLINE_LONG: make_skyline_long,
    C.SKYLINE_ISOMERS: _skyline_isomers,
    C.SKYLINE_MIXED: _skyline_mixed,
    C.AREA_HEIGHT: ref.load_area_height,
    C.TRANSPOSED: ref.load_transposed,
    C.TEXT_NUMBERS: ref.load_text_numbers,
    C.DUPLICATE_ADDUCTS: ref.load_duplicate_adducts,
    C.LONG_PLAIN: ref.load_long_plain,
    C.TECH_REPS: ref.load_technical_replicates,
}


def bqc_label(name: str):
    """The BQC condition of a dataset, as the sidebar names it."""
    return "BQC" if name in (C.CANONICAL_BQC, C.BQC_NOISY) else None


def confirmed_samples(name: str, df: pd.DataFrame):
    """The sample columns the AI Studio sidebar confirms for an upload,
    which the Transform tab is given: none for a file with one row per
    lipid and sample (the sidebar sends it to Transform first) or with
    samples as rows (its columns are lipids, not samples)."""
    if name == C.STUDIO:
        return list(df.columns[6:])
    if name == C.AREA_HEIGHT:
        return [c for c in df.columns if c.startswith("Area[")]
    if name in (C.TEXT_NUMBERS, C.DUPLICATE_ADDUCTS, C.TECH_REPS):
        return [c for c in df.columns if c[:2] in ("WT", "KO")]
    return None
