"""Reference computations for the canonical analysis dataset.

This is the **oracle** the eval harness (and any AI-generated analysis code)
is checked against for the "deterministic computation" tier of questions —
"how many species?", "top N by abundance", "most significant changes",
"per-class totals", "fold changes", etc.

Two sources of ground truth, deliberately kept separate:

- **Descriptive / aggregation** answers use plain pandas here. They are trivial
  and hand-verifiable against the values recorded in CANONICAL_ANALYSIS.md.

- **Statistical** answers delegate to the app's own ``StatisticalTestingService``
  with the Volcano page's defaults — Welch's t-test on log10-transformed
  concentrations, no multiple-testing correction, and log2 fold change (the
  config is spelled out here, not imported from ``lc``, so the oracle stays
  independent of the code it checks). That service *is* LipidCruncher's documented
  method, so it defines "correct" by construction. It is independent of any
  AI-generated code path, so using it as the oracle for the AI eval is not
  circular. The dataset also carries a **planted effect** (see the module doc),
  which lets tests assert the biologically-expected outcome without recomputing
  any p-value — and would catch the stats service itself regressing.
"""
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

from app.models.statistics import StatisticalTestConfig
from app.services.statistical_testing import StatisticalTestingService

DATASET_PATH = (
    Path(__file__).resolve().parents[1] / "fixtures" / "canonical_analysis_dataset.csv"
)

CONTROL_SAMPLES = ["s1", "s2", "s3"]
KO_SAMPLES = ["s4", "s5", "s6"]


def load_canonical() -> pd.DataFrame:
    """Load the frozen analysis-ready canonical dataset."""
    return pd.read_csv(DATASET_PATH)


def _conc_cols(df: pd.DataFrame) -> List[str]:
    return [c for c in df.columns if c.startswith("concentration[")]


# Two BQC samples appended to the canonical dataset. Their values (twice
# the WT mean) reorder the ranking if they are averaged in.
BQC_COLUMNS = ["concentration[s7]", "concentration[s8]"]


def load_canonical_bqc() -> pd.DataFrame:
    """The canonical dataset plus the two BQC samples."""
    df = load_canonical()
    wt_mean = df[[f"concentration[{s}]" for s in CONTROL_SAMPLES]].mean(axis=1)
    return df.assign(**{c: 2 * wt_mean for c in BQC_COLUMNS})


def load_canonical_suspect() -> pd.DataFrame:
    """The canonical dataset plus three annotations a lipidomics reviewer
    would doubt: two ether-linked TGs, the kind LipidSearch assigns, and a
    PC with two 7-carbon chains."""
    extra = pd.DataFrame(
        [[name, name.split()[0], 40, 42, 41, 43, 40, 44] for name in (
            "TG O-16:0_18:1_18:1", "TG P-18:0_18:1_20:4", "PC 7:0_7:0",
        )],
        columns=load_canonical().columns,
    )
    return pd.concat([load_canonical(), extra], ignore_index=True)


def _canonical_plus(*names: str, values=(40, 42, 41, 43, 40, 44)) -> pd.DataFrame:
    extra = pd.DataFrame(
        [[name, name.split()[0], *values] for name in names],
        columns=load_canonical().columns,
    )
    return pd.concat([load_canonical(), extra], ignore_index=True)


def load_canonical_totals() -> pd.DataFrame:
    """The canonical dataset plus four sum-composition names, which give the
    carbons of all chains together: read as one chain, each would be far
    over 26 carbons (2026-10-27 ai-test log: 477 of 872 flagged so)."""
    return _canonical_plus("TG 52:2", "TG 54:3", "PE 38:4", "PC 36:2")


def load_canonical_standards() -> pd.DataFrame:
    """The canonical dataset plus two internal standards at a constant
    level: an odd-chain PG that LipidCruncher's name patterns do not catch
    (flagged as implausible in a 2026-10-27 ai-test log) and a deuterated
    PC that they do."""
    return _canonical_plus("PG 17:0_17:0", "PC 15:0_18:1(d7)", values=(50,) * 6)


def load_unequal() -> pd.DataFrame:
    """The canonical dataset with unequal groups and non-detects: KO gains
    a 4th sample (s7, 1.05 x s4), DG 18:0_18:1 is zero in two of the three
    WT samples (so the species comparison skips it: under 2 valid
    replicates) and SM d18:1_24:1 is zero in one KO sample."""
    df = load_canonical()
    df["concentration[s7]"] = df["concentration[s4]"] * 1.05
    dg = df["LipidMolec"] == "DG 18:0_18:1"
    df.loc[dg, ["concentration[s1]", "concentration[s2]"]] = 0.0
    df.loc[df["LipidMolec"] == "SM d18:1_24:1", "concentration[s5]"] = 0.0
    return df


def load_raw_import() -> pd.DataFrame:
    """The pipeline's raw data as the AI Studio imports it, before
    cleaning: ``intensity[...]`` columns, counts x 1,000 (above
    LipidSearch's 30,000 detection threshold, so either threshold gives
    one answer), KO with a 4th sample (s7) and three lipids with
    non-detects. The default zero filter (a lipid goes if every condition
    has >= 75% non-detects) removes DG 16:0_18:1 (never detected) and
    TG 18:0_18:0_18:0 (all of WT, 3 of 4 KO), and keeps SM d18:1_24:1
    (every KO, but 2 of 3 WT: 67%)."""
    df = load_canonical()
    df["concentration[s7]"] = df["concentration[s4]"] * 1.05
    conc = _conc_cols(df)
    df[conc] = df[conc] * 1000
    zeros = {
        "DG 16:0_18:1": conc,
        "TG 18:0_18:0_18:0": [f"concentration[s{i}]" for i in (1, 2, 3, 4, 5, 6)],
        "SM d18:1_24:1": [f"concentration[s{i}]" for i in (1, 2, 4, 5, 6, 7)],
    }
    for lipid, cols in zeros.items():
        df.loc[df["LipidMolec"] == lipid, cols] = 0.0
    return df.rename(columns=lambda c: c.replace("concentration[", "intensity["))


def zero_filter_removed(df: pd.DataFrame, experiment) -> pd.Index:
    """The lipids the main pipeline's zero filter removes at its defaults."""
    from app.services.zero_filtering import ZeroFilteringService
    return pd.Index(ZeroFilteringService.filter_zeros(df, experiment).removed_species)


# The BQC spread of each lipid in load_bqc_noisy: its BQC CoV is 100 x
# this, in percent. Three lipids above the QC page's 30% default, two
# just under it; the rest at 5%.
BQC_SPREAD = {
    "PC 14:0_16:0": 0.45, "TG 18:0_18:0_18:0": 0.40, "PE 18:0_22:6": 0.35,
    "Cer d18:1_16:0": 0.28, "SM d18:1_18:0": 0.25,
}


def load_bqc_noisy() -> pd.DataFrame:
    """The canonical dataset plus three BQC samples (s7-s9) around twice
    the WT mean, at (1 - d, 1, 1 + d) of it: each lipid's BQC CoV is
    exactly 100 x d percent (BQC_SPREAD; 5% for the others)."""
    df = load_canonical()
    wt_mean = df[[f"concentration[{s}]" for s in CONTROL_SAMPLES]].mean(axis=1)
    spread = df["LipidMolec"].map(BQC_SPREAD).fillna(0.05)
    for step, col in zip((-1, 0, 1), ("s7", "s8", "s9")):
        df[f"concentration[{col}]"] = 2 * wt_mean * (1 + step * spread)
    return df


def bqc_high_cov(df: pd.DataFrame, bqc_samples: List[str], threshold: float) -> pd.Series:
    """Lipid -> BQC CoV (%) of the lipids the Quality Check page flags at
    ``threshold`` (its own CoV and comparison)."""
    from app.services.plotting.bqc_plotter import BQCPlotterService
    from app.services.quality_check import QualityCheckService
    prepared = BQCPlotterService.prepare_dataframe_for_plot(
        df, [f"concentration[{s}]" for s in bqc_samples],
    )
    flagged = QualityCheckService.high_cov_lipids(prepared, threshold)
    return prepared.set_index("LipidMolec").loc[flagged, "cov"]


def load_three_mixed() -> pd.DataFrame:
    """The canonical dataset plus KO2 (s7-s9), a copy of KO with two
    lipids 4% higher: PE 16:0_18:1 and SM d18:1_18:0 differ across the
    three groups at p = 0.044 and 0.026 (Alexander-Govern), so a
    correction across lipids, or another post-hoc test, changes their
    brackets. (THREE_GROUPS halves every lipid: every choice gives ****.)"""
    df = load_canonical()
    for new, ko in zip(("s7", "s8", "s9"), KO_SAMPLES):
        df[f"concentration[{new}]"] = df[f"concentration[{ko}]"]
    moved = df["LipidMolec"].isin(["PE 16:0_18:1", "SM d18:1_18:0"])
    ko2 = [f"concentration[s{i}]" for i in (7, 8, 9)]
    df.loc[moved, ko2] = df.loc[moved, ko2] * 1.04
    return df


def load_excluded_sample() -> pd.DataFrame:
    """The canonical dataset after Quality Check removed KO's s5: the
    survivors are renumbered, so KO is s4 and s5 (s6's values)."""
    df = load_canonical().drop(columns="concentration[s5]")
    return df.rename(columns={"concentration[s6]": "concentration[s5]"})


def load_single_ko() -> pd.DataFrame:
    """The canonical dataset with one KO sample left (s4): no test between
    WT and KO is possible."""
    return load_canonical().drop(columns=["concentration[s5]", "concentration[s6]"])


# Species planted off their class's retention time trend in load_rt_trend,
# and by how many minutes.
RT_OFF_TREND = {"PC 34:2": 3.0, "PC 38:4": 1.0, "PE 36:2": 0.4}


def load_rt_trend() -> pd.DataFrame:
    """30 PC and 20 PE species whose retention times follow their class's
    trend (0.6 min per carbon, -0.9 per double bond, PE a minute earlier,
    noise 0.05 min), except RT_OFF_TREND, which elute late by 3, 1 and 0.4
    min. WT s1-s3, KO s4-s6, as concentrations."""
    rng = np.random.default_rng(0)
    rows = []
    for cls, carbons, offset in (("PC", range(30, 42, 2), 0.0), ("PE", range(32, 40, 2), -1.0)):
        for c in carbons:
            for d in range(5):
                rows.append((f"{cls} {c}:{d}", cls, 0.6 * c - 0.9 * d + offset))
    df = pd.DataFrame(rows, columns=["LipidMolec", "ClassKey", "BaseRt"])
    df["BaseRt"] += rng.normal(0, 0.05, len(df))
    df["BaseRt"] += df["LipidMolec"].map(RT_OFF_TREND).fillna(0.0)
    df["CalcMass"] = rng.uniform(600, 900, len(df))
    for i in range(1, 7):
        df[f"concentration[s{i}]"] = rng.uniform(500, 5000, len(df))
    return df


# ---- Uploads for Transform to Generic, built from the canonical values ---

_SAMPLE_NAMES = ["WT1", "WT2", "WT3", "KO1", "KO2", "KO3"]


def _canonical_values() -> pd.DataFrame:
    """Lipid names, then the six samples as WT1..KO3, in counts."""
    df = load_canonical()
    values = df[_conc_cols(df)] * 1000.0
    values.columns = _SAMPLE_NAMES
    return pd.concat([df[["LipidMolec"]], values], axis=1)


def load_area_height() -> pd.DataFrame:
    """An export with an area and a height for every sample: Lipid, RT,
    then Area[WT1]..Area[KO3], then Height[WT1]..Height[KO3]."""
    v = _canonical_values()
    out = pd.DataFrame({"Lipid": v["LipidMolec"],
                        "RT": np.linspace(2.0, 20.0, len(v)).round(2)})
    for name in _SAMPLE_NAMES:
        out[f"Area[{name}]"] = v[name]
    for name in _SAMPLE_NAMES:
        out[f"Height[{name}]"] = (v[name] * 0.12).round(1)
    return out


def load_transposed() -> pd.DataFrame:
    """Samples as rows: Sample, Group, then one column per lipid."""
    v = _canonical_values().set_index("LipidMolec").T
    v.insert(0, "Group", ["WT"] * 3 + ["KO"] * 3)
    return v.rename_axis(columns=None).reset_index(names="Sample")


# Cells of load_text_numbers left as 'N/A': (lipid row, sample).
TEXT_NA = ((2, "WT1"), (7, "KO2"), (11, "WT3"), (19, "KO1"), (23, "WT2"))


def load_text_numbers() -> pd.DataFrame:
    """Values saved as text, as some spreadsheets export them: thousands
    separators ('100,000.5') and 'N/A' for a non-detect. Name, Class,
    then the six samples."""
    v = _canonical_values()
    out = pd.DataFrame({"Name": v["LipidMolec"],
                        "Class": load_canonical()["ClassKey"]})
    for name in _SAMPLE_NAMES:
        out[name] = [f"{x + 0.5:,.1f}" for x in v[name]]
    for row, name in TEXT_NA:
        out.loc[row, name] = "N/A"
    return out


def text_numbers_values(df: pd.DataFrame) -> pd.DataFrame:
    """load_text_numbers as Generic: the numbers, N/A as missing."""
    samples = df[_SAMPLE_NAMES].replace("N/A", np.nan).apply(
        lambda col: pd.to_numeric(col.str.replace(",", ""))
    )
    return pd.concat([df[["Name"]], samples], axis=1)


def load_duplicate_adducts() -> pd.DataFrame:
    """Four lipids listed twice, once per adduct: Lipid, Adduct, then the
    six samples. The [M+HCOO]- row is a tenth of the [M+H]+ row, except
    for PC 18:0_18:1, whose [M+HCOO]- row is 1.5 times it."""
    v = _canonical_values().rename(columns={"LipidMolec": "Lipid"})
    v.insert(1, "Adduct", "[M+H]+")
    again = v[v["Lipid"].isin([
        "PC 16:0_18:1", "PC 18:0_18:1", "PE 18:0_20:4", "SM d18:1_16:0",
    ])].copy()
    again["Adduct"] = "[M+HCOO]-"
    factor = np.where(again["Lipid"] == "PC 18:0_18:1", 1.5, 0.1)
    again[_SAMPLE_NAMES] = again[_SAMPLE_NAMES].mul(factor, axis=0)
    return pd.concat([v, again], ignore_index=True)


def largest_row_per_lipid(df: pd.DataFrame) -> pd.DataFrame:
    """load_duplicate_adducts as Generic, keeping each lipid's row with the
    largest total over the samples."""
    total = df[_SAMPLE_NAMES].sum(axis=1)
    keep = total.groupby(df["Lipid"]).idxmax()
    return df.loc[keep.sort_values(), ["Lipid"] + _SAMPLE_NAMES].reset_index(drop=True)


def load_long_plain() -> pd.DataFrame:
    """One row per lipid and sample, with other names than Skyline's:
    SampleID, Group, Compound, Adduct, Intensity, sample by sample
    (KO1..KO3, then WT1..WT3)."""
    v = _canonical_values().set_index("LipidMolec")
    rows = [
        {"SampleID": sample, "Group": sample[:2], "Compound": lipid,
         "Adduct": "[M+H]+", "Intensity": v.loc[lipid, sample]}
        for sample in ["KO1", "KO2", "KO3", "WT1", "WT2", "WT3"]
        for lipid in v.index
    ]
    return pd.DataFrame(rows)


def load_technical_replicates() -> pd.DataFrame:
    """Each sample injected twice: Lipid, then WT1_a, WT1_b, ..., KO3_b.
    The b injection is the a one times 0.9 to 1.1 (fixed per cell)."""
    v = _canonical_values()
    factors = np.random.default_rng(20261209).uniform(0.9, 1.1, size=(len(v), 6))
    out = pd.DataFrame({"Lipid": v["LipidMolec"]})
    for k, name in enumerate(_SAMPLE_NAMES):
        out[f"{name}_a"] = v[name]
        out[f"{name}_b"] = (v[name] * factors[:, k]).round(1)
    return out


def top_n_by_mean_without_bqc(df: pd.DataFrame, n: int = 5) -> pd.Series:
    """The n most abundant lipids by mean over the biological samples."""
    cols = [c for c in _conc_cols(df) if c not in BQC_COLUMNS]
    means = df.set_index("LipidMolec")[cols].mean(axis=1)
    return means.sort_values(ascending=False, kind="stable").head(n)


# ── Descriptive / aggregation (independent pandas) ─────────────────────────

def n_species(df: pd.DataFrame) -> int:
    return len(df)


def n_classes(df: pd.DataFrame) -> int:
    return int(df["ClassKey"].nunique())


def grand_total(df: pd.DataFrame) -> float:
    return float(df[_conc_cols(df)].values.sum())


def total_per_lipid(df: pd.DataFrame) -> pd.Series:
    """Total concentration per lipid across all samples."""
    return df.set_index("LipidMolec")[_conc_cols(df)].sum(axis=1)


def top_n_by_abundance(df: pd.DataFrame, n: int = 5) -> pd.Series:
    """The n most abundant lipids by summed concentration (stable order)."""
    return total_per_lipid(df).sort_values(ascending=False, kind="stable").head(n)


def per_class_totals(df: pd.DataFrame) -> pd.Series:
    """Total concentration per lipid class across all samples (descending)."""
    return (
        df.groupby("ClassKey")[_conc_cols(df)]
        .sum()
        .sum(axis=1)
        .sort_values(ascending=False, kind="stable")
    )


def class_fold_change(df: pd.DataFrame, control: List[str], experimental: List[str]) -> pd.Series:
    """Per class: the mean of the experimental samples' class totals over
    the control's, as a plain ratio (the volcano's fold change, S5.4, at
    class level; no zeros in the canonical class totals)."""
    totals = df.groupby("ClassKey")[_conc_cols(df)].sum()

    def mean_of(samples):
        return totals[[f"concentration[{s}]" for s in samples]].mean(axis=1)

    return mean_of(experimental) / mean_of(control)


# ── Statistical (app's documented method — the oracle) ─────────────────────

def species_stats(
    df: pd.DataFrame,
    control: Optional[List[str]] = None,
    ko: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Per-lipid statistics via the app's own species-level test engine.

    Returns a frame indexed by lipid with columns:
    ``log2fc`` (log2 fold change, KO / control), ``p_value``, ``adj_p``
    (equal to ``p_value``: the Volcano default applies no correction), and
    ``significant`` (adj_p <= alpha).
    """
    control = control or CONTROL_SAMPLES
    ko = ko or KO_SAMPLES
    cfg = StatisticalTestConfig.create_manual(
        test_type='parametric',
        correction_method='uncorrected',
        posthoc_correction='uncorrected',
    )
    summary = StatisticalTestingService.run_species_level_tests(df, control, ko, cfg)
    rows = [
        (lipid, r.effect_size, r.p_value, r.adjusted_p_value, r.significant)
        for lipid, r in summary.results.items()
    ]
    return pd.DataFrame(
        rows, columns=["lipid", "log2fc", "p_value", "adj_p", "significant"]
    ).set_index("lipid")


def significant_lipids(df: pd.DataFrame) -> pd.DataFrame:
    """Lipids passing the significance threshold, most significant first."""
    stats = species_stats(df)
    return stats[stats.significant].sort_values("adj_p", kind="stable")


def top_n_by_significance(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """The n lipids with the smallest adjusted p-value (stable order)."""
    return species_stats(df).sort_values("adj_p", kind="stable").head(n)


def load_pg_correlation() -> pd.DataFrame:
    """872 species x 21 samples, the size of the 2026-10-27 dataset that
    timed out: 30 PG species follow one profile across the samples, 100 TG
    species follow its mirror image, the rest are independent noise."""
    rng = np.random.default_rng(20261027)
    n_samples = 21
    profile = rng.normal(size=n_samples)
    rows = []

    def add(name, cls, values):
        rows.append([name, cls, *np.round(values, 3)])

    for i in range(30):
        add(f"PG {30 + i}:1", "PG",
            1000 + 300 * profile + rng.normal(scale=60, size=n_samples))
    for i in range(100):
        add(f"TG {40 + i}:2", "TG",
            2000 - 300 * profile + rng.normal(scale=60, size=n_samples))
    for i in range(742):
        add(f"PC {i}:0", "PC", 1500 + rng.normal(scale=300, size=n_samples))
    columns = ["LipidMolec", "ClassKey"] + [
        f"concentration[s{k}]" for k in range(1, n_samples + 1)
    ]
    return pd.DataFrame(rows, columns=columns)


def pg_partner_pairs(df: pd.DataFrame, below: float) -> int:
    """Pairs of a PG and a non-PG species whose Pearson r across all
    samples (raw values) is at most ``below``."""
    values = df[_conc_cols(df)].to_numpy(float)
    r = np.corrcoef(values)
    pg = (df["ClassKey"] == "PG").to_numpy()
    return int((r[np.ix_(pg, ~pg)] <= below).sum())
