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
