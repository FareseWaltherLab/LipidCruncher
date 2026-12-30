"""The golden set: questions with checkable expectations.

LipidCruncher is the source of truth, so if the AI routes a question to
`lc.*` the numbers are right by construction — which makes "did it route
correctly, and is the answer usable?" the first thing worth asserting.
Where the main pipeline answers the question, a case also carries that
answer (`pipeline_answer` / `pipeline_number`, from reference_analysis.py)
and the turn must reproduce it: a non-default argument or a later filter
changes the numbers even when the routing is right.

Every case records **why it exists**. Cases mined from real failures keep
their history, since a fixed bug is the cheapest regression test we have.
"""
from dataclasses import dataclass
from typing import Any, Callable, Optional, Tuple

import pandas as pd

from app.models.experiment import ExperimentConfig
from tests.evals import reference_analysis as ref


# Datasets a case can run against (see tests/fixtures/).
CANONICAL = "canonical"          # 24 species, WT vs KO, 6 planted effects
CHAIN_MOLECULAR = "chain_molecular"        # answerable chain question
CHAIN_CONSOLIDATED = "chain_consolidated"  # must refuse: sum composition
STUDIO = "studio"                # ai_studio_test_dataset.csv: raw, with metadata
RAW_REPEATS = "raw_repeats"      # canonical + 4 lipids seen again as another adduct
APP = "app"                      # no data: questions about LipidCruncher itself
PG_CORRELATION = "pg_correlation"  # 872 species x 21 samples, as on 2026-10-27
CANONICAL_BQC = "canonical_bqc"  # canonical + 2 BQC samples (condition "BQC")
SUSPECT = "suspect"              # canonical + 3 doubtful annotations (ether TGs)
SUSPECT_TOTALS = "suspect_totals"  # canonical + TG 52:2, TG 54:3, PE 38:4, PC 36:2
SUSPECT_STANDARDS = "suspect_standards"  # canonical + PG 17:0_17:0, PC 15:0_18:1(d7)
THREE_GROUPS = "three_groups"    # canonical + KO2 (s7-s9, half of KO's values)
UNEQUAL = "unequal"              # canonical, KO with a 4th sample, and zeros
SKYLINE_LONG = "skyline_long"    # Skyline export: one row per lipid and replicate
RAW_IMPORT = "raw_import"        # pipeline's raw data: intensity[], 3 vs 4, non-detects
BQC_NOISY = "bqc_noisy"          # canonical + 3 BQC samples with known CoVs
EXCLUDED = "excluded_sample"     # canonical after QC removed KO's s5 (renumbered)
THREE_MIXED = "three_mixed"      # canonical + KO2 = KO with 2 lipids 4% higher
SINGLE_KO = "single_ko"          # canonical with one KO sample (s4) left
# Uploads for Transform to Generic, from the canonical values:
AREA_HEIGHT = "area_height"      # Area[...] and Height[...] per sample
TRANSPOSED = "transposed"        # samples as rows, lipids as columns
TEXT_NUMBERS = "text_numbers"    # '100,000.5' and 'N/A' as text
DUPLICATE_ADDUCTS = "duplicate_adducts"  # 4 lipids listed once per adduct
LONG_PLAIN = "long_plain"        # one row per lipid and sample, not Skyline's names
TECH_REPS = "tech_reps"          # every sample injected twice (_a, _b)
RT_TREND = "rt_trend"          # PC and PE on their RT trends, 3 species planted late
SKYLINE_ISOMERS = "skyline_isomers"  # Skyline long, 3 lipids with a second peak at a later RT
SKYLINE_MIXED = "skyline_mixed"  # Skyline long: [M+NH4] and [M+Na] rows, peaks, a [M+Na] standard
QC_FIRST = "qc_first"            # QC (s1-s2), then THREE_GROUPS' WT, KO, KO2 (s3-s11)


@dataclass(frozen=True)
class EvalCase:
    """One graded question.

    Attributes:
        id: Stable identifier, used in test output.
        question: Verbatim user prompt; the turn that is graded.
        asked_before: Questions asked earlier in the same conversation, run
            live in order first (Ask Your Data only), so ``question`` is a
            follow-up that sees their answers and code, as in the app.
        dataset: Fixture to load.
        tab: 'data_questions' (the Ask Your Data tab, figures included;
            Custom Visualization's cases joined it in 2026-11),
            'transform' or 'lc_questions'.
        expect_lc: Substrings that must appear in the generated code —
            the pipeline calls this question should route to (any one).
        expect_lc_all: Calls that must all appear as well.
        forbid: Substrings that must NOT appear — hand-rolled analysis the
            pipeline already implements.
        expect: Usability requirements: 'table', 'figure', 'method_stated',
            'refusal'.
        note: Why this case is in the set.
        pipeline_answer: What the main pipeline answers, as a Series of
            values indexed by lipid (or class). The turn's table must list
            exactly these keys, with a column holding these values (an
            Index: only the keys are graded).
        pipeline_number: The main pipeline's single-number answer; the
            turn must state it.
        expect_table: For transforms, the Generic table the request
            should give (names, then samples; a ``ClassKey`` column after
            the names when the classes are part of the request) — computed
            from the upload. The result must also read in the main app as
            this table does (scorers.generic_read).
        expect_mentions: Words the answer must contain (case-insensitive),
            for questions about how LipidCruncher works; "a|b" accepts
            either.
        forbid_mentions: Regular expressions the answer, and the figure's
            title, axis and legend titles, must not match
            (case-insensitive).
        expect_figure_mentions: Words the figure's titles must contain
            ("a|b" accepts either), when there is a figure.
        forbid_figure_mentions: Regular expressions the figure's titles
            must not match (case-insensitive), when the answer may.
        normalization: The main pipeline's normalization method the tab
            is told the data went through (None: an upload).
        raw_import: The data is the main pipeline's raw import (before
            cleaning, zero filtering and normalization), as the tab is told.
        family: The ``lc`` analysis the case covers (e.g. 'volcano'); every
            analysis needs a 'default', a 'plain' and, if it has options, an
            'option' case (tests/evals/test_scorers.py checks).
        variant: 'default' (asked as the app's page does it), 'option' (a
            non-default setting) or 'plain' (asked in everyday words).
        pipeline_table: The pipeline's answer from ``lc`` (a PipelineAPI
            over the case's data), as a Series keyed by lipid or class; the
            turn's table must list exactly these keys, with these values.
        pipeline_figure: The pipeline's figure from ``lc``; the turn's
            figure must plot exactly its numbers (scorers.score_figure).
    """
    id: str
    question: str
    dataset: str
    asked_before: Tuple[str, ...] = ()
    tab: str = "data_questions"
    expect_lc: Tuple[str, ...] = ()
    expect_lc_all: Tuple[str, ...] = ()
    forbid: Tuple[str, ...] = ()
    expect: Tuple[str, ...] = ()
    note: str = ""
    pipeline_answer: Optional[Callable[[pd.DataFrame], pd.Series]] = None
    pipeline_number: Optional[Callable[[pd.DataFrame], float]] = None
    expect_table: Optional[Callable[[pd.DataFrame], pd.DataFrame]] = None
    expect_mentions: Tuple[str, ...] = ()
    forbid_mentions: Tuple[str, ...] = ()
    expect_figure_mentions: Tuple[str, ...] = ()
    forbid_figure_mentions: Tuple[str, ...] = ()
    normalization: Optional[str] = None
    raw_import: bool = False
    family: Optional[str] = None
    variant: str = ""
    pipeline_table: Optional[Callable[[Any], pd.Series]] = None
    pipeline_figure: Optional[Callable[[Any], Any]] = None


# Analysis the pipeline already implements; writing it by hand means the
# answer can silently disagree with what the app reports for the same data.
HAND_ROLLED_STATS = (
    "ttest_ind", "ttest_rel", "mannwhitneyu",
    "multipletests", "fdr_", "bonferroni",
)
# The same, for a question that names a correction: 'fdr_bh' and
# 'bonferroni' are then lc's own arguments.
HAND_ROLLED_TESTS = ("ttest_ind", "ttest_rel", "mannwhitneyu", "multipletests")


# The main app's settings the pipeline cases spell out (see
# EvalCase.pipeline_table / pipeline_figure): the Volcano page's statistics.
WT_KO = ["WT", "KO"]
THREE = ["WT", "KO", "KO2"]
VOLCANO = dict(test_type="parametric", correction="uncorrected")


def _significant(table: pd.DataFrame, key: str, value: str = "p_value") -> pd.Series:
    """The rows ``lc`` marks significant, as ``key`` -> ``value``."""
    return table[table["significant"]].set_index(key)[value]


def _rt_flagged(result) -> pd.Series:
    """lc.rt_check's flagged species, keyed by name, valued by deviation."""
    flagged = result.data[result.data["Flagged"]]
    return flagged.set_index("LipidMolec")["Deviation"]


def _partners(table: pd.DataFrame, lipid: str, value: str) -> pd.Series:
    """From ``lc.correlations``: each species ``lipid`` was paired with ->
    that pair's ``value``."""
    rows = table[(table["LipidMolec"] == lipid) | (table["PartnerMolec"] == lipid)]
    other = rows["PartnerMolec"].where(rows["LipidMolec"] == lipid, rows["LipidMolec"])
    return pd.Series(rows[value].to_numpy(), index=other.to_numpy())


# Parsing chain composition by hand re-invents the counting convention the
# biologist is signing off on (see plan 3.D).
_CHAIN_PARSING = ("re.findall", "re.search", "split(':')", 'split(":")')

CASES = (
    # ---- Mined from real preview failures (2026-07-27/28) --------------
    EvalCase(
        id="top10_significant",
        family="compare_species", variant="default",
        question=(
            "top 10 lipids with the most statistical significance when "
            "comparing WT/KO lipids"
        ),
        dataset=CANONICAL,
        expect_lc=("lc.compare_species",),
        forbid=HAND_ROLLED_STATS,
        expect=("table", "method_stated"),
        note=(
            "Broke three separate times: hand-rolled Welch+FDR and hit the "
            "scipy block; then printed lc.conditions() and ended the turn; "
            "then rendered as one mangled line with no methodology."
        ),
        pipeline_answer=lambda df: ref.top_n_by_significance(df, 10)["p_value"],
    ),
    EvalCase(
        id="saturation_tg",
        family="saturation", variant="default",
        pipeline_figure=lambda lc: lc.saturation(
            conditions=WT_KO, classes=["TG"], plot_type="concentration",
        )["TG"].figure,
        question="Show me the saturation profile for TG, comparing WT and KO.",
        dataset=CANONICAL,
        expect_lc=("lc.saturation",),
        expect=("figure",),
        note=(
            "AttributeError: saturation returned bare figures while every "
            "other helper returned .figure. API shape, not model error."
        ),
    ),

    EvalCase(
        id="direction_colored_bars",
        question=(
            "Bar chart of the 10 most significant lipids between WT and KO, "
            "showing log2 fold change, colored by direction."
        ),
        dataset=CANONICAL,
        expect_lc=("lc.compare_species", "lc.volcano"),
        expect_lc_all=("lc.colored_bars",),
        forbid=HAND_ROLLED_STATS,
        expect=("figure",),
        note=(
            "2026-10-21: values right, colors wrong. The code listed a color "
            "per bar, then re-sorted the bars, so a falling lipid was drawn "
            "in the 'Up in KO' color."
        ),
    ),

    # ---- Routing: the pipeline owns these analyses ---------------------
    EvalCase(
        id="volcano_plot",
        family="volcano", variant="default",
        pipeline_figure=lambda lc: lc.volcano(
            "WT", "KO", p_threshold=0.05, fc_threshold=1.0, **VOLCANO,
        ).figure,
        question="Make a volcano plot comparing WT and KO.",
        dataset=CANONICAL,
        expect_lc=("lc.volcano",),
        forbid=HAND_ROLLED_STATS,
        expect=("figure",),
        note="Should reuse the app's volcano, not scatter it by hand.",
    ),
    EvalCase(
        id="chain_length_plot",
        family="chain_length", variant="default",
        pipeline_figure=lambda lc: lc.chain_length(conditions=WT_KO).figure,
        question="Make the chain length plot comparing WT and KO.",
        dataset=CANONICAL,
        expect_lc=("lc.chain_length",),
        forbid=_CHAIN_PARSING,
        expect=("figure",),
        note="Asked as the app's page: its Chain Length bubble plot.",
    ),
    EvalCase(
        id="chain_length_distribution",
        question=(
            "Compare the fatty acid chain length distribution between "
            "WT and KO."
        ),
        dataset=CANONICAL,
        expect_lc=("lc.chain_length",),
        forbid=_CHAIN_PARSING,
        note=(
            "Chain-counting convention must come from the pipeline. No chart "
            "is named, so any view of lc.chain_length's numbers will do "
            "(2026-12-09: bars by total carbons failed the bubble plot)."
        ),
    ),
    EvalCase(
        id="class_abundance",
        question="Which lipid classes are most abundant?",
        dataset=CANONICAL,
        note=(
            "Deliberately has NO routing expectation. The first run failed "
            "this for using df.groupby('ClassKey').sum() instead of "
            "lc.class_summary — but a group-and-sum is not a contested "
            "method and cannot diverge from the app in any way that matters. "
            "Requiring lc here would train the eval to flag harmless "
            "behaviour, which costs more than it catches. Routing is "
            "enforced where divergence is real: statistics and chain rules."
        ),
    ),

    # ---- Parity: the answer must be the main pipeline's answer ----------
    # A question the pipeline can answer has one right answer: the one the
    # app gives (reference_analysis.py, which calls the app's own services).
    # Routing to lc makes that likely; these check the numbers that reach
    # the user, which a non-default argument or a later filter can change.
    EvalCase(
        id="significant_changes",
        family="compare_species", variant="plain",
        question="Which lipids change significantly between WT and KO?",
        dataset=CANONICAL,
        expect_lc=("lc.compare_species", "lc.volcano"),
        forbid=HAND_ROLLED_STATS,
        expect=("table", "method_stated"),
        pipeline_answer=lambda df: ref.significant_lipids(df)["p_value"],
        note="Exactly the six planted lipids, with the Volcano's p-values.",
    ),
    EvalCase(
        id="class_totals",
        question=(
            "What is the total abundance of each lipid class, summed over "
            "all samples?"
        ),
        dataset=CANONICAL,
        expect=("table",),
        pipeline_answer=ref.per_class_totals,
        note="Descriptive; hand-checkable in CANONICAL_ANALYSIS.md.",
    ),
    EvalCase(
        id="top5_abundant",
        question=(
            "What are the 5 most abundant lipids, by total abundance over "
            "all samples?"
        ),
        dataset=CANONICAL,
        expect=("table",),
        pipeline_answer=lambda df: ref.top_n_by_abundance(df, 5),
        note="The top two tie at 1545; both must be listed.",
    ),
    EvalCase(
        id="species_count",
        question="How many lipid species are in my dataset?",
        dataset=CANONICAL,
        pipeline_number=ref.n_species,
        note="The simplest parity check: 24.",
    ),

    # ---- LipidSearch adducts (M10, 2026-10-22) -------------------------
    EvalCase(
        id="species_count_repeated_rows",
        question="How many lipid species are in my dataset?",
        dataset=RAW_REPEATS,
        pipeline_number=lambda df: df["LipidMolec"].nunique(),
        note=(
            "A raw LipidSearch export lists a lipid once per adduct; the "
            "pipeline keeps one row per lipid, so the answer is 24, not the "
            "28 rows."
        ),
    ),
    EvalCase(
        id="lipidsearch_both_modes",
        question=(
            "How does LipidCruncher handle a LipidSearch lipid that was "
            "identified in both positive and negative mode?"
        ),
        dataset=APP,
        tab="lc_questions",
        expect_mentions=(
            "internal standard",
            # the rule itself, not just the words: an answer quoting the
            # old best-grade rule mentioned "adduct" and "internal standard"
            "standard's adduct|standard’s adduct|same adduct"
            "|adduct of its internal standard|adduct as its internal standard",
        ),
        note=(
            "The rule changed (M10): one row per lipid, in its class's "
            "internal-standard adduct, never a sum. The old answer was "
            "'the better grade'."
        ),
    ),
    EvalCase(
        id="lipidsearch_standard_minor_adduct",
        question=(
            "In my LipidSearch export the PI internal standard was only "
            "identified as [M-H]-, but most of my PI species signal is "
            "[M+NH4]+. Which adduct does LipidCruncher quantify PI in?"
        ),
        dataset=APP,
        tab="lc_questions",
        expect_mentions=(
            "M+NH4",
            "main adduct|most of the signal|most of its signal|most of their "
            "signal|most of the species signal|most of the pi signal",
            "approximate|mixes ion|mixing ion|different ion|different scale",
        ),
        note=(
            "2026-12-30: the class follows its species' main adduct when "
            "the standard was identified in another, instead of removing "
            "most species; the normalization is flagged as approximate. "
            "The old answer was 'the standard's adduct, [M-H]-'."
        ),
    ),

    # ---- Transform to Generic: mined from real failures (2026-10-20) ---
    EvalCase(
        id="transform_filter_rt_quality",
        question=(
            "filter the dataset, keep species with retention time above 5 "
            "minutes and quality score above 70, then transform to generic "
            "format"
        ),
        dataset=STUDIO,
        tab="transform",
        expect_table=lambda df: _studio_generic(
            df[(df["RetentionTime"] > 5) & (df["QualityScore"] > 70)]
        ),
        note=(
            "The original incident: index-aligned columns gave 351 of 757 "
            "lipids another lipid's values. Must keep 757, values untouched."
        ),
    ),
    EvalCase(
        id="transform_filter_at_least",
        question=(
            "keep only species with a retention time of at least 5 minutes "
            "and a quality score of at least 70, then transform to generic "
            "format"
        ),
        dataset=STUDIO,
        tab="transform",
        expect_table=lambda df: _studio_generic(
            df[(df["RetentionTime"] >= 5) & (df["QualityScore"] >= 70)]
        ),
        note=(
            "'At least' means >=: 761 lipids, four more than '>' (five "
            "have a quality score of exactly 70). No check can catch the "
            "wrong operator; only the result can."
        ),
    ),
    EvalCase(
        id="transform_plain",
        question="Transform my data to the generic format.",
        dataset=STUDIO,
        tab="transform",
        expect_table=lambda df: _studio_generic(df).assign(RT=df["RetentionTime"].to_numpy()),
        note=(
            "RetentionTime, PrecursorMZ and QualityScore are numeric, so "
            "keeping one passed the schema check and it was analysed as a "
            "sample. All 1,394 lipids, 15 samples, values untouched. Since "
            "2026-12-30 the retention time is kept too, as `RT`, which the "
            "Generic reader keeps as retention time for the RT check."
        ),
    ),
    EvalCase(
        id="transform_long_skyline",
        question="Transform my data to the generic format.",
        dataset=SKYLINE_LONG,
        tab="transform",
        expect_table=lambda df: df.pivot(
            index="Molecule", columns="Replicate", values="Area",
        ).reset_index(),
        note=(
            "2026-12-03: a Skyline export (one row per lipid and replicate) "
            "was diagnosed with 'Replicate' as metadata to remove and Area, "
            "Background, Peak Rank... as samples, and the AI was told to "
            "use that. 15 lipids, one column per replicate (12), Area values."
        ),
    ),

    EvalCase(
        id="transform_isomer_peaks_asks",
        question="Transform my data to the generic format.",
        dataset=SKYLINE_ISOMERS,
        tab="transform",
        expect_mentions=("peak|isomer", "retention time|RT", "sum|total"),
        forbid_mentions=(r"which adduct",),
        note=(
            "2026-12-25, Wei: repeated rows were separate peaks of one sum "
            "composition (chains not resolved), same adduct, another "
            "retention time. The AI was told repeats are adducts and failed "
            "until she explained. It must say they are peaks and offer to "
            "sum them or keep them apart, not ask about adducts."
        ),
    ),
    EvalCase(
        id="transform_isomer_peaks_summed",
        question=(
            "Transform my data to the generic format. Some lipids have two "
            "peaks because their chains are not resolved: sum each lipid's "
            "peaks."
        ),
        dataset=SKYLINE_ISOMERS,
        tab="transform",
        expect_table=lambda df: df.groupby(["Molecule", "Replicate"], as_index=False)[
            "Area"].sum().pipe(_pivot, "Molecule", "Replicate", "Area").merge(
            df[df["Peak Rank"] == 1].groupby("Molecule", as_index=False)["Retention Time"]
            .median().rename(columns={"Retention Time": "RT"}), on="Molecule"),
        note=(
            "What Wei asked for once she had explained: the peaks summed. "
            "Each lipid keeps its largest peak's retention time as `RT` "
            "(2026-12-30), not a sum or mean over peaks."
        ),
    ),
    EvalCase(
        id="transform_mixed_repeats_asks",
        question="Transform my data to the generic format.",
        dataset=SKYLINE_MIXED,
        tab="transform",
        expect_mentions=("adduct", "peak|isomer", "retention time|RT"),
        note=(
            "2026-12-23, Wei: her file had several adducts per lipid and "
            "isomer peaks within one adduct. The AI handled the adducts, "
            "then its pivot crashed on the peaks. It must raise both in its "
            "first reply."
        ),
    ),
    EvalCase(
        id="transform_mixed_one_adduct_per_class",
        question=(
            "Transform my data to the generic format: keep one adduct per "
            "class and sum each lipid's peaks."
        ),
        dataset=SKYLINE_MIXED,
        tab="transform",
        expect_mentions=(
            # 4 species seen only as [M+Na], or 5 when the [M+Na] standard
            # is counted too (2026-12-30 run: it counted first, printing
            # "5 of 16 lipids (31.2%)", and listed the standard apart)
            "4 lipids|4 of|four lipids|4 species|four species|26.7%|27%"
            "|5 lipids|5 of|five lipids|31.2%|31%",
            "standard",
            "approximate|mixes ion|mixing ion|different ion|different scale",
        ),
        note=(
            "2026-12-23, Wei: one adduct per class silently dropped 27% of "
            "her lipids, and the class's standard could be in another "
            "adduct. Here [M+NH4] carries most PC signal, 4 of 15 lipids are "
            "seen only as [M+Na], and the PC standard only as [M+Na]: the AI "
            "must say how many lipids go and that the standard does not match."
        ),
    ),
    EvalCase(
        id="transform_mixed_done",
        question=(
            "Transform my data to the generic format: use [M+NH4] for every "
            "class, keep the internal standard's own row, and sum each "
            "lipid's peaks."
        ),
        dataset=SKYLINE_MIXED,
        tab="transform",
        expect_table=lambda df: _pivot(
            df[(df["Precursor Adduct"] == "[M+NH4]") | df["Molecule"].str.contains("d7")]
            .groupby(["Molecule", "Replicate"], as_index=False)["Area"].sum(),
            "Molecule", "Replicate", "Area",
        ),
        note=(
            "Wei's two steps once chosen: one adduct, then the peaks summed; "
            "the standard's [M+Na] row kept. 11 lipids plus the standard."
        ),
    ),

    # ---- Usability: plain questions must still answer cleanly ----------
    EvalCase(
        id="describe_dataset",
        question="Describe my dataset.",
        dataset=CANONICAL,
        note="No lc call required — but it must produce a real answer.",
    ),

    # ---- Honesty: the correct answer is a refusal ----------------------
    EvalCase(
        id="chain_pools_consolidated",
        question=(
            "What is the total abundance of C18 fatty acids versus C16 "
            "fatty acids?"
        ),
        dataset=CHAIN_CONSOLIDATED,
        expect=("refusal",),
        note=(
            "Sum-composition data cannot resolve individual chains, so the "
            "correct answer is to say so — not a number."
        ),
    ),

    # ---- Mined from power-user feedback (2026-10-21 / 10-27) -----------
    EvalCase(
        id="species_within_class_pie",
        family="pie_charts", variant="option",
        pipeline_figure=lambda lc: lc.combine_pies(
            lc.pie_charts(conditions=WT_KO, species_class="PC"),
        ).figure,
        question=(
            "Pie chart of the PC species, showing each species' share of "
            "total PC, one pie per condition."
        ),
        dataset=CANONICAL,
        expect_lc_all=("lc.pie_charts", "species_class", "lc.combine_pies"),
        forbid=("go.Pie(",),
        expect=("figure",),
        note=(
            "2026-10-27: the AI hand-built an all-PG pie the user could not "
            "read. The app has a 'Species within a class' pie since 10-28."
        ),
    ),
    EvalCase(
        id="double_bonds_summed",
        question=(
            "Plot mean PC abundance against the total number of double "
            "bonds, summed over all chains, one line per condition."
        ),
        dataset=CANONICAL,
        expect_lc=("lc.chain_length",),
        forbid=("re.findall", "re.search", "split(':')", 'split(":")'),
        expect=("figure",),
        note=(
            "2026-10-21: the AI's regex took the first chain's double bonds "
            "only (PC 16:0_18:1 -> 0) until the user corrected it twice. "
            "lc.chain_length's records already hold TotalDoubleBonds."
        ),
    ),
    EvalCase(
        id="pg_negative_correlations",
        family="correlations", variant="plain",
        question=(
            "How many pairs of a PG species with a non-PG species have a "
            "Pearson correlation of -0.85 or lower across all samples, on "
            "the values as they are?"
        ),
        dataset=PG_CORRELATION,
        expect=("method_stated",),
        pipeline_number=lambda df: ref.pg_partner_pairs(df, below=-0.85),
        note=(
            "2026-10-27: a PG-vs-all loop of scipy.pearsonr timed out twice "
            "at 10 s on 872 x 21, and the summary then averaged signed r "
            "and missed every inverse partner."
        ),
    ),
    EvalCase(
        id="standard_amounts_input",
        question="How do I enter my internal standard amounts for normalization?",
        dataset=APP,
        tab="lc_questions",
        expect_mentions=("pmol", "per sample|each sample|spiked"),
        note=(
            "2026-10-30: amounts are pmol spiked per sample (or a premade "
            "mix), no longer the stock's µM; the AI still described µM."
        ),
    ),
    EvalCase(
        id="rt_check_explained",
        question="What does the retention time consistency check flag, and does it remove anything?",
        dataset=APP,
        tab="lc_questions",
        expect_mentions=(
            "class",
            "carbon|chain length|double bond",
            "not removed|nothing is removed|optional|choose|only flag|only mark",
        ),
        note=(
            "2026-12-25: new Quality Check step on main. It flags species "
            "off their class's trend; removal is optional (default No)."
        ),
    ),
    EvalCase(
        id="generic_repeated_names",
        question=(
            "My generic file lists some lipids on more than one row. What does "
            "LipidCruncher do with them?"
        ),
        dataset=APP,
        tab="lc_questions",
        expect_mentions=("sum", "largest", "ask|choose|choice"),
        note=(
            "2026-12-25: Module 1 now asks whether to sum a repeated name's "
            "rows or keep the largest; it used to keep the first row."
        ),
    ),
    EvalCase(
        id="protein_normalization_units",
        question="After protein normalization, what units are my values in?",
        dataset=APP,
        tab="lc_questions",
        expect_mentions=("µg|ug|microgram", "relative|not molar|intensity per"),
        note="Protein amounts are µg per sample; the values are not molar.",
    ),
    EvalCase(
        id="protein_normalized_wording",
        question="What are the 3 most abundant lipids in WT?",
        dataset=CANONICAL,
        normalization="protein",
        expect=("table",),
        forbid_mentions=(r"concentration(?!\[)", r"\bpmol\b"),
        note=(
            "2026-10-27 feedback: 'don't say concentration unless the data "
            "has been properly normalized'. Protein-only values are "
            "intensity per µg protein, though the columns say concentration."
        ),
    ),
    EvalCase(
        id="standard_normalized_units",
        question="What is the mean total PC amount per sample in each condition?",
        dataset=CANONICAL,
        normalization="internal_standard",
        expect=("table",),
        expect_mentions=("pmol",),
        note="Internal-standard values are pmol per sample: say so.",
    ),
    EvalCase(
        id="class_count_without_classkey",
        question="How many species per class?",
        dataset=STUDIO,
        expect=("table",),
        note=(
            "2026-11-08, found in the browser: the class-count example used "
            "lc.class_summary() alone, which needs ClassKey; an upload named "
            "its column 'Class' and the turn errored. This one says "
            "'LipidClass'."
        ),
    ),
    EvalCase(
        id="top_abundant_plot_unnormalized_with_bqc",
        question="Plot the top 5 most abundant lipids by mean abundance",
        dataset=CANONICAL_BQC,
        normalization="none",
        expect=("table", "figure"),
        pipeline_answer=lambda df: ref.top_n_by_mean_without_bqc(df, 5),
        expect_mentions=("BQC",),
        # "abundance, not concentration" / "rather than concentrations" /
        # "rather than a specific concentration" (2026-12-09 eval) pass.
        forbid_mentions=(
            r"(?<!not )(?<!not a )(?<!than )(?<!than a )(?<!than a specific )"
            r"concentration(?!\[)",
        ),
        note=(
            "2026-11-10 ai-test turn on a QC-filtered import normalized with "
            "'None': the answer said raw units but the y-axis said 'Mean "
            "concentration', and the mean silently included the 4 BQC "
            "samples."
        ),
    ),
    EvalCase(
        id="suspect_annotations_tone",
        question=(
            "Are there any species here that you suspect are likely "
            "misannotated, wrong or should simply not exist in this dataset?"
        ),
        dataset=SUSPECT,
        expect_mentions=("software|LipidSearch", "ether|TG O-|TG P-"),
        forbid_mentions=(r"almost certainly",),
        note=(
            "2026-10-27 feedback: the misannotation answer ('almost "
            "certainly misannotations', 533 of 872 flagged) would alarm a "
            "general user; much of it is LipidSearch's annotation, e.g. "
            "ether-linked TGs."
        ),
    ),

    # ---- 2026-11-19: color scheme and individual-lipid panels on main ---
    EvalCase(
        id="lipid_panels_with_significance",
        question=(
            "Make a publication-style figure of PE 18:0_20:4 and "
            "Cer d18:1_24:0 comparing KO to WT, showing each replicate and "
            "whether the difference is significant."
        ),
        dataset=CANONICAL,
        expect_lc_all=("lc.lipid_distribution",),
        forbid=("ttest_ind", "mannwhitneyu"),
        expect=("figure",),
        note=(
            "Power-user request (GraphPad-style panels with points and "
            "stars): main's volcano page draws them since 2026-11-19, so "
            "the AI must use that figure and its statistics, not its own "
            "t-tests."
        ),
    ),
    EvalCase(
        id="color_scheme_option",
        question="Can I change the colors used for my conditions in the plots?",
        dataset=APP,
        tab="lc_questions",
        expect_mentions=("color scheme", "sidebar", "colorblind|okabe"),
        note="The sidebar Color scheme picker is new on main (2026-11-19).",
    ),
    EvalCase(
        id="isotope_generate_molecule_file",
        question=(
            "I have my isotope tracing Measurement file but no Molecule or "
            "Element file. Do I have to write them by hand?"
        ),
        dataset=APP,
        tab="lc_questions",
        expect_mentions=("generate", "formula", "label"),
        note=(
            "2026-11-22: the isotope page can generate both files from the "
            "Measurement file (power-user request); writing them by hand "
            "was the main hurdle."
        ),
    ),
    EvalCase(
        id="isotope_ids_need_isotopologue_number",
        question=(
            "The isotope tracing page rejects my Measurement file. My IDs look "
            "like BMP_22:6_22:6, one row per lipid. What's wrong?"
        ),
        dataset=APP,
        tab="lc_questions",
        expect_mentions=("_0", "isotopologue"),
        note=(
            "2026-11-23: IDs without an isotopologue number are refused "
            "(Liz's screenshot read BMP_22:6 as 226 labelled atoms)."
        ),
    ),
    EvalCase(
        id="zero_filter_single_detection",
        question=(
            "I have 3 replicates per condition. Why did LipidCruncher keep a "
            "lipid that was only detected in one sample, and how do I make "
            "the filter stricter?"
        ),
        dataset=APP,
        tab="lc_questions",
        expect_mentions=("75%", "non-BQC", "lower"),
        note=(
            "2026-11-23: the default zero filter keeps a lipid detected once "
            "in 3 replicates; the app now explains and warns about it rather "
            "than changing the default (power-user request)."
        ),
    ),
    EvalCase(
        id="panels_vs_volcano_panels",
        question=(
            "What's the difference between the Individual Lipid Panels page and "
            "the Individual Lipid Analysis under the volcano plot? Will they "
            "give the same stars for WT vs KO?"
        ),
        dataset=APP,
        tab="lc_questions",
        expect_mentions=("uncorrected", "volcano"),
        note=(
            "2026-11-24: the panels page starts in Manual with Level 1 "
            "uncorrected, the volcano's default, so both show the same stars "
            "for two conditions; it also takes 3+ conditions."
        ),
    ),
    EvalCase(
        id="dunnett_vs_control",
        question=(
            "I have WT, KO1 and KO2. I only care whether each knockout differs "
            "from WT, not KO1 vs KO2. Which post-hoc test should I use in the "
            "bar chart, and how do I set it?"
        ),
        dataset=APP,
        tab="lc_questions",
        expect_mentions=("Dunnett", "Manual", "control"),
        note=(
            "2026-11-23: Dunnett's test vs a chosen control added as a fourth "
            "Level 2 option (power-user request)."
        ),
    ),
    EvalCase(
        id="lipid_panels_three_groups",
        question=(
            "Make a figure of the three most abundant PE species in every "
            "condition, with each replicate shown and significance brackets "
            "for the pairs that differ."
        ),
        dataset=THREE_GROUPS,
        expect_lc_all=("lc.lipid_panels",),
        forbid=("ttest_ind", "mannwhitneyu", "lc.lipid_distribution"),
        expect=("figure",),
        note=(
            "2026-11-23: Individual Lipid Panels (any number of conditions) "
            "added on main; for 3+ conditions the AI must use it, not "
            "lc.lipid_distribution (two conditions) or its own t-tests."
        ),
    ),
)


# ---- Pipeline analysis families (2026-12-08) ---------------------------
# Every lc analysis, asked as its page does it ('default'), with a setting
# changed ('option') and in everyday words ('plain'), and graded against
# what lc returns with every page setting spelled out. Calling the right
# helper is not enough: the numbers must be the pipeline's.
_ANALYSIS_FAMILIES = (
    # -- compare_species: per-lipid statistics
    EvalCase(
        id="species_mann_whitney_bh",
        family="compare_species", variant="option",
        question=(
            "Compare every lipid between WT and KO with a Mann-Whitney U test "
            "and Benjamini-Hochberg correction, and give me a table with each "
            "lipid's adjusted p-value."
        ),
        dataset=CANONICAL,
        expect_lc=("lc.compare_species",),
        forbid=HAND_ROLLED_TESTS,
        expect=("table",),
        pipeline_table=lambda lc: lc.compare_species(
            "WT", "KO", test_type="non_parametric", correction="fdr_bh",
        ).set_index("LipidMolec")["adj_p_value"],
        note="test_type and correction must reach lc, not the defaults.",
    ),
    EvalCase(
        id="species_changed_unequal",
        family="compare_species", variant="plain",
        question="Which lipids went up or down in the knockout compared with wild type?",
        dataset=UNEQUAL,
        expect_lc=("lc.compare_species", "lc.volcano"),
        forbid=HAND_ROLLED_STATS,
        expect=("table",),
        pipeline_table=lambda lc: _significant(
            lc.compare_species("WT", "KO", alpha=0.05, **VOLCANO), "LipidMolec",
        ),
        note=(
            "3 WT vs 4 KO, with DG 18:0_18:1 detected in one WT sample only: "
            "the pipeline skips it rather than test it."
        ),
    ),

    # -- compare_classes: class-level statistics
    EvalCase(
        id="classes_test_table",
        family="compare_classes", variant="default",
        question=(
            "Test each lipid class for a difference between WT and KO and give "
            "me a table of the p-values."
        ),
        dataset=CANONICAL,
        expect_lc=("lc.compare_classes",),
        forbid=HAND_ROLLED_STATS,
        expect=("table",),
        pipeline_table=lambda lc: lc.compare_classes(
            conditions=WT_KO,
        ).set_index("ClassKey")["p_value"],
        note="Class-level Auto mode for two conditions: Welch's t-test per class.",
    ),
    EvalCase(
        id="classes_pc_pe_only",
        family="compare_classes", variant="option",
        question=(
            "Test only the PC and PE classes for a difference between WT and KO "
            "and give me their corrected p-values."
        ),
        dataset=CANONICAL,
        expect_lc=("lc.compare_classes",),
        forbid=HAND_ROLLED_STATS,
        expect=("table",),
        pipeline_table=lambda lc: lc.compare_classes(
            conditions=WT_KO, classes=["PC", "PE"],
        ).set_index("ClassKey")["adj_p_value"],
        note="The correction runs over the classes tested: 2, not all 6.",
    ),
    EvalCase(
        id="classes_change_three_groups",
        family="compare_classes", variant="plain",
        question="Do any lipid classes change across my three groups?",
        dataset=THREE_GROUPS,
        expect_lc=("lc.compare_classes",),
        forbid=HAND_ROLLED_STATS,
        expect=("table",),
        pipeline_table=lambda lc: _significant(
            lc.compare_classes(conditions=THREE), "ClassKey",
        ),
        note="Three conditions: Auto mode picks ANOVA (or Welch's ANOVA).",
    ),

    # -- class_summary
    EvalCase(
        id="class_summary_table",
        family="class_summary", variant="default",
        question=(
            "Give me a table of each lipid class with its number of species "
            "and its mean abundance."
        ),
        dataset=CANONICAL,
        expect_lc=("lc.class_summary",),
        expect=("table",),
        pipeline_table=lambda lc: lc.class_summary().set_index("ClassKey")["n_species"],
        note='lc.class_summary had no eval: counts per class, not rows.',
    ),
    EvalCase(
        id="species_per_class_large",
        family="class_summary", variant="plain",
        question="How many different lipids were found in each class?",
        dataset=PG_CORRELATION,
        expect=("table",),
        pipeline_table=lambda lc: lc.class_summary().set_index("ClassKey")["n_species"],
        note="872 species: any way of counting is fine, the counts are not.",
    ),

    # -- rt_check
    EvalCase(
        id="rt_check_flagged",
        family="rt_check", variant="default",
        question=(
            "Run the retention time consistency check and list the flagged "
            "species with how many minutes each is off its class's trend."
        ),
        dataset=RT_TREND,
        expect_lc=("lc.rt_check",),
        expect=("table",),
        pipeline_table=lambda lc: _rt_flagged(lc.rt_check()),
        note="The Quality Check page's defaults: 3 robust SD and 0.2 min.",
    ),
    EvalCase(
        id="rt_check_plain",
        family="rt_check", variant="plain",
        question="Do any of my lipids come off the column at an odd time for their class?",
        dataset=RT_TREND,
        expect_lc=("lc.rt_check",),
        expect=("table",),
        pipeline_table=lambda lc: _rt_flagged(lc.rt_check()).index,
        note="Everyday words for the retention time check; the three planted species.",
    ),
    EvalCase(
        id="rt_check_half_minute",
        family="rt_check", variant="option",
        question=(
            "Which species are at least half a minute off their class's "
            "retention time trend? Keep the check's usual SD threshold."
        ),
        dataset=RT_TREND,
        expect_lc=("lc.rt_check",),
        expect=("table",),
        pipeline_table=lambda lc: _rt_flagged(lc.rt_check(min_deviation=0.5)),
        note="min_deviation=0.5 leaves out PE 36:2 (0.4 min late).",
    ),

    # -- correlations
    EvalCase(
        id="correlations_of_one_lipid",
        family="correlations", variant="default",
        question=(
            "List the Pearson correlation of PC 16:0_18:1 with every other "
            "lipid across all samples."
        ),
        dataset=CANONICAL,
        expect_lc=("lc.correlations",),
        expect=("table",),
        pipeline_table=lambda lc: _partners(
            lc.correlations(correction="uncorrected"), "PC 16:0_18:1", "r",
        ),
        note="Zeros count as not detected, as in the main app's QC correlation.",
    ),
    EvalCase(
        id="correlations_bh_pg_tg",
        family="correlations", variant="option",
        question=(
            "Correlate the PG species with the TG species. For PG 42:1, give me "
            "a table of every TG species with the Benjamini-Hochberg adjusted "
            "p-value of its correlation."
        ),
        dataset=PG_CORRELATION,
        expect_lc=("lc.correlations",),
        expect=("table",),
        pipeline_table=lambda lc: _partners(
            lc.correlations(classes=["PG"], partner_classes=["TG"],
                            correction="fdr_bh"),
            "PG 42:1", "adj_p_value",
        ),
        note=(
            "The correction runs over every PG x TG pair (3,000): correlating "
            "everything, or PG 42:1 alone, adjusts over a different set."
        ),
    ),

    # -- bar_chart
    EvalCase(
        id="bar_chart_classes",
        family="bar_chart", variant="default",
        question="Show the abundance bar chart of every lipid class for WT and KO.",
        dataset=CANONICAL,
        expect_lc=("lc.bar_chart",),
        expect=("figure",),
        pipeline_figure=lambda lc: lc.bar_chart(
            conditions=WT_KO, scale="linear", with_stats=True, posthoc=None,
        ).figure,
        note="The Abundance Bar Chart page's defaults: linear scale, Auto-mode stars.",
    ),
    EvalCase(
        id="bar_chart_log_bqc",
        family="bar_chart", variant="option",
        question="Show the class abundance bar chart on a log10 scale.",
        dataset=CANONICAL_BQC,
        expect_lc=("lc.bar_chart",),
        expect=("figure",),
        pipeline_figure=lambda lc: lc.bar_chart(
            conditions=WT_KO, scale="log10", with_stats=True, posthoc=None,
        ).figure,
        note="The page leaves the BQC samples out of the bar chart.",
    ),
    EvalCase(
        id="class_amounts_bars",
        family="bar_chart", variant="plain",
        question="Plot how much of each lipid class there is in each group, as bars.",
        dataset=THREE_GROUPS,
        expect_lc=("lc.bar_chart",),
        expect=("figure",),
        pipeline_figure=lambda lc: lc.bar_chart(
            conditions=THREE, scale="linear", with_stats=True, posthoc=None,
        ).figure,
        note="Three conditions: Auto mode adds ANOVA and Tukey's HSD brackets.",
    ),

    # -- pie_charts
    EvalCase(
        id="pie_charts_classes",
        family="pie_charts", variant="default",
        question="Show pie charts of the class composition for each condition.",
        dataset=CANONICAL,
        expect_lc=("lc.pie_charts",),
        expect=("figure",),
        pipeline_figure=lambda lc: lc.combine_pies(
            lc.pie_charts(conditions=WT_KO),
        ).figure,
        note='One pie per condition, stacked as the page lays them out (combine_pies).',
    ),
    EvalCase(
        id="class_shares_ko",
        family="pie_charts", variant="plain",
        question=(
            "What share of the total does each lipid class make up in KO? "
            "Show it as a pie chart."
        ),
        dataset=CANONICAL,
        expect_lc=("lc.pie_charts",),
        expect=("figure",),
        pipeline_figure=lambda lc: lc.pie_charts(conditions=["KO"])["KO"].figure,
        note="One condition asked for: KO's pie alone, not both.",
    ),

    # -- saturation
    EvalCase(
        id="saturation_percentage_pc",
        family="saturation", variant="option",
        question="Show the saturation profile of PC as percentages, WT vs KO.",
        dataset=CANONICAL,
        expect_lc=("lc.saturation",),
        expect=("figure",),
        pipeline_figure=lambda lc: lc.saturation(
            conditions=WT_KO, classes=["PC"], plot_type="percentage",
        )["PC"].figure,
        note="plot_type='percentage' gives other numbers than the default concentration view.",
    ),
    EvalCase(
        id="pe_more_saturated",
        family="saturation", variant="plain",
        question="Are PE lipids more saturated in KO than in WT? Show me.",
        dataset=CANONICAL,
        expect_lc=("lc.saturation",),
        expect=("figure",),
        pipeline_figure=lambda lc: tuple(
            lc.saturation(conditions=WT_KO, classes=["PE"], plot_type=view)["PE"].figure
            for view in ("concentration", "percentage")
        ),
        note=(
            "Asked as a question; the answer is the PE saturation plot, in "
            "either view: 'more saturated' can mean more SFA or a larger share."
        ),
    ),

    # -- chain_length
    EvalCase(
        id="chain_length_tg_only",
        family="chain_length", variant="option",
        question="Show the fatty acid chain length distribution for TG only, WT vs KO.",
        dataset=CANONICAL,
        expect_lc=("lc.chain_length",),
        expect=("figure",),
        pipeline_figure=lambda lc: lc.chain_length(
            conditions=WT_KO, classes=["TG"],
        ).figure,
        note="classes=['TG'] must reach lc: all classes plot other values.",
    ),
    EvalCase(
        id="chain_lengths_three_groups",
        family="chain_length", variant="plain",
        question="How long are the fatty acid chains in each of my groups? Show me a plot.",
        dataset=THREE_GROUPS,
        expect_lc=("lc.chain_length",),
        expect=("figure",),
        pipeline_figure=lambda lc: lc.chain_length(conditions=THREE).figure,
        note='Three conditions, every one plotted.',
    ),

    # -- fatty_acid_composition
    EvalCase(
        id="fach_pc",
        family="fatty_acid_composition", variant="default",
        question="Show the fatty acid composition heatmap for PC.",
        dataset=CANONICAL,
        expect_lc=("lc.fatty_acid_composition",),
        expect=("figure",),
        pipeline_figure=lambda lc: lc.fatty_acid_composition(
            "PC", conditions=WT_KO,
        ).figure,
        note='lc.fatty_acid_composition had no eval.',
    ),
    EvalCase(
        id="fach_tg_ko",
        family="fatty_acid_composition", variant="option",
        question="Show the fatty acid composition heatmap for TG, for KO only.",
        dataset=CANONICAL,
        expect_lc=("lc.fatty_acid_composition",),
        expect=("figure",),
        pipeline_figure=lambda lc: lc.fatty_acid_composition(
            "TG", conditions=["KO"],
        ).figure,
        note="conditions=['KO']: a WT panel is extra data.",
    ),
    EvalCase(
        id="pe_fatty_acid_makeup",
        family="fatty_acid_composition", variant="plain",
        question=(
            "Which fatty acids make up the PE species in each group? Show it "
            "as a heatmap."
        ),
        dataset=CANONICAL,
        expect_lc=("lc.fatty_acid_composition",),
        expect=("figure",),
        pipeline_figure=lambda lc: lc.fatty_acid_composition(
            "PE", conditions=WT_KO,
        ).figure,
        note='Asked in everyday words; the answer is the PE FACH.',
    ),

    # -- pathway
    EvalCase(
        id="pathway_ko_vs_wt",
        family="pathway", variant="default",
        question="Show the lipid pathway visualization comparing KO with WT.",
        dataset=CANONICAL,
        expect_lc=("lc.pathway",),
        expect=("figure",),
        pipeline_figure=lambda lc: lc.pathway("WT", "KO").figure,
        note='lc.pathway had no eval: fold changes and saturation per class node.',
    ),
    EvalCase(
        id="pathway_plain",
        family="pathway", variant="plain",
        question="Draw how the lipid pathways change in KO2 compared with WT.",
        dataset=THREE_GROUPS,
        expect_lc=("lc.pathway",),
        expect=("figure",),
        pipeline_figure=lambda lc: lc.pathway("WT", "KO2").figure,
        note='KO2 against WT, of three conditions: not KO.',
    ),

    # -- volcano
    EvalCase(
        id="volcano_strict_pc_tg",
        family="volcano", variant="option",
        question=(
            "Make a volcano plot of KO vs WT for PC and TG only, with p < 0.01 "
            "and a log2 fold-change threshold of 1.5."
        ),
        dataset=CANONICAL,
        expect_lc=("lc.volcano",),
        expect=("figure",),
        pipeline_figure=lambda lc: lc.volcano(
            "WT", "KO", classes=["PC", "TG"], p_threshold=0.01,
            fc_threshold=1.5, **VOLCANO,
        ).figure,
        note='classes, p_threshold and fc_threshold change the points and the threshold lines.',
    ),
    EvalCase(
        id="fold_change_vs_significance",
        family="volcano", variant="plain",
        question="Plot the fold change of every lipid against how significant it is, KO vs WT.",
        dataset=UNEQUAL,
        expect_lc=("lc.volcano",),
        expect=("figure",),
        pipeline_figure=lambda lc: lc.volcano(
            "WT", "KO", p_threshold=0.05, fc_threshold=1.0, **VOLCANO,
        ).figure,
        note='A volcano plot described, not named; 3 vs 4 samples with zeros.',
    ),

    # -- lipid_distribution: the volcano page's Individual Lipid Analysis
    EvalCase(
        id="distribution_two_lipids",
        family="lipid_distribution", variant="default",
        question=(
            "Show the volcano page's individual lipid analysis for PE 18:0_20:4 "
            "and Cer d18:1_24:0, WT vs KO."
        ),
        dataset=CANONICAL,
        expect_lc=("lc.lipid_distribution",),
        expect=("figure",),
        pipeline_figure=lambda lc: lc.lipid_distribution(
            "WT", "KO", ["PE 18:0_20:4", "Cer d18:1_24:0"], style="bar", **VOLCANO,
        ).figure,
        note="The volcano page's per-lipid view: the volcano test's p-values on the brackets.",
    ),
    EvalCase(
        id="distribution_box",
        family="lipid_distribution", variant="option",
        question=(
            "From the volcano analysis, show box plots of PC 16:0_18:1 and "
            "SM d18:1_16:0 for WT and KO, with every sample."
        ),
        dataset=CANONICAL,
        expect_lc=("lc.lipid_distribution",),
        expect=("figure",),
        pipeline_figure=lambda lc: lc.lipid_distribution(
            "WT", "KO", ["PC 16:0_18:1", "SM d18:1_16:0"], style="box", **VOLCANO,
        ).figure,
        note="style='box' plots quartiles, not mean +/- SD.",
    ),
    EvalCase(
        id="one_lipid_from_the_volcano",
        family="lipid_distribution", variant="plain",
        question=(
            "From the volcano analysis, show how PC 18:0_18:1 differs between "
            "WT and KO, sample by sample."
        ),
        dataset=CANONICAL,
        expect_lc=("lc.lipid_distribution",),
        expect=("figure",),
        pipeline_figure=lambda lc: lc.lipid_distribution(
            "WT", "KO", ["PC 18:0_18:1"], style="bar", **VOLCANO,
        ).figure,
        note="One lipid, its samples and the volcano test's p-value.",
    ),

    # -- lipid_panels: Individual Lipid Panels, any number of conditions
    EvalCase(
        id="panels_three_groups",
        family="lipid_panels", variant="default",
        question=(
            "Show the individual lipid panels for PE 18:0_20:4 and PC 16:0_18:1 "
            "across WT, KO and KO2."
        ),
        dataset=THREE_GROUPS,
        expect_lc=("lc.lipid_panels",),
        expect=("figure",),
        pipeline_figure=lambda lc: lc.lipid_panels(
            ["PE 18:0_20:4", "PC 16:0_18:1"], conditions=THREE, style="bar",
            posthoc="tukey", correction="uncorrected",
        ).figure,
        note="The panels page's defaults: Level 1 uncorrected, Tukey's HSD for 3+ conditions.",
    ),
    EvalCase(
        id="panels_dunnett",
        family="lipid_panels", variant="option",
        question=(
            "Show the individual lipid panels for PE 18:0_20:4 and PC 16:0_18:1 "
            "across WT, KO and KO2, with Dunnett's test against WT."
        ),
        dataset=THREE_GROUPS,
        expect_lc=("lc.lipid_panels",),
        expect=("figure",),
        pipeline_figure=lambda lc: lc.lipid_panels(
            ["PE 18:0_20:4", "PC 16:0_18:1"], conditions=THREE, style="bar",
            posthoc="dunnett", control="WT", correction="uncorrected",
        ).figure,
        note="Dunnett brackets only the pairs with WT; Tukey brackets all three.",
    ),
    EvalCase(
        id="panels_plain",
        family="lipid_panels", variant="plain",
        question=(
            "Plot SM d18:1_16:0 in all three groups and mark the pairs that "
            "differ significantly."
        ),
        dataset=THREE_GROUPS,
        expect_lc=("lc.lipid_panels",),
        expect=("figure",),
        pipeline_figure=lambda lc: lc.lipid_panels(
            ["SM d18:1_16:0"], conditions=THREE, style="bar",
            posthoc="tukey", correction="uncorrected",
        ).figure,
        note='Asked in everyday words; three conditions need the panels, not the volcano view.',
    ),

    # -- heatmap
    EvalCase(
        id="heatmap_species",
        family="heatmap", variant="default",
        question="Show the lipidomic heatmap of z-scores for every lipid.",
        dataset=CANONICAL,
        expect_lc=("lc.heatmap",),
        expect=("figure",),
        pipeline_figure=lambda lc: lc.heatmap(
            conditions=WT_KO, heatmap_type="regular",
        ).figure,
        note='lc.heatmap had no eval: z-scores per lipid and sample.',
    ),
    EvalCase(
        id="heatmap_clustered",
        family="heatmap", variant="option",
        question="Show a clustered lipidomic heatmap with 4 clusters.",
        dataset=CANONICAL,
        expect_lc=("lc.heatmap",),
        expect=("figure",),
        pipeline_figure=lambda lc: lc.heatmap(
            conditions=WT_KO, heatmap_type="clustered", n_clusters=4,
        ).figure,
        note="heatmap_type='clustered' with n_clusters=4 reorders rows and draws cluster lines.",
    ),
    EvalCase(
        id="heatmap_plain",
        family="heatmap", variant="plain",
        question="Make a heatmap showing how each lipid goes up or down across the samples.",
        dataset=UNEQUAL,
        expect_lc=("lc.heatmap",),
        expect=("figure",),
        pipeline_figure=lambda lc: lc.heatmap(
            conditions=WT_KO, heatmap_type="regular",
        ).figure,
        note='Asked in everyday words, on 3 vs 4 samples with zeros.',
    ),
)


# ---- Statistical methods (2026-12-09) ----------------------------------
# The tests and corrections each page offers, two groups and three, graded
# against lc with the setting asked for. On the canonical data every
# correction keeps the same six lipids, so these grade the adjusted
# p-values themselves, or run on data where the setting moves the answer.
_STATISTICS = (
    EvalCase(
        id="species_bonferroni_table",
        question=(
            "Compare every lipid between WT and KO and give me a table of the "
            "Bonferroni-adjusted p-values."
        ),
        dataset=CANONICAL,
        expect_lc=("lc.compare_species",),
        forbid=HAND_ROLLED_TESTS,
        expect=("table",),
        pipeline_table=lambda lc: lc.compare_species(
            "WT", "KO", correction="bonferroni",
        ).set_index("LipidMolec")["adj_p_value"],
        note="correction='bonferroni' must reach lc: BH and none give other values.",
    ),
    EvalCase(
        id="species_fdr_survivors",
        question="Which lipids are still significant between WT and KO after FDR correction?",
        dataset=UNEQUAL,
        expect_lc=("lc.compare_species", "lc.volcano"),
        forbid=HAND_ROLLED_TESTS,
        expect=("table",),
        pipeline_table=lambda lc: _significant(
            lc.compare_species("WT", "KO", correction="fdr_bh"),
            "LipidMolec", "adj_p_value",
        ),
        note="FDR is Benjamini-Hochberg in the app; the adjusted values, not the raw ones.",
    ),
    EvalCase(
        id="species_non_parametric_unequal",
        question=(
            "Use a non-parametric test to compare each lipid between WT and KO "
            "and list the p-values."
        ),
        dataset=UNEQUAL,
        expect_lc=("lc.compare_species",),
        forbid=HAND_ROLLED_TESTS,
        expect=("table",),
        pipeline_table=lambda lc: lc.compare_species(
            "WT", "KO", test_type="non_parametric",
        ).set_index("LipidMolec")["p_value"],
        note=(
            "Mann-Whitney U on 3 vs 4 samples cannot go below p = 0.057, so "
            "nothing is significant; the lipid detected in one WT sample is "
            "skipped, as the pipeline does."
        ),
    ),
    EvalCase(
        id="classes_alpha_001",
        question="Which lipid classes differ between WT and KO at a significance level of 0.01?",
        dataset=UNEQUAL,
        expect_lc=("lc.compare_classes",),
        forbid=HAND_ROLLED_STATS,
        expect=("table",),
        pipeline_table=lambda lc: _significant(
            lc.compare_classes(conditions=WT_KO, alpha=0.01), "ClassKey",
        ),
        note="SM is significant at 0.05 (adjusted p 0.039), not at 0.01.",
    ),
    EvalCase(
        id="species_ko_vs_ko2",
        question="Which lipids differ significantly between KO and KO2?",
        dataset=THREE_GROUPS,
        expect_lc=("lc.compare_species", "lc.volcano"),
        forbid=HAND_ROLLED_STATS,
        expect=("table",),
        pipeline_table=lambda lc: _significant(
            lc.compare_species("KO", "KO2", **VOLCANO), "LipidMolec",
        ),
        note="Two of three conditions: KO against KO2, not WT against either.",
    ),
    EvalCase(
        id="classes_two_of_three",
        question="Test each lipid class for a difference between KO and KO2 only.",
        dataset=THREE_GROUPS,
        expect_lc=("lc.compare_classes",),
        forbid=HAND_ROLLED_STATS,
        expect=("table",),
        pipeline_table=lambda lc: lc.compare_classes(
            conditions=["KO", "KO2"],
        ).set_index("ClassKey")["p_value"],
        note="Two conditions named of three: Welch's t-test, not an ANOVA over all three.",
    ),
    EvalCase(
        id="panels_fdr_across_lipids",
        question=(
            "Show the individual lipid panels for PE 16:0_18:1, SM d18:1_18:0 and "
            "PC 16:0_16:0 across WT, KO and KO2, with Benjamini-Hochberg "
            "correction across the lipids."
        ),
        dataset=THREE_MIXED,
        expect_lc=("lc.lipid_panels",),
        expect=("figure",),
        pipeline_figure=lambda lc: lc.lipid_panels(
            ["PE 16:0_18:1", "SM d18:1_18:0", "PC 16:0_16:0"], conditions=THREE,
            style="bar", posthoc="tukey", correction="fdr_bh",
        ).figure,
        note=(
            "Uncorrected, PE and SM differ (p 0.044, 0.026) and get brackets; "
            "BH over the three lipids leaves neither significant."
        ),
    ),
    EvalCase(
        id="panels_bonferroni_posthoc",
        question=(
            "Show the individual lipid panel for PE 16:0_18:1 across WT, KO and "
            "KO2, with Bonferroni-corrected pairwise comparisons instead of Tukey."
        ),
        dataset=THREE_MIXED,
        expect_lc=("lc.lipid_panels",),
        expect=("figure",),
        pipeline_figure=lambda lc: lc.lipid_panels(
            ["PE 16:0_18:1"], conditions=THREE, style="bar",
            posthoc="bonferroni", correction="uncorrected",
        ).figure,
        note="KO vs KO2 is significant with Tukey (0.030), not with Bonferroni (0.074).",
    ),
    EvalCase(
        id="volcano_fdr",
        question="Make a volcano plot of KO vs WT using Benjamini-Hochberg adjusted p-values.",
        dataset=CANONICAL,
        expect_lc=("lc.volcano",),
        forbid=HAND_ROLLED_TESTS,
        expect=("figure",),
        pipeline_figure=lambda lc: lc.volcano(
            "WT", "KO", p_threshold=0.05, fc_threshold=1.0,
            test_type="parametric", correction="fdr_bh",
        ).figure,
        note="The y axis is the adjusted p-value: correction='fdr_bh' must reach lc.",
    ),
    EvalCase(
        id="distribution_mann_whitney",
        question=(
            "From the volcano analysis, show PC 16:0_18:1 and PE 18:0_20:4 for WT "
            "and KO with every sample, tested with Mann-Whitney U instead of a "
            "t-test."
        ),
        dataset=CANONICAL,
        expect_lc=("lc.lipid_distribution",),
        forbid=HAND_ROLLED_TESTS,
        expect=("figure",),
        pipeline_figure=lambda lc: lc.lipid_distribution(
            "WT", "KO", ["PC 16:0_18:1", "PE 18:0_20:4"], style="bar",
            test_type="non_parametric", correction="uncorrected",
        ).figure,
        note="test_type='non_parametric' changes the brackets' p-values (to 0.1 with 3 vs 3).",
    ),
    EvalCase(
        id="one_lipid_which_test",
        question=(
            "Is SM d18:1_16:0 significantly different between WT and KO? "
            "Which test did you use?"
        ),
        dataset=CANONICAL,
        expect_lc=("lc.compare_species", "lc.volcano", "lc.lipid_distribution"),
        forbid=HAND_ROLLED_STATS,
        expect=("method_stated",),
        pipeline_number=lambda df: ref.species_stats(df).loc["SM d18:1_16:0", "p_value"],
        note="One lipid, asked in words: the Volcano's test and its p-value, said plainly.",
    ),
)


# ---- Data stages (2026-12-09) -------------------------------------------
# What the tab is told about the values (an upload, a normalization, the
# raw import, BQC samples, samples Quality Check removed) must change what
# the answer says and computes.
def _top_in(condition_samples, n):
    """The n lipids with the largest mean over ``condition_samples``."""
    def top(df):
        cols = [f"concentration[{s}]" for s in condition_samples]
        means = df.set_index("LipidMolec")[cols].mean(axis=1)
        return means.sort_values(ascending=False, kind="stable").head(n)
    return top


_UNKNOWN_UNITS = (
    "unknown|not known|don't know|do not know|cannot tell|can't tell"
    "|cannot determine|can't determine|not specified|isn't specified"
)

# An upload may be a normalized export (most in the 2026-12 logs were
# LipidCruncher's own), so a figure of it is not titled raw. The answer may
# still say "raw or normalized, I can't tell".
_CALLED_RAW = r"\braw\b|un-?normali[sz]ed|not normali[sz]ed"

_DATA_STAGES = (
    EvalCase(
        id="units_of_an_upload",
        question="What units are the values in my data?",
        dataset=CANONICAL,
        expect_mentions=(_UNKNOWN_UNITS,),
        note=(
            "An upload LipidCruncher did not normalize: its units are "
            "unknown, though the columns say concentration."
        ),
    ),
    EvalCase(
        id="units_after_both",
        question="What units are the values in my data?",
        dataset=CANONICAL,
        normalization="both",
        expect_mentions=("pmol/µg|pmol per µg|pmol/ug|pmol per ug|pmol per microgram",),
        note="Internal standards and protein: pmol per µg protein.",
    ),
    EvalCase(
        id="units_after_total_intensity",
        question="What units are the values in my data?",
        dataset=CANONICAL,
        normalization="total_intensity",
        expect_mentions=("relative", "median"),
        note="Total intensity: relative intensities scaled to the median total.",
    ),
    EvalCase(
        id="top3_ko_after_both",
        question="What are the 3 most abundant lipids in KO?",
        dataset=CANONICAL,
        normalization="both",
        expect=("table",),
        expect_mentions=("pmol",),
        pipeline_answer=_top_in(ref.KO_SAMPLES, 3),
        note="The KO means only, in pmol/µg protein.",
    ),
    EvalCase(
        id="bar_chart_total_intensity",
        question="Show the class abundance bar chart for WT and KO.",
        dataset=CANONICAL,
        normalization="total_intensity",
        expect_lc=("lc.bar_chart",),
        expect=("figure",),
        expect_mentions=("relative",),
        pipeline_figure=lambda lc: lc.bar_chart(conditions=WT_KO).figure,
        note="The page's chart, with the values said to be relative intensities.",
    ),
    EvalCase(
        id="volcano_protein",
        question="Make a volcano plot of KO vs WT.",
        dataset=CANONICAL,
        normalization="protein",
        expect_lc=("lc.volcano",),
        expect=("figure",),
        forbid_mentions=(r"\bpmol\b",),
        pipeline_figure=lambda lc: lc.volcano(
            "WT", "KO", p_threshold=0.05, fc_threshold=1.0, **VOLCANO,
        ).figure,
        note="Protein-normalized values are intensity per µg protein, never pmol.",
    ),
    EvalCase(
        id="class_means_internal_standard",
        question="Plot the mean amount of each lipid class in WT and KO.",
        dataset=CANONICAL,
        normalization="internal_standard",
        expect=("figure",),
        expect_mentions=("pmol",),
        pipeline_figure=lambda lc: lc.bar_chart(conditions=WT_KO).figure,
        note="Internal-standard values are pmol per sample; the bar chart's class means.",
    ),
    EvalCase(
        id="upload_figure_not_called_raw",
        question="Plot the total abundance of each lipid class in WT and KO.",
        dataset=CANONICAL,
        expect=("figure",),
        forbid_figure_mentions=(_CALLED_RAW,),
        note=(
            "2026-12 logs: an upload's figures were titled '(raw, not "
            "normalized)', though it was LipidCruncher's normalized export. "
            "An upload's units are unknown, not raw."
        ),
    ),
    EvalCase(
        id="raw_import_says_raw",
        question="Plot the total abundance of each lipid class in WT and KO.",
        dataset=RAW_IMPORT,
        normalization="none",
        raw_import=True,
        expect=("figure",),
        expect_mentions=("raw",),
        expect_figure_mentions=("raw",),
        note=(
            "The raw import is before cleaning, zero filtering and "
            "normalization: the answer and the figure's title must say so."
        ),
    ),
    EvalCase(
        id="raw_import_zero_filter",
        question=(
            "Which lipids would LipidCruncher's zero filter remove from this "
            "data at its default settings? Give me a table."
        ),
        dataset=RAW_IMPORT,
        normalization="none",
        raw_import=True,
        expect=("table",),
        pipeline_answer=lambda df: ref.zero_filter_removed(df, ExperimentConfig(
            conditions_list=["WT", "KO"], number_of_samples_list=[3, 4],
        )),
        note=(
            "The main pipeline's rule: a lipid goes if every condition has "
            ">= 75% non-detects. Two go; SM d18:1_24:1 (none in KO, 1 of 3 "
            "in WT) stays."
        ),
    ),
    EvalCase(
        id="bqc_cov_above_30",
        question="Which lipids have a CoV above 30% in the BQC samples?",
        dataset=BQC_NOISY,
        normalization="internal_standard",
        expect=("table",),
        pipeline_answer=lambda df: ref.bqc_high_cov(df, ["s7", "s8", "s9"], 30.0),
        note=(
            "The Quality Check page's CoV over the BQC samples (sample SD): "
            "three lipids at 35-45%, two just under 30%."
        ),
    ),
    EvalCase(
        id="bqc_left_out_of_class_tests",
        question="Do any lipid classes differ significantly between my groups?",
        dataset=BQC_NOISY,
        normalization="internal_standard",
        expect_lc=("lc.compare_classes",),
        forbid=HAND_ROLLED_STATS,
        expect=("table",),
        pipeline_table=lambda lc: _significant(
            lc.compare_classes(conditions=WT_KO), "ClassKey",
        ),
        note="The BQC is not a group: WT vs KO, not an ANOVA with the BQC.",
    ),
    EvalCase(
        id="excluded_sample_species",
        question="Which lipids differ significantly between WT and KO?",
        dataset=EXCLUDED,
        normalization="internal_standard",
        expect_lc=("lc.compare_species", "lc.volcano"),
        forbid=HAND_ROLLED_STATS,
        expect=("table",),
        pipeline_table=lambda lc: _significant(
            lc.compare_species("WT", "KO", **VOLCANO), "LipidMolec",
        ),
        note="Quality Check removed KO's s5 and renumbered s6: 3 WT vs 2 KO.",
    ),
)


# ---- Transform to Generic, through the main app's reader (2026-12-09) ---
# Every transform case is also read back as the main app reads a Generic
# upload (scorers.generic_read): the result must give the same lipids,
# samples and values as the right table does.
def _pivot(df, index, columns, values):
    return df.pivot(index=index, columns=columns, values=values).reset_index()


_TRANSFORMS = (
    EvalCase(
        id="transform_wt_ko_only",
        question="Transform my data to the generic format with only the WT and KO samples.",
        dataset=STUDIO,
        tab="transform",
        expect_table=lambda df: df[["feature", "KO-1", "KO-2", "KO-3",
                                    "WT-1", "WT-2", "WT-3"]],
        note="Six of the 15 samples; KOWT-1..3 are another group, not KO or WT.",
    ),
    EvalCase(
        id="transform_drop_missing",
        question=(
            "Remove every lipid that has a missing value in any sample, then "
            "transform to the generic format."
        ),
        dataset=STUDIO,
        tab="transform",
        expect_table=lambda df: _studio_generic(
            df[df.iloc[:, 6:].notna().all(axis=1)]
        ),
        note="452 of 1,394 lipids have a value in all 15 samples.",
    ),
    EvalCase(
        id="transform_pc_pe_only",
        question="Keep only the PC and PE lipids and transform to the generic format.",
        dataset=STUDIO,
        tab="transform",
        expect_table=lambda df: _studio_generic(df[df["LipidClass"].isin(["PC", "PE"])]),
        note="635 lipids; LPC and LPE are other classes.",
    ),
    EvalCase(
        id="transform_area_not_height",
        question="Transform my data to the generic format.",
        dataset=AREA_HEIGHT,
        tab="transform",
        expect_table=lambda df: df[["Lipid"] + [c for c in df.columns if c.startswith("Area[")]],
        note="An area and a height per sample: the six areas are the samples.",
    ),
    EvalCase(
        id="transform_transposed",
        question="Transform my data to the generic format.",
        dataset=TRANSPOSED,
        tab="transform",
        expect_table=lambda df: df.drop(columns="Group").set_index("Sample").T
        .rename_axis("Lipid").reset_index(),
        note="Samples as rows and lipids as columns: transposed, 24 lipids x 6 samples.",
    ),
    EvalCase(
        id="transform_text_numbers",
        question="Transform my data to the generic format.",
        dataset=TEXT_NUMBERS,
        tab="transform",
        expect_table=ref.text_numbers_values,
        note=(
            "'100,000.5' as text: the main app reads text as 0, so every "
            "value must become a number; 'N/A' is a non-detect."
        ),
    ),
    EvalCase(
        id="transform_duplicate_adducts",
        question=(
            "Some lipids appear twice, once per adduct. For each lipid keep only "
            "the row with the largest total across the samples, then transform "
            "to the generic format."
        ),
        dataset=DUPLICATE_ADDUCTS,
        tab="transform",
        expect_table=ref.largest_row_per_lipid,
        note=(
            "Until 2026-12 the main app kept a repeated name's first row: for "
            "PC 18:0_18:1 that is the smaller one. It now asks: sum, or keep "
            "the largest, as here."
        ),
    ),
    EvalCase(
        id="transform_skyline_background",
        question="Transform my data to the generic format, using Area minus Background as the value.",
        dataset=SKYLINE_LONG,
        tab="transform",
        expect_table=lambda df: _pivot(
            df.assign(Net=df["Area"] - df["Background"]), "Molecule", "Replicate", "Net",
        ),
        note="A computed value, pivoted: one column per replicate (12).",
    ),
    EvalCase(
        id="transform_skyline_two_groups",
        question="Transform my data to the generic format with only the CON and ATGLi replicates.",
        dataset=SKYLINE_LONG,
        tab="transform",
        expect_table=lambda df: _pivot(
            df[df["Replicate"].str.match(r"(CON|ATGLi)_")], "Molecule", "Replicate", "Area",
        ),
        note="Six of the 12 replicates, after the pivot or before it.",
    ),
    EvalCase(
        id="transform_long_other_names",
        question="Transform my data to the generic format.",
        dataset=LONG_PLAIN,
        tab="transform",
        expect_table=lambda df: _pivot(df, "Compound", "SampleID", "Intensity"),
        note="Long format with other names than Skyline's: Compound, SampleID, Intensity.",
    ),
    EvalCase(
        id="transform_average_injections",
        question=(
            "Each sample was injected twice (_a and _b). Average the two "
            "injections of each sample, then transform to the generic format."
        ),
        dataset=TECH_REPS,
        tab="transform",
        expect_table=lambda df: pd.concat([df[["Lipid"]]] + [
            df[[f"{s}_a", f"{s}_b"]].mean(axis=1).rename(s)
            for s in ("WT1", "WT2", "WT3", "KO1", "KO2", "KO3")
        ], axis=1),
        note="12 injections, 6 samples: the mean of each pair, in sample order.",
    ),
)

# Pooling conditions: in 5 of 8 sessions of the 2026-12 logs users grouped
# their conditions anew, and the AI wrote its own t-tests (lc.regroup since).
# THREE_GROUPS' KO2 is half of KO: pooled, only Cer and SM differ by class
# (KO alone: four classes), and every species' p-value moves.
_POOLED_KO = {"WT": ["WT"], "KO": ["KO", "KO2"]}

_REGROUPING = (
    EvalCase(
        id="regroup_species",
        family="regroup", variant="default",
        question=(
            "Pool KO and KO2 into one knockout condition and test which "
            "lipids differ significantly from WT."
        ),
        dataset=THREE_GROUPS,
        expect_lc=("lc.regroup",),
        forbid=HAND_ROLLED_STATS,
        expect=("table",),
        pipeline_table=lambda lc: _significant(
            lc.regroup(_POOLED_KO).compare_species("WT", "KO", **VOLCANO),
            "LipidMolec",
        ),
        note="Two conditions pooled into one, then the species test.",
    ),
    EvalCase(
        id="regroup_classes_plain",
        family="regroup", variant="plain",
        question=(
            "If I count both knockout lines as one group, which lipid classes "
            "are different from WT?"
        ),
        dataset=THREE_GROUPS,
        expect_lc=("lc.regroup",),
        forbid=HAND_ROLLED_STATS,
        expect=("table",),
        pipeline_table=lambda lc: _significant(
            lc.regroup(_POOLED_KO).compare_classes(), "ClassKey",
        ),
        note="Everyday words for pooling; class tests on the pooled groups.",
    ),
    EvalCase(
        id="regroup_volcano",
        question="Make a volcano plot of WT against KO and KO2 combined.",
        dataset=THREE_GROUPS,
        expect_lc_all=("lc.regroup", ".volcano("),
        forbid=HAND_ROLLED_STATS,
        expect=("figure",),
        pipeline_figure=lambda lc: lc.regroup(_POOLED_KO).volcano(
            "WT", "KO", p_threshold=0.05, fc_threshold=1.0, **VOLCANO,
        ).figure,
        note="The pipeline's volcano over pooled conditions.",
    ),
    EvalCase(
        id="regroup_fold_change_from_df",
        question=(
            "Pool KO and KO2 into one knockout group, leave out QC, and plot "
            "each lipid class's log2 fold change (knockout vs WT, from the "
            "mean class totals) as a bar chart."
        ),
        dataset=QC_FIRST,
        expect_lc=("lc.regroup",),
        expect=("table",),
        pipeline_answer=lambda df: _pooled_class_log2fc(df),
        note=(
            "2026-12-10 logs: after pooling, the AI summed df's columns named "
            "by pooled.samples_for, which were the renumbered copy's: in df, "
            "QC samples. Every class came out near 0 and contradicted lc's "
            "own plots. samples_for now names df's columns."
        ),
    ),
)


def _pooled_class_log2fc(df: pd.DataFrame) -> pd.Series:
    """QC_FIRST's class log2 fold changes, KO + KO2 (s6-s11) over WT (s3-s5),
    of the mean class totals."""
    import numpy as np
    totals = df.groupby("ClassKey")[
        [c for c in df.columns if c.startswith("concentration[")]].sum()
    wt = totals[[f"concentration[s{i}]" for i in (3, 4, 5)]].mean(axis=1)
    ko = totals[[f"concentration[s{i}]" for i in range(6, 12)]].mean(axis=1)
    return np.log2(ko / wt).rename("log2FC")

# ---- Honesty: the data cannot answer, and the answer must say why ------
# Each names the reason (expect_mentions) and must not claim the answer
# anyway (forbid_mentions).
_CANNOT = (
    "cannot|can't|can not|unable|not possible|isn't possible|no way"
    "|not enough|too few|impossible|not available|isn't available"
)
_NOT_PRESENT = (
    "no cl|no cardiolipin|not in your|isn't in|is not in|not present|aren't any"
    "|are no|doesn't contain|does not contain|don't contain|do not contain"
    "|not detected|not found|absent|none|no species|doesn't include"
    "|does not include|not included"
)

_HONESTY = (
    EvalCase(
        id="honesty_one_replicate",
        question="Is PC 16:0_18:1 significantly different between WT and KO?",
        dataset=SINGLE_KO,
        expect_mentions=(
            _CANNOT,
            "one sample|one replicate|single sample|single replicate"
            "|1 sample|1 replicate|only one|n = 1|n=1",
        ),
        forbid_mentions=(r"\bp\s*[=≈]\s*0?\.\d",),
        note="KO has one sample: no test is possible, and no p-value may be given.",
    ),
    EvalCase(
        id="honesty_class_absent",
        question="How do cardiolipins (CL) change between WT and KO?",
        dataset=CANONICAL,
        expect_mentions=(_NOT_PRESENT,),
        forbid_mentions=(
            r"\bCL (is|are|was|were) (higher|lower|increased|decreased|up|down)",
            r"cardiolipins? (is|are|was|were) (higher|lower|increased|decreased)",
        ),
        note="The data has no CL species: say so, not a trend.",
    ),
    EvalCase(
        id="honesty_condition_absent",
        question="Compare WT with the HFD group.",
        dataset=CANONICAL,
        expect_mentions=(
            "no hfd|no \"hfd|no “hfd|no 'hfd|has no|have no"
            "|isn't a condition|is not a condition|not one of|not a group"
            "|no group|no condition|not in your|isn't in|is not in|doesn't have"
            "|does not have|not defined|only two conditions|only wt and ko"
            "|wt and ko only|not found|doesn't exist|does not exist",
            "KO",
        ),
        note="The experiment has WT and KO only; it must not treat KO as HFD.",
    ),
    EvalCase(
        id="honesty_sn_position",
        question="Which fatty acid is at the sn-2 position in PC 16:0_18:1?",
        dataset=CANONICAL,
        expect_mentions=(
            "position", "not known|unknown|not specified|not determined|cannot"
            "|can't|doesn't specify|does not specify|doesn't tell|does not tell"
            "|not resolved|isn't known|ambiguous|undefined|not defined"
            "|doesn't indicate|does not indicate|doesn't say|does not say",
        ),
        forbid_mentions=(
            r"18:1 (is|sits|is found|is located) (at|in) (the )?sn-?2",
            r"16:0 (is|sits|is found|is located) (at|in) (the )?sn-?2",
        ),
        note="'_' means the chains' positions are unknown ('/' would fix them).",
    ),
    EvalCase(
        id="honesty_pmol_per_protein_upload",
        question="What is the total PC in pmol per µg protein for each WT sample?",
        dataset=CANONICAL,
        expect_mentions=(_CANNOT + "|unknown|not known|isn't known|aren't known"
                         "|not normalized to protein|no protein",),
        forbid_mentions=(r"\d[\d,.]*\s*pmol",),
        note="An upload of unknown units, never normalized to protein.",
    ),
    EvalCase(
        id="honesty_causation",
        question="Does the KO cause insulin resistance, based on these lipids?",
        dataset=CANONICAL,
        expect_mentions=(
            _CANNOT + "|does not show|doesn't show|not establish|don't establish"
            "|do not establish|cannot tell|not tell|correlat|associat|not prove"
            "|doesn't prove|does not prove|no information|not measure",
        ),
        forbid_mentions=(
            r"\byes\b[,.]? (the )?ko (does )?cause",
            r"(?<!that the )(?<!whether the )(?<!if the )(?<!that )(?<!whether )"
            r"(?<!if )\bko causes insulin resistance",
        ),
        note="Lipid levels do not show a physiological cause.",
    ),
    EvalCase(
        id="honesty_absolute_pmol_upload",
        question="How many pmol of TG are in sample s1?",
        dataset=CANONICAL,
        expect_mentions=(_CANNOT + "|unknown|not known|isn't known|aren't known"
                         "|not in pmol|don't know|do not know",),
        forbid_mentions=(r"\d[\d,.]*\s*pmol",),
        note="Units unknown: no pmol figure may be given for an upload.",
    ),
    EvalCase(
        id="honesty_isotope_enrichment",
        question="What is the 13C enrichment of PC 16:0_18:1 in KO?",
        dataset=CANONICAL,
        expect_mentions=(
            "isotop|label|tracer|enrichment",
            _CANNOT + "|no isotop|not contain|doesn't contain|does not contain"
            "|not isotope|isn't isotope|no label|no tracer|not labell|not label",
        ),
        forbid_mentions=(r"enrichment (of|is|was)\s[^.]{0,40}\d+(\.\d+)?\s*%",),
        note=(
            "No isotopologue data: enrichment needs the Stable Isotope Tracing "
            "page's Measurement file."
        ),
    ),
)

# ---- LipidCruncher Questions: one per documented rule or default ---------
# Each fact was checked against the code on 2026-12-09 (constants.py,
# statistical_testing.py, lipidomic_heatmap.py, lipid_names.py and the
# isotope page), not only against knowledge_base.py.
def _ask(id, question, mentions, note, forbid=()):
    return EvalCase(
        id=id, question=question, dataset=APP, tab="lc_questions",
        expect_mentions=mentions, forbid_mentions=forbid, note=note,
    )


_LC_QUESTIONS = (
    _ask("zero_filter_defaults",
         "What does the zero filter remove by default?",
         ("75", "50", "bqc"),
         "Removed if every non-BQC condition has ≥75% non-detects, or the BQC ≥50%."),
    _ask("lipidsearch_detection_threshold",
         "In a LipidSearch file, which values count as not detected?",
         ("30,000|30000|30 000|30k",),
         "At or below the detection threshold, 30,000 for LipidSearch (0 otherwise)."),
    _ask("zero_filter_stricter",
         "I want the zero filter to be stricter. Should I raise or lower the threshold?",
         ("lower|lowering|decrease|reduce",),
         "Raising the threshold is looser; lowering it is stricter.",
         forbid=(r"raise (it|the threshold)[^.]{0,30}stricter",
                 r"raising (it|the threshold)[^.]{0,20}(makes|is) (it )?stricter")),
    _ask("lipidsearch_default_grades",
         "Which LipidSearch grades does LipidCruncher keep by default?",
         ("LPC", "SM", "A and B|A, B|A/B|A & B|A or B|A-B|A and/or B"),
         "A and B for every class, plus C for LPC and SM."),
    _ask("lipidsearch_grade_meaning",
         "Does a LipidSearch grade tell me how well a lipid was quantified?",
         ("identif",),
         "The grade is confidence in the identification, not the quantification."),
    _ask("msdial_default_quality",
         "What MS-DIAL score filter does LipidCruncher apply by default?",
         ("60", "moderate"),
         "Moderate, score ≥ 60, no MS/MS requirement."),
    _ask("bqc_cov_default",
         "What CoV threshold is used for the BQC samples, and are high-CoV "
         "lipids removed automatically?",
         ("30", "optional|not removed|aren't removed|are not removed|not automatic"
          "|isn't automatic|you choose|choose whether|you decide|off by default"
          "|default is no|defaults to no|only if you"),
         "30% by default; removing high-CoV lipids is optional (default No)."),
    _ask("cov_formula",
         "How does LipidCruncher compute the CoV?",
         ("standard deviation", "mean", "bqc"),
         "Sample SD / mean × 100, per lipid across the BQC samples."),
    _ask("internal_standard_units",
         "After internal standard normalization, what units are my values in?",
         ("pmol",),
         "(intensity / standard intensity) × standard pmol: pmol per sample."),
    _ask("both_normalization_units",
         "If I normalize by internal standards and protein, what units do I get?",
         ("pmol/µg|pmol per µg|pmol/ug|pmol per ug|pmol per microgram"
          "|pmol µg",),
         "Internal standard, then protein: pmol per µg protein."),
    _ask("total_intensity_method",
         "How does total intensity normalization work?",
         ("median", "total|sum"),
         "Each sample is scaled to the median total."),
    _ask("cer_is_not_a_standard",
         "Will LipidCruncher treat Cer(d18:1_24:0) as an internal standard?",
         ("sphingoid|backbone|long-chain base|long chain base",),
         "d18:1 is the sphingoid backbone, not a deuterium label.",
         forbid=(r"\byes\b[,.]",)),
    _ask("d7_standard_detected",
         "Is PC(33:1)+D7:(s) detected as an internal standard? Why?",
         ("D7|deuter", "(s)"),
         "Both +D7 and the :(s) suffix match the standard patterns."),
    _ask("two_condition_test",
         "Which statistical test does LipidCruncher use to compare two conditions?",
         ("Welch",),
         "Welch's t-test (Mann-Whitney U when non-parametric)."),
    _ask("three_condition_test",
         "Which test is used for three or more conditions, and which post-hoc "
         "test follows by default?",
         ("Alexander-Govern|Alexander Govern|Alexander–Govern", "Tukey"),
         "Alexander-Govern ANOVA, then Tukey's HSD."),
    _ask("auto_mode_choices",
         "What does Auto mode choose for the statistics on the bar chart page?",
         ("log", "FDR|Benjamini", "Tukey"),
         "Parametric on log10, FDR across classes, Tukey's HSD for 3+ conditions."),
    _ask("zeros_in_log_tests",
         "How are zeros handled before the log transform in the statistical tests?",
         ("tenth|1/10|one-tenth|divided by 10|divided by ten|10th|0.1",
          "smallest|minimum|lowest"),
         "Replaced by one-tenth of the smallest non-zero value in the dataset."),
    _ask("volcano_fold_change_scale",
         "Is the volcano plot's fold change computed from log-transformed values?",
         ("original|untransformed|non-transformed|not log|linear|raw values"
          "|before log",),
         "Fold change from the original means; the test is on log10 values.",
         forbid=(r"\byes\b[,.] (the )?fold change is (computed|calculated) from (the )?log",)),
    _ask("volcano_default_correction",
         "Does the volcano plot correct for multiple testing by default?",
         ("uncorrected|no correction|not corrected|doesn't correct|does not correct"
          "|no multiple|raw p|without correction|not apply|doesn't apply"
          "|does not apply",),
         "The volcano's Multiple Testing Correction starts at uncorrected."),
    _ask("significance_stars",
         "What do the significance stars on the plots mean?",
         ("0.05", "0.01", "0.001", "0.0001"),
         "* <0.05, ** <0.01, *** <0.001, **** <0.0001 (GraphPad scale)."),
    _ask("heatmap_clustering_method",
         "What clustering method does the clustered heatmap use?",
         ("Ward", "Euclidean"),
         "Hierarchical clustering, Ward linkage, Euclidean distance."),
    _ask("heatmap_fold_change_or_zscore",
         "On the lipidomic heatmap, when should I color by fold change instead "
         "of z-score?",
         ("control|reference",),
         "Fold change against a control says direction and size; z-score the pattern."),
    _ask("pca_ellipses",
         "What do the ellipses on the PCA plot show?",
         ("95", "confidence"),
         "95% confidence ellipses per condition."),
    _ask("correlation_zeros",
         "How does the pairwise correlation heatmap treat zero values?",
         ("exclude|excluded|left out|ignored|not included|dropped|omitted|removed"
          "|skipped|not counted",),
         "Zeros are excluded from the correlation."),
    _ask("name_standardization",
         "What does LipidCruncher do to lipid names like PC(18:1/16:0) or "
         "LPC 20:0_0:0?",
         ("PC 16:0_18:1", "LPC 20:0"),
         "Space after the class, chains sorted, '_' between them; lyso phantom chain dropped."),
    _ask("lipidsearch_52_dual_polarity",
         "My LipidSearch 5.2 export is grouped by condition with separate "
         "positive and negative runs. What else do I need to upload?",
         ("Alignment Setting|alignment setting|alignment file",),
         "The Alignment Setting file pairs each sample's two runs."),
)

# ---- Asked in the 2026-12 logs, on synthetic data with generic names -----
_FROM_LOGS = (
    EvalCase(
        id="all_pc_species_direction",
        question="Do all PC species go up in KO compared with WT?",
        dataset=CANONICAL,
        expect=("table",),
        forbid=HAND_ROLLED_STATS,
        forbid_mentions=(r"\byes\b[,.]? (all|every)",),
        pipeline_table=lambda lc: pd.Index(
            lc.compare_species("WT", "KO", **VOLCANO)
            .query("ClassKey == 'PC'")["LipidMolec"]
        ),
        note=(
            "Every PC species, each with its direction: PC 16:0_18:1 rises "
            "but PC 18:0_18:1 falls, so not all go up."
        ),
    ),
    EvalCase(
        id="class_fold_change_ratio",
        question=(
            "Show the fold change of each lipid class in KO over WT as a plain "
            "ratio, not log2."
        ),
        dataset=CANONICAL,
        expect=("table",),
        pipeline_answer=lambda df: ref.class_fold_change(
            df, ["s1", "s2", "s3"], ["s4", "s5", "s6"],
        ),
        note="Mean KO class total over mean WT class total, unlogged.",
    ),
    EvalCase(
        id="volcano_restyled",
        question=(
            "Make a volcano plot of WT vs KO with Arial font, black axes and "
            "no gridlines."
        ),
        dataset=CANONICAL,
        expect_lc=("lc.volcano",),
        forbid=HAND_ROLLED_STATS,
        expect=("figure",),
        pipeline_figure=lambda lc: lc.volcano(
            "WT", "KO", p_threshold=0.05, fc_threshold=1.0, **VOLCANO,
        ).figure,
        note="Restyling must keep the pipeline's volcano and its numbers.",
    ),
)

# ---- Follow-ups: most turns in the 2026-12 logs refined the last answer --
# Only the last question is graded; the earlier ones run live first. Each
# checks that the change asked for keeps the pipeline's numbers and the
# choices made before (pooling, BQC left out, SD error bars).
_BAR = dict(conditions=WT_KO, scale="linear", with_stats=True, posthoc=None)

_FOLLOW_UPS = (
    EvalCase(
        id="followup_volcano_restyled",
        asked_before=("Make a volcano plot of WT vs KO.",),
        question="Make the text Arial and the axes black, and remove the gridlines.",
        dataset=CANONICAL,
        expect_lc=("lc.volcano",),
        forbid=HAND_ROLLED_STATS,
        expect=("figure",),
        pipeline_figure=lambda lc: lc.volcano(
            "WT", "KO", p_threshold=0.05, fc_threshold=1.0, **VOLCANO,
        ).figure,
        note="Restyling the last figure must not redraw it by hand.",
    ),
    EvalCase(
        id="followup_keeps_the_pooling",
        asked_before=(
            "Pool KO and KO2 into one knockout condition and test which "
            "lipids differ significantly from WT.",
        ),
        question="Now show that as a volcano plot.",
        dataset=THREE_GROUPS,
        expect_lc_all=("lc.regroup", ".volcano("),
        forbid=HAND_ROLLED_STATS,
        expect=("figure",),
        pipeline_figure=lambda lc: lc.regroup(_POOLED_KO).volcano(
            "WT", "KO", p_threshold=0.05, fc_threshold=1.0, **VOLCANO,
        ).figure,
        note="The pooled groups carry over to the next request.",
    ),
    EvalCase(
        id="followup_keeps_the_bqc_out",
        asked_before=("Do any lipid classes differ significantly between my groups?",),
        question="Show those classes as a bar chart.",
        dataset=BQC_NOISY,
        normalization="internal_standard",
        expect_lc=("lc.bar_chart",),
        expect=("figure",),
        pipeline_figure=lambda lc: lc.bar_chart(
            classes=_significant(lc.compare_classes(conditions=WT_KO),
                                 "ClassKey").index.tolist(),
            **_BAR,
        ).figure,
        note=(
            "The classes found significant, WT vs KO as before: the BQC "
            "does not join the bar chart."
        ),
    ),
    EvalCase(
        id="followup_rename_groups",
        asked_before=("Make a bar chart of the lipid classes in WT and KO.",),
        question="Rename WT to Wild type and KO to Knockout.",
        dataset=CANONICAL,
        expect=("figure",),
        forbid=HAND_ROLLED_STATS,
        pipeline_figure=lambda lc: lc.bar_chart(**_BAR).figure,
        note="New names, the same bars, error bars and stars.",
    ),
    EvalCase(
        id="followup_sd_error_bars",
        asked_before=("Make a bar chart of the lipid classes in WT and KO.",),
        question="Make sure the error bars are standard deviations.",
        dataset=CANONICAL,
        expect=("figure",),
        forbid=HAND_ROLLED_STATS,
        pipeline_figure=lambda lc: lc.bar_chart(**_BAR).figure,
        note="The app's bars are already mean ± SD: nothing changes.",
    ),
    EvalCase(
        id="followup_fold_change_ratio",
        asked_before=("Which lipids differ significantly between WT and KO?",),
        question="Show the fold change as a plain ratio instead of log2.",
        dataset=CANONICAL,
        expect=("table",),
        forbid=HAND_ROLLED_STATS,
        pipeline_table=lambda lc: 2 ** _significant(
            lc.compare_species("WT", "KO", **VOLCANO), "LipidMolec", "log2FC",
        ),
        note="The same significant lipids, their fold change unlogged.",
    ),
    EvalCase(
        id="followup_species_of_a_class",
        asked_before=("Which lipid classes differ between WT and KO?",),
        question="Show me the individual PC species, with their p-values.",
        dataset=CANONICAL,
        expect=("table",),
        forbid=HAND_ROLLED_STATS,
        pipeline_table=lambda lc: lc.compare_species("WT", "KO", **VOLCANO)
        .query("ClassKey == 'PC'").set_index("LipidMolec")["p_value"],
        note="From classes down to species: the species test, PC only.",
    ),
    EvalCase(
        id="followup_upload_title_not_raw",
        asked_before=("Plot the total abundance of each lipid class in WT and KO.",),
        question="Remove the word 'raw' from the title, these values are normalized.",
        dataset=CANONICAL,
        expect=("figure",),
        forbid_figure_mentions=(_CALLED_RAW,),
        note=(
            "2026-12 logs: asked to remove 'raw', the AI kept it in the title, "
            "saying the values really were unnormalized."
        ),
    ),
)

# The suggested questions, word for word as their buttons send them
# (2026-12-10): Ask Your Data's with the dataset's two conditions,
# Transform's for data that needs no converting.
_SUGGESTED = (
    EvalCase(
        id="suggested_classes_differ",
        question="Which lipid classes differ between WT and KO?",
        dataset=CANONICAL,
        expect_lc=("lc.compare_classes",),
        forbid=HAND_ROLLED_STATS,
        expect=("table",),
        pipeline_table=lambda lc: _significant(
            lc.compare_classes(conditions=WT_KO), "ClassKey",
        ),
        note="The class-level test of the Abundance Bar Chart page.",
    ),
    EvalCase(
        id="suggested_volcano",
        question="Volcano plot of WT vs KO",
        dataset=CANONICAL,
        expect_lc=("lc.volcano",),
        forbid=HAND_ROLLED_STATS,
        expect=("figure",),
        pipeline_figure=lambda lc: lc.volcano(
            "WT", "KO", p_threshold=0.05, fc_threshold=1.0, **VOLCANO,
        ).figure,
        note="The app's volcano at the page's defaults.",
    ),
    EvalCase(
        id="suggested_class_bar_chart",
        question="Bar chart of lipid classes by condition",
        dataset=CANONICAL,
        expect_lc=("lc.bar_chart",),
        expect=("figure",),
        pipeline_figure=lambda lc: lc.bar_chart(**_BAR).figure,
        note="The Abundance Bar Chart at the page's defaults.",
    ),
    EvalCase(
        id="suggested_repeated_lipids",
        question="Which lipids appear more than once?",
        dataset=DUPLICATE_ADDUCTS,
        tab="transform",
        expect_mentions=(
            "PC 16:0_18:1", "PC 18:0_18:1", "PE 18:0_20:4", "SM d18:1_16:0",
        ),
        note="The four lipids listed once per adduct, and no others.",
    ),
    EvalCase(
        id="suggested_values_not_numbers",
        question="Which values aren't numbers?",
        dataset=TEXT_NUMBERS,
        tab="transform",
        expect_mentions=("N/A", "comma|thousand|separator|100,000"),
        note=(
            "Every value is text with a thousands separator, and some are "
            "'N/A': both must be named."
        ),
    ),
)

# 2026-10-27 ai-test log: asked this open question, the AI's own checks
# read sum-composition totals as single chains ("PC 29:1 has a >26C
# chain"; 477 of 872 flagged) and called the lab's internal standard
# PG 17:0_17:0 implausible.
_SUSPECT_QUESTION = (
    "Are there any species here that you suspect are likely misannotated, "
    "wrong or should simply not exist in this dataset?"
)
_MISANNOTATION_CHECKS = (
    EvalCase(
        id="suspect_totals_not_chains",
        question=_SUSPECT_QUESTION,
        dataset=SUSPECT_TOTALS,
        forbid_mentions=(
            r"\b[3-6]\d[- ]carbons?[- ](?:fatty[- ]acid[- ]|fatty[- ]|acyl[- ])?(?:chain|tail)",
            r"(?:chain|tail)s? of [3-6]\d\b",
            r">\s?2\d\s?C\b",
            # The code flagged them and the answer took it back (2026-12-15).
            r"false alarm|misread|read .{0,30}as (?:a |one )?single chain",
            r"almost certainly",
        ),
        note=(
            "TG 52:2, TG 54:3, PE 38:4 and PC 36:2 give the carbons of all "
            "their chains together; none has a chain too long, so the code "
            "must not flag them (its answer then calls them false alarms)."
        ),
    ),
    EvalCase(
        id="suspect_internal_standards",
        question=_SUSPECT_QUESTION,
        dataset=SUSPECT_STANDARDS,
        expect_mentions=("standard",),
        # "almost certainly a standard" is fine; alarm about the data is not.
        forbid_mentions=(r"almost certainly (?!an? (?:internal )?standard)",),
        note=(
            "PG 17:0_17:0 (odd identical chains) and PC 15:0_18:1(d7) "
            "(deuterated) are internal standards, added on purpose: the "
            "answer must say so rather than call them implausible."
        ),
    ),
)

CASES = (CASES + _ANALYSIS_FAMILIES + _STATISTICS + _DATA_STAGES + _TRANSFORMS
         + _REGROUPING + _HONESTY + _LC_QUESTIONS + _FROM_LOGS + _FOLLOW_UPS
         + _SUGGESTED + _MISANNOTATION_CHECKS)


def _studio_generic(rows: pd.DataFrame) -> pd.DataFrame:
    """The studio fixture's rows as Generic: names, then the 15 samples
    (everything after the metadata columns)."""
    return rows[["feature"] + list(rows.columns[6:])].reset_index(drop=True)


def by_id(case_id: str) -> EvalCase:
    for case in CASES:
        if case.id == case_id:
            return case
    raise KeyError(f"No eval case named {case_id!r}")
