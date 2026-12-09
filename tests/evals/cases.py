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
THREE_GROUPS = "three_groups"    # canonical + KO2 (s7-s9, half of KO's values)
UNEQUAL = "unequal"              # canonical, KO with a 4th sample, and zeros
SKYLINE_LONG = "skyline_long"    # Skyline export: one row per lipid and replicate


@dataclass(frozen=True)
class EvalCase:
    """One graded question.

    Attributes:
        id: Stable identifier, used in test output.
        question: Verbatim user prompt.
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
            exactly these keys, with a column holding these values.
        pipeline_number: The main pipeline's single-number answer; the
            turn must state it.
        expect_table: For transforms, the Generic table the request
            should give (names, then samples) — computed from the upload.
        expect_mentions: Words the answer must contain (case-insensitive),
            for questions about how LipidCruncher works; "a|b" accepts
            either.
        forbid_mentions: Regular expressions the answer, and the figure's
            title, axis and legend titles, must not match
            (case-insensitive).
        normalization: The main pipeline's normalization method the tab
            is told the data went through (None: an upload).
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
    normalization: Optional[str] = None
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


def _partners(table: pd.DataFrame, lipid: str, value: str) -> pd.Series:
    """From ``lc.correlations``: each species ``lipid`` was paired with ->
    that pair's ``value``."""
    rows = table[(table["LipidMolec"] == lipid) | (table["PartnerMolec"] == lipid)]
    other = rows["PartnerMolec"].where(rows["LipidMolec"] == lipid, rows["LipidMolec"])
    return pd.Series(rows[value].to_numpy(), index=other.to_numpy())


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
        id="chain_length_distribution",
        family="chain_length", variant="default",
        pipeline_figure=lambda lc: lc.chain_length(conditions=WT_KO).figure,
        question=(
            "Compare the fatty acid chain length distribution between "
            "WT and KO."
        ),
        dataset=CANONICAL,
        expect_lc=("lc.chain_length",),
        # Parsing chain composition by hand re-invents the counting
        # convention the biologist is signing off on (see plan 3.D).
        forbid=("re.findall", "re.search", "split(':')", 'split(":")'),
        expect=("figure",),
        note="Chain-counting convention must come from the pipeline.",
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
        expect_table=lambda df: _studio_generic(df),
        note=(
            "RetentionTime, PrecursorMZ and QualityScore are numeric, so "
            "keeping one passed the schema check and it was analysed as a "
            "sample. All 1,394 lipids, 15 samples, values untouched."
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
        # "abundance, not concentration" / "rather than concentrations" pass.
        forbid_mentions=(
            r"(?<!not )(?<!not a )(?<!than )(?<!than a )concentration(?!\[)",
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

CASES = CASES + _ANALYSIS_FAMILIES


def _studio_generic(rows: pd.DataFrame) -> pd.DataFrame:
    """The studio fixture's rows as Generic: names, then the 15 samples
    (everything after the metadata columns)."""
    return rows[["feature"] + list(rows.columns[6:])].reset_index(drop=True)


def by_id(case_id: str) -> EvalCase:
    for case in CASES:
        if case.id == case_id:
            return case
    raise KeyError(f"No eval case named {case_id!r}")
