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
from typing import Callable, Optional, Tuple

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


# Analysis the pipeline already implements; writing it by hand means the
# answer can silently disagree with what the app reports for the same data.
HAND_ROLLED_STATS = (
    "ttest_ind", "ttest_rel", "mannwhitneyu",
    "multipletests", "fdr_", "bonferroni",
)


CASES = (
    # ---- Mined from real preview failures (2026-07-27/28) --------------
    EvalCase(
        id="top10_significant",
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
        question="Make a volcano plot comparing WT and KO.",
        dataset=CANONICAL,
        expect_lc=("lc.volcano",),
        forbid=HAND_ROLLED_STATS,
        expect=("figure",),
        note="Should reuse the app's volcano, not scatter it by hand.",
    ),
    EvalCase(
        id="chain_length_distribution",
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


def _studio_generic(rows: pd.DataFrame) -> pd.DataFrame:
    """The studio fixture's rows as Generic: names, then the 15 samples
    (everything after the metadata columns)."""
    return rows[["feature"] + list(rows.columns[6:])].reset_index(drop=True)


def by_id(case_id: str) -> EvalCase:
    for case in CASES:
        if case.id == case_id:
            return case
    raise KeyError(f"No eval case named {case_id!r}")
