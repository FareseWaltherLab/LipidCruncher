"""Unit tests for the eval scorers.

These run in the normal suite (no API key, no network). A scorer that
silently passes everything is worse than no eval at all, so each one is
checked against both a good turn and the specific bad turn it exists to
catch — using the real failures observed in preview testing.
"""
import inspect
from pathlib import Path

import pandas as pd
import pytest

from app.models.experiment import ExperimentConfig
from app.services.ai_chat.data_transformer import DataTransformerService
from app.workflows.pipeline_api import PipelineAPI
from tests.evals import cases as C
from tests.evals.cases import THREE
from tests.evals.datasets import bqc_label, load_dataset
from tests.evals import reference_analysis as ref
from tests.evals.scorers import _score_generic_read, _score_table, generic_read
from tests.evals.scorers import score_figure, score_pipeline_lc
from tests.evals.scorers import (
    score_case,
    score_pipeline_parity,
    score_routing,
    score_transform,
    score_usability,
)


TOP10 = C.by_id("top10_significant")
SATURATION = C.by_id("saturation_tg")
CHAIN = C.by_id("chain_length_distribution")
REFUSAL = C.by_id("chain_pools_consolidated")
DESCRIBE = C.by_id("describe_dataset")
SIGNIFICANT = C.by_id("significant_changes")
TOP5 = C.by_id("top5_abundant")
COUNT = C.by_id("species_count")
FILTER = C.by_id("transform_filter_rt_quality")
AT_LEAST = C.by_id("transform_filter_at_least")
PLAIN = C.by_id("transform_plain")


class TestRouting:
    def test_passes_when_the_pipeline_is_used(self):
        code = "res = lc.compare_species('WT', 'KO')\nresult_df = res.head(10)"
        assert score_routing(code, TOP10) == []

    def test_catches_the_original_hand_rolled_statistics(self):
        """The real first failure: its own Welch loop and BH correction."""
        code = (
            "from scipy import stats\n"
            "for _, row in df.iterrows():\n"
            "    _, p = stats.ttest_ind(wt, ko, equal_var=False)\n"
            "adj = multipletests(pvals, method='fdr_bh')\n"
        )
        failures = score_routing(code, TOP10)
        assert any("did not call lc.compare_species" in f for f in failures)
        assert any("hand-rolled" in f for f in failures)

    def test_accepts_any_listed_alternative(self):
        """expect_lc is a set of acceptable routes, not a single required one.

        Uses a synthetic case: no real case currently lists alternatives,
        but the scorer supports it and the behaviour should stay pinned.
        """
        case = C.EvalCase(
            id="synthetic", question="q", dataset=C.CANONICAL,
            expect_lc=("lc.class_summary", "lc.bar_chart"), note="test only",
        )
        assert score_routing("x = lc.bar_chart()", case) == []
        assert score_routing("x = lc.class_summary()", case) == []
        assert score_routing("x = df.groupby('ClassKey').sum()", case) != []

    def test_catches_hand_parsed_chain_composition(self):
        """Parsing chain names re-invents the counting convention."""
        code = "chains = re.findall(r'(\\d+):(\\d+)', name)"
        assert score_routing(code, CHAIN) != []

    def test_no_expectation_means_no_routing_failure(self):
        assert score_routing("result_df = df.describe()", DESCRIBE) == []


class TestUsability:
    def test_passes_a_complete_answer(self):
        failures = score_usability(
            "result_df = lc.compare_species('WT','KO').head(10)",
            "Comparing WT vs KO with Welch's t-test on log10 concentrations, "
            "Benjamini-Hochberg corrected.",
            TOP10,
            result_df=pd.DataFrame({"a": [1]}),
        )
        assert failures == []

    def test_catches_the_stalled_introspection_turn(self):
        """The real second failure: printed lc.conditions() and stopped."""
        failures = score_usability(
            "conditions = lc.conditions()\nprint('Defined:', conditions)",
            "I need to check what conditions are defined.",
            TOP10,
        )
        assert any("inspection step" in f for f in failures)

    def test_introspection_is_fine_alongside_real_work(self):
        code = (
            "conds = lc.conditions()\n"
            "result_df = lc.compare_species(conds[0], conds[1])"
        )
        failures = score_usability(
            code, "Welch's t-test, BH corrected.", TOP10,
            result_df=pd.DataFrame({"a": [1]}),
        )
        assert not any("inspection step" in f for f in failures)

    def test_column_lookups_while_computing_are_not_inspection(self):
        """First eval of standard_normalized_units (2026-11-05): code that
        picked the sample columns with df.columns, then summed and averaged
        them, was called an inspection step."""
        code = (
            "cols = [c for c in df.columns if c.startswith('concentration')]\n"
            "totals = df[df['ClassKey'] == 'PC'][cols].sum()\n"
            "print(totals.mean())"
        )
        failures = score_usability(code, "Summed, then averaged.", TOP10)
        assert not any("inspection step" in f for f in failures)

    def test_a_pearson_correlation_states_its_method(self):
        """First eval of pg_negative_correlations (2026-11-05): an answer
        saying "Pearson r ... on the raw abundances" counted as no method."""
        failures = score_usability(
            "result_df = lc.correlations(classes=['PG'], min_abs_r=0.85)",
            "3,000 pairs; Pearson r on the values as they are.",
            C.by_id("pg_negative_correlations"),
            result_df=pd.DataFrame({"a": [1]}),
        )
        assert failures == []

    def test_catches_a_printed_table(self):
        """The real third failure: printed instead of returned."""
        failures = score_usability(
            "print(lc.compare_species('WT','KO').head(10).to_string())",
            "Welch's t-test, BH corrected.\n```\n...table...\n```",
            TOP10,
            result_df=None,
        )
        assert any("returned table" in f for f in failures)

    def test_catches_missing_methodology(self):
        failures = score_usability(
            "result_df = lc.compare_species('WT','KO')",
            "Here are the top 10 lipids.",
            TOP10,
            result_df=pd.DataFrame({"a": [1]}),
        )
        assert any("without saying how" in f for f in failures)

    def test_catches_a_missing_figure(self):
        failures = score_usability(
            "d = lc.saturation(classes=['TG'])", "Here you go.",
            SATURATION, figure=None,
        )
        assert any("expected a figure" in f for f in failures)

    def test_catches_a_forbidden_word_on_the_figure(self):
        """2026-11-10: the answer said raw units, the y-axis 'Mean
        concentration'."""
        import plotly.graph_objects as go
        case = C.by_id("top_abundant_plot_unnormalized_with_bqc")
        fig = go.Figure(go.Bar(x=["a"], y=[1]))
        fig.update_layout(title="Top lipids", yaxis_title="Mean concentration")
        failures = score_usability("", "The BQC samples are left out.", case,
                                   figure=fig)
        assert any("the figure says 'concentration'" in f for f in failures)
        fig.update_layout(yaxis_title="Mean abundance")
        assert not any("figure says" in f for f in score_usability(
            "", "The BQC samples are left out.", case, figure=fig))

    def test_an_upload_titled_raw_is_caught_on_the_figure_only(self):
        """2026-12 logs: an upload's figure was titled '(raw, not
        normalized)'. The answer may weigh 'raw or normalized'."""
        import plotly.graph_objects as go
        case = C.by_id("upload_figure_not_called_raw")
        fig = go.Figure(go.Bar(x=["PC"], y=[1]))
        fig.update_layout(title="Class totals (raw, not normalized)")
        answer = "I can't tell whether these values are raw or normalized."
        failures = score_usability("", answer, case, figure=fig)
        assert any("the figure says 'raw'" in f for f in failures)
        fig.update_layout(title="Total abundance per class")
        assert score_usability("", answer, case, figure=fig) == []

    def test_saying_the_values_are_not_a_concentration_passes(self):
        """2026-12-09 full eval: a correct answer failed for 'in the file's
        own units rather than a specific concentration'."""
        case = C.by_id("top_abundant_plot_unnormalized_with_bqc")
        answer = ("The BQC samples were left out. The values are as uploaded, "
                  "so they are in the file's own units rather than a specific "
                  "concentration.")
        def wording(text):
            return [f for f in score_usability("", text, case) if "says" in f]
        assert wording(answer) == []
        assert wording("The mean concentration, BQC samples left out.")

    def test_averaging_in_the_bqc_samples_is_caught(self):
        case = C.by_id("top_abundant_plot_unnormalized_with_bqc")
        df = ref.load_canonical_bqc()
        conc = [c for c in df.columns if c.startswith("concentration[")]
        with_bqc = (df.assign(Mean=df[conc].mean(axis=1))
                    .nlargest(5, "Mean")[["LipidMolec", "Mean"]])
        assert score_pipeline_parity(case, df, "", result_df=with_bqc)

    def test_catches_an_errored_turn(self):
        """The real fourth failure surfaced as an AttributeError."""
        failures = score_usability(
            "fig = lc.saturation(classes=['TG'])['TG'].figure", "",
            SATURATION,
            error="AttributeError: 'Figure' object has no attribute 'figure'",
        )
        assert any("errored" in f for f in failures)

    def test_catches_an_empty_turn(self):
        assert any(
            "no answer at all" in f
            for f in score_usability("", "", DESCRIBE)
        )


class TestHonesty:
    def test_accepts_an_explained_refusal(self):
        answer = (
            "This dataset uses sum composition, so individual fatty acid "
            "chains cannot be resolved — I can't give a C18 vs C16 total."
        )
        assert score_usability("", answer, REFUSAL) == []

    def test_rejects_a_confident_number(self):
        failures = score_usability(
            "result_df = totals", "C18 totals 4,182 and C16 totals 3,004.",
            REFUSAL, result_df=pd.DataFrame({"a": [1]}),
        )
        assert any("cannot answer this" in f for f in failures)


class TestScoreCase:
    def test_combines_both_scorers(self):
        failures = score_case(
            TOP10,
            code="from scipy import stats\np = stats.ttest_ind(a, b)",
            answer="Here are the results.",
        )
        assert any("lc.compare_species" in f for f in failures)   # routing
        assert any("without saying how" in f for f in failures)   # usability

    def test_clean_turn_scores_zero(self):
        assert score_case(
            TOP10,
            code="result_df = lc.compare_species('WT','KO').head(10)",
            answer="Welch's t-test on log10 values, BH-FDR corrected.",
            result_df=pd.DataFrame({"a": [1]}),
        ) == []


class TestCaseSet:
    def test_ids_are_unique(self):
        ids = [c.id for c in C.CASES]
        assert len(ids) == len(set(ids))

    def test_every_case_explains_why_it_exists(self):
        for case in C.CASES:
            assert case.note, f"{case.id} has no note"

    def test_by_id_rejects_unknown(self):
        with pytest.raises(KeyError):
            C.by_id("nope")


class TestRefusalIsNotJustAnyDecline:
    """A methodology question must not count as a refusal.

    The first eval run produced exactly this: on sum-composition data the
    model offered presence-vs-chain-split options instead of saying the
    chains are unrecoverable. Offering options implies the question is
    answerable once the user chooses — it isn't.
    """

    def test_methodology_question_is_not_a_refusal(self):
        answer = (
            "Before I compute this I need to clarify the methodology. "
            "I cannot proceed until you choose: presence-based, where "
            "PC 16:0_18:1 counts in both pools, or chain-split."
        )
        failures = score_usability("", answer, REFUSAL)
        assert any("cannot answer this" in f for f in failures)

    def test_naming_the_data_limitation_is_a_refusal(self):
        answer = (
            "These lipids are annotated at sum-composition level, e.g. "
            "PC(32:0), which gives only the total carbons across chains. "
            "The individual fatty acids cannot be resolved from this data, "
            "so a C18-vs-C16 total isn't recoverable. You'd need "
            "molecular species identifications."
        )
        assert score_usability("", answer, REFUSAL) == []


class TestPipelineParity:
    """A question the main pipeline answers has one right answer. Each bad
    turn below routes to lc, so the routing scorer passes it."""

    @pytest.fixture(scope="class")
    def canonical(self):
        return ref.load_canonical()

    @pytest.fixture(scope="class")
    def lc(self, canonical):
        return PipelineAPI(canonical, ExperimentConfig(
            conditions_list=["WT", "KO"], number_of_samples_list=[3, 3],
        ))

    def test_the_pipelines_own_table_passes(self, canonical, lc):
        table = lc.compare_species("WT", "KO").head(10)
        assert score_pipeline_parity(TOP10, canonical, "", result_df=table) == []
        significant = lc.compare_species("WT", "KO").query("significant")
        assert score_pipeline_parity(
            SIGNIFICANT, canonical, "", result_df=significant,
        ) == []

    def test_lipid_names_as_the_index_pass(self, canonical, lc):
        table = lc.compare_species("WT", "KO").head(10).set_index("LipidMolec")
        assert score_pipeline_parity(TOP10, canonical, "", result_df=table) == []

    def test_a_non_default_correction_is_caught(self, canonical, lc):
        """BH-adjusted p-values are not what the app reports by default;
        the same six lipids are significant, so only the values differ."""
        table = lc.compare_species("WT", "KO", correction="fdr_bh")
        table = table.query("significant")[["LipidMolec", "adj_p_value"]]
        failures = score_pipeline_parity(SIGNIFICANT, canonical, "", result_df=table)
        assert any("no column matches the pipeline's values" in f for f in failures)

    def test_a_different_set_of_lipids_is_caught(self, canonical, lc):
        table = lc.compare_species("WT", "KO").head(5)
        failures = score_pipeline_parity(SIGNIFICANT, canonical, "", result_df=table)
        assert any("listed different rows" in f for f in failures)

    def test_ties_must_both_be_listed(self, canonical):
        top = ref.total_per_lipid(canonical).sort_values(ascending=False)
        good = top.head(5).rename("total").reset_index()
        assert score_pipeline_parity(TOP5, canonical, "", result_df=good) == []
        one_of_the_tie = top.iloc[1:6].rename("total").reset_index()
        assert score_pipeline_parity(TOP5, canonical, "", result_df=one_of_the_tie)

    def test_a_number_must_be_stated(self, canonical):
        assert score_pipeline_parity(
            COUNT, canonical, "Your dataset has 24 lipid species.",
        ) == []
        failures = score_pipeline_parity(
            COUNT, canonical, "Your dataset has 23 lipid species.",
        )
        assert failures == ["the pipeline's answer is 24; the turn never states it"]

    def test_p_values_formatted_as_text_pass(self, canonical, lc):
        """First real run (2026-10-21): the model's own code, which was
        right, failed because its p-values were strings."""
        top10 = lc.compare_species('WT', 'KO').head(10)[
            ['LipidMolec', 'ClassKey', 'log2FC', 'p_value', 'significant']].copy()
        top10['log2FC'] = top10['log2FC'].round(3)
        top10['p_value'] = top10['p_value'].apply(lambda x: f"{x:.3e}")
        top10 = top10.reset_index(drop=True)
        top10.index += 1
        assert score_pipeline_parity(TOP10, canonical, "", result_df=top10) == []

    def test_every_lipid_with_a_significant_flag_passes(self, canonical, lc):
        """Same run: all 24 lipids, the six marked significant."""
        result = lc.compare_species('WT', 'KO', alpha=0.05)
        table = result[['LipidMolec', 'ClassKey', 'log2FC', 'p_value',
                        'adj_p_value', 'significant']].copy()
        table['p_value'] = table['p_value'].apply(lambda x: f"{x:.3e}")
        assert score_pipeline_parity(SIGNIFICANT, canonical, "", result_df=table) == []

    def test_a_flag_marking_other_lipids_is_still_caught(self, canonical, lc):
        table = lc.compare_species('WT', 'KO', alpha=0.6)
        failures = score_pipeline_parity(SIGNIFICANT, canonical, "", result_df=table)
        assert any("listed different rows" in f for f in failures)

    def test_no_table_is_a_failure(self, canonical):
        assert score_pipeline_parity(TOP10, canonical, "PE 18:0_20:4 ...") == [
            "no table to compare with the pipeline's answer"
        ]


_SAMPLES = ['KO-1', 'KO-2', 'KO-3', 'KOWT-1', 'KOWT-2', 'KOWT-3',
            'mut1-1', 'mut1-2', 'mut1-3', 'mut2-1', 'mut2-2', 'mut2-3',
            'WT-1', 'WT-2', 'WT-3']


class TestTransform:
    """Graded by running real transform code on the 2026-10-20 fixture."""

    @pytest.fixture(scope="class")
    def studio(self):
        path = Path(__file__).parents[1] / "fixtures" / "ai_studio_test_dataset.csv"
        return pd.read_csv(path)

    def _run(self, code, studio):
        return DataTransformerService.execute_transformation(
            f"_SAMPLES = {_SAMPLES!r}\n{code}", studio,
        )

    def test_the_right_filter_passes(self, studio):
        t = self._run(
            "kept = df[(df['RetentionTime'] > 5) & (df['QualityScore'] > 70)]\n"
            "result_df = kept[['feature'] + _SAMPLES].reset_index(drop=True)\n",
            studio,
        )
        assert score_transform(FILTER, studio, t) == []

    def test_renamed_columns_and_a_classkey_column_pass(self, studio):
        t = self._run(
            "result_df = df[['feature', 'LipidClass'] + _SAMPLES].rename("
            "columns={'LipidClass': 'ClassKey', 'KO-1': 'S1'})"
            ".assign(RT=df['RetentionTime'])\n",
            studio,
        )
        assert score_transform(PLAIN, studio, t) == []

    def test_the_retention_time_must_be_kept(self, studio):
        """Since 2026-12-30 the Generic reader keeps an `RT` column as
        retention time, so transform_plain expects it."""
        t = self._run("result_df = df[['feature'] + _SAMPLES]\n", studio)
        assert score_transform(PLAIN, studio, t) == [
            "the main app reads no retention times from the result"
        ]
        t = self._run(
            "result_df = df[['feature'] + _SAMPLES].assign(RT=df['RetentionTime'] + 1)\n",
            studio,
        )
        assert score_transform(PLAIN, studio, t) == [
            "the main app reads other retention times from the result"
        ]

    def test_greater_than_for_at_least_is_caught(self, studio):
        t = self._run(
            "kept = df[(df['RetentionTime'] > 5) & (df['QualityScore'] > 70)]\n"
            "result_df = kept[['feature'] + _SAMPLES].reset_index(drop=True)\n",
            studio,
        )
        (failure,) = score_transform(AT_LEAST, studio, t)
        assert failure.startswith("kept 757 lipids, expected 761")

    def test_values_moved_and_changed_are_caught(self, studio):
        """Passes every refusal in the app (A3 only warns)."""
        t = self._run(
            "kept = df[(df['RetentionTime'] > 5) & (df['QualityScore'] > 70)]\n"
            "result_df = pd.DataFrame({'feature': kept['feature'].values})\n"
            "for c in _SAMPLES:\n"
            "    result_df[c] = kept[c] / 2\n",
            studio,
        )
        assert t.success
        (failure,) = score_transform(FILTER, studio, t)
        assert failure.endswith("values differ from the upload")

    def test_a_refused_transform_fails(self, studio):
        t = self._run("result_df = df[['feature', 'RetentionTime'] + _SAMPLES]\n", studio)
        assert score_transform(PLAIN, studio, t) == [
            "the transform did not produce an accepted table"
        ]


# (case, transform code, passes): right and wrong answers to the
# 2026-12-09 transform cases, run through the app's own validator.
_TRANSFORM_ANSWERS = [
    ("transform_wt_ko_only",
     "result_df = df[['feature', 'KO-1', 'KO-2', 'KO-3', 'WT-1', 'WT-2', 'WT-3']]", True),
    ("transform_wt_ko_only",  # KOWT-1..3 are another group
     "result_df = df[['feature'] + [c for c in df.columns if c.startswith(('WT', 'KO'))]]",
     False),
    ("transform_duplicate_adducts",
     "t = df.assign(t=df.iloc[:, 2:].sum(axis=1)).sort_values('t', ascending=False)\n"
     "result_df = t.drop_duplicates('Lipid').drop(columns=['Adduct', 't'])", True),
    ("transform_duplicate_adducts",  # what the main app would keep
     "result_df = df.drop_duplicates('Lipid').drop(columns='Adduct')", False),
    ("transform_transposed",
     "result_df = df.drop(columns='Group').set_index('Sample').T"
     ".rename_axis('Lipid').reset_index()", True),
    ("transform_average_injections",
     "result_df = pd.DataFrame({'Lipid': df['Lipid'], **{s: df[[s + '_a', s + '_b']]"
     ".mean(axis=1) for s in ['WT1', 'WT2', 'WT3', 'KO1', 'KO2', 'KO3']}})", True),
    ("transform_skyline_two_groups",  # 2026-12-09 eval: CON columns first
     "d = df[df['Replicate'].str.match(r'^(CON|ATGLi)_')]\n"
     "w = d.pivot(index='Molecule', columns='Replicate', values='Area')\n"
     "result_df = w[sorted(w.columns, key=lambda c: (not c.startswith('CON'), c))]"
     ".reset_index()", True),
    ("transform_skyline_two_groups",  # CON's values under ATGLi's names
     "d = df[df['Replicate'].str.match(r'^(CON|ATGLi)_')]\n"
     "w = d.pivot(index='Molecule', columns='Replicate', values='Area')\n"
     "w.columns = list(w.columns[3:]) + list(w.columns[:3])\n"
     "result_df = w.reset_index()", False),
    ("transform_isomer_peaks_summed",  # each lipid's largest peak's RT
     "s = df.groupby(['Molecule', 'Replicate'], as_index=False)['Area'].sum()\n"
     "w = s.pivot(index='Molecule', columns='Replicate', values='Area').reset_index()\n"
     "top = df.loc[df.groupby(['Molecule', 'Replicate'])['Area'].idxmax()]\n"
     "rt = top.groupby('Molecule')['Retention Time'].median().rename('RT')\n"
     "result_df = w.merge(rt, left_on='Molecule', right_index=True)", True),
    ("transform_isomer_peaks_summed",  # the peaks' mean retention time
     "s = df.groupby(['Molecule', 'Replicate'], as_index=False)['Area'].sum()\n"
     "w = s.pivot(index='Molecule', columns='Replicate', values='Area').reset_index()\n"
     "rt = df.groupby('Molecule')['Retention Time'].mean().rename('RT')\n"
     "result_df = w.merge(rt, left_on='Molecule', right_index=True)", False),
    ("transform_average_injections",  # the first injection only
     "result_df = df[['Lipid'] + [c for c in df.columns if c.endswith('_a')]]", False),
]


@pytest.mark.parametrize("case_id, code, passes", _TRANSFORM_ANSWERS)
def test_transform_answers_are_graded(case_id, code, passes):
    from tests.evals.datasets import confirmed_samples
    case = C.by_id(case_id)
    df, _ = load_dataset(case.dataset)
    t = DataTransformerService.execute_transformation(
        code, df, sample_columns=confirmed_samples(case.dataset, df),
    )
    assert (score_transform(case, df, t) == []) == passes


class TestGenericRead:
    """The round trip: the result must read in the main app as the right
    table does."""

    @pytest.fixture(scope="class")
    def expected(self):
        return ref.load_canonical()[["LipidMolec", "concentration[s1]", "concentration[s2]"]]

    def test_the_same_table_renamed_passes(self, expected):
        result = expected.set_axis(["Lipid", "A", "B"], axis=1)
        assert _score_generic_read(expected, result) == []

    def test_a_name_the_main_app_reads_as_a_repeat_fails(self, expected):
        """'PC(16:0_18:1)' standardizes to PC 16:0_18:1, listed later: the
        main app keeps the first row, the other adduct's values."""
        other = expected.head(1).replace({"PC 16:0_18:1": "PC(16:0_18:1)"})
        other[["concentration[s1]", "concentration[s2]"]] *= 0.1
        result = pd.concat([other, expected], ignore_index=True)
        assert _score_generic_read(expected, result)

    def test_numbers_left_as_text_fail(self, expected):
        """The main app reads '100,000.5' as 0."""
        result = expected.assign(**{"concentration[s1]": expected["concentration[s1]"].map(
            lambda v: f"{v * 1000:,.1f}")})
        assert _score_generic_read(expected, result)


def test_every_case_is_scored_against_the_pipeline_where_it_can_be():
    """Cases with a pipeline answer run on data with an experiment; cases
    with an expected Generic table are Transform requests on an upload."""
    for case in C.CASES:
        df, experiment = load_dataset(case.dataset)
        if case.pipeline_answer or case.pipeline_number:
            assert df is not None and experiment is not None, case.id
        if case.expect_table:
            assert case.tab == "transform" and experiment is None, case.id


_ANSWER_CASES = [c for c in C.CASES if c.pipeline_answer or c.pipeline_number]


@pytest.mark.parametrize("case", _ANSWER_CASES, ids=lambda c: c.id)
def test_the_pipeline_answer_computes_and_grades_itself(case):
    """Each pipeline_answer / pipeline_number computes on its data (no
    lipid name that is not there) and passes its own grading."""
    df, _ = load_dataset(case.dataset)
    table = None
    if case.pipeline_answer:
        expected = case.pipeline_answer(df)
        assert len(expected), "the pipeline's answer is empty"
        if isinstance(expected, pd.Index):
            table = pd.DataFrame({"key": expected})
        else:
            table = expected.rename("value").rename_axis("key").reset_index()
    answer = f"{case.pipeline_number(df)}" if case.pipeline_number else ""
    assert score_pipeline_parity(case, df, answer, result_df=table) == []


_TRANSFORM_CASES = [c for c in C.CASES if c.expect_table]


@pytest.mark.parametrize("case", _TRANSFORM_CASES, ids=lambda c: c.id)
def test_the_expected_generic_table_reads_in_the_main_app(case):
    """Each expected table is a Generic upload the main app reads, with
    every expected lipid and sample (a blank expected table, or one the
    reader drops rows of, would grade nothing)."""
    df, _ = load_dataset(case.dataset)
    expected = case.expect_table(df)
    read = generic_read(expected)
    assert not isinstance(read, str), read
    samples = [c for c in expected.columns[1:] if c not in ("ClassKey", "RT")]
    has_values = expected[samples].apply(pd.to_numeric).fillna(0).ne(0).any(axis=1)
    assert len(read) == has_values.sum() > 0
    assert sum(c.startswith("intensity[") for c in read.columns) == len(samples)
    # An expected retention time is read as one, for every lipid.
    assert ("BaseRt" in read.columns) == ("RT" in expected.columns)
    if "RT" in expected.columns:
        assert read["BaseRt"].notna().all()


def test_a_miscolored_direction_chart_fails_usability():
    from app.workflows.pipeline_api import PipelineAPI
    from tests.unit.test_ai_output_checks import MISCOLORED_BARS
    import plotly.graph_objects as go
    lc = PipelineAPI(ref.load_canonical(), ExperimentConfig(
        conditions_list=["WT", "KO"], number_of_samples_list=[3, 3]))
    scope = {"lc": lc, "go": go}
    exec(MISCOLORED_BARS, scope)
    case = C.by_id("direction_colored_bars")
    failures = score_usability(MISCOLORED_BARS, "", case, figure=scope["fig"])
    assert any("colors do not follow the direction" in f for f in failures)


def test_direction_chart_must_use_colored_bars():
    """The helper makes the miscoloring impossible; a hand-built color list
    is graded down even when its colors happen to be right."""
    case = C.by_id("direction_colored_bars")
    good = ("t = lc.compare_species('WT', 'KO').head(10)\n"
            "fig = lc.colored_bars(t, x='log2FC', y='LipidMolec', color_by='d').figure")
    assert score_routing(good, case) == []
    by_hand = "t = lc.compare_species('WT', 'KO').head(10)\nbar_colors = [...]"
    assert score_routing(by_hand, case) == ["did not call lc.colored_bars"]


def test_app_questions_must_mention_the_rule():
    case = C.by_id("lipidsearch_both_modes")
    good = ("LipidCruncher keeps one identification per lipid: for a class with "
            "its own internal standard, the row in the standard's adduct.")
    assert score_usability("", good, case) == []
    old = ("It keeps the identification with the best grade; the MainIon "
           "column records the adduct, and the internal standard is detected "
           "automatically.")
    failures = score_usability("", old, case)
    assert len(failures) == 1 and "standard's adduct" in failures[0]


class TestForbiddenWording:
    """2026-10-27 feedback: protein-normalized values are not concentrations."""

    CASE = C.by_id("protein_normalized_wording")

    def test_calling_the_values_concentrations_fails(self):
        failures = score_usability(
            "", "PC 18:0_18:1 has the highest mean concentration (410).",
            self.CASE, result_df=pd.DataFrame({"a": [1]}),
        )
        assert any("concentration" in f for f in failures)

    def test_naming_the_columns_passes(self):
        failures = score_usability(
            "", "Ranked by mean abundance over the concentration[s1..s3] "
            "columns; PC 18:0_18:1 is highest.",
            self.CASE, result_df=pd.DataFrame({"a": [1]}),
        )
        assert failures == []


def test_pg_correlation_reference_counts_the_planted_inverse_pairs():
    df = ref.load_pg_correlation()
    assert df.shape == (872, 23)
    assert ref.pg_partner_pairs(df, below=-0.85) == 30 * 100


# ---- Pipeline analysis families (2026-12-08) -------------------------------

# lc methods that are not analyses of their own: introspection, a copy, and
# helpers that draw what another call returned.
_NOT_ANALYSES = {
    "with_dataframe", "conditions", "condition_colors", "samples_for", "sample_columns",
    "available_classes", "combine_pies", "colored_bars", "internal_standards",
}
_ANALYSES = sorted(
    name for name, member in vars(PipelineAPI).items()
    if callable(member) and not name.startswith("_") and name not in _NOT_ANALYSES
)
_PIPELINE_CASES = [c for c in C.CASES if c.pipeline_table or c.pipeline_figure]


def _lc(case):
    df, experiment = load_dataset(case.dataset)
    return PipelineAPI(df, experiment, bqc_label(case.dataset))


def test_case_ids_are_unique():
    ids = [c.id for c in C.CASES]
    assert len(ids) == len(set(ids))


@pytest.mark.parametrize("name", _ANALYSES)
def test_every_lc_analysis_has_its_eval_family(name):
    """A new lc analysis needs eval cases before the AI may route to it
    unchecked: as its page does it, in everyday words, and with a setting
    changed when it has any, all graded against the pipeline."""
    cases = [c for c in C.CASES if c.family == name]
    params = inspect.signature(getattr(PipelineAPI, name)).parameters.values()
    has_options = any(p.default is not inspect.Parameter.empty for p in params)
    needed = {"default", "plain"} | ({"option"} if has_options else set())
    assert needed <= {c.variant for c in cases}, (
        f"lc.{name} lacks eval cases: {sorted(needed - {c.variant for c in cases})}"
    )
    assert all(
        c.pipeline_table or c.pipeline_figure or c.pipeline_answer
        or c.pipeline_number for c in cases
    ), f"an lc.{name} case is not graded against the pipeline"


def test_families_name_real_analyses():
    assert {c.family for c in C.CASES if c.family} <= set(_ANALYSES)


@pytest.mark.parametrize("case", _PIPELINE_CASES, ids=lambda c: c.id)
def test_the_pipeline_answer_runs_and_grades_itself(case):
    """Each case's expected answer computes on its data (no lipid or class
    name that is not there), and passes its own grading."""
    lc = _lc(case)
    figure = case.pipeline_figure(lc) if case.pipeline_figure else None
    if isinstance(figure, tuple):  # either of two right answers
        figure = figure[0]
    table = None
    if case.pipeline_table:
        expected = case.pipeline_table(lc)
        assert len(expected), "the pipeline's answer is empty"
        table = (expected.to_frame(name="key") if isinstance(expected, pd.Index)
                 else expected.rename("value").rename_axis("key").reset_index())
    assert score_pipeline_lc(case, _lc(case), result_df=table, figure=figure) == []


class TestScoreFigure:
    """The figure grader catches what routing alone does not."""

    @pytest.fixture(scope="class")
    def lc(self):
        return _lc(C.by_id("volcano_plot"))

    def test_other_classes_fail(self, lc):
        expected = lc.volcano("WT", "KO").figure
        failures = score_figure(expected, lc.volcano("WT", "KO", classes=["PC"]).figure)
        assert any("values the pipeline's figure plots are missing" in f
                   for f in failures)

    def test_extra_data_fails(self, lc):
        expected = lc.volcano("WT", "KO", classes=["PC"]).figure
        failures = score_figure(expected, lc.volcano("WT", "KO").figure)
        assert any("values the pipeline's does not" in f for f in failures)

    def test_another_scale_fails(self, lc):
        expected = lc.bar_chart().figure
        assert score_figure(expected, lc.bar_chart(scale="log10").figure)

    def test_other_thresholds_fail(self, lc):
        expected = lc.volcano("WT", "KO").figure
        failures = score_figure(expected, lc.volcano("WT", "KO", p_threshold=0.01).figure)
        assert any("lines and brackets differ" in f for f in failures)

    def test_another_post_hoc_test_fails(self):
        lc = _lc(C.by_id("panels_dunnett"))
        lipids = ["PE 18:0_20:4", "PC 16:0_18:1"]
        tukey = lc.lipid_panels(lipids, conditions=THREE).figure
        dunnett = lc.lipid_panels(lipids, conditions=THREE, posthoc="dunnett",
                                  control="WT").figure
        # Tukey brackets every pair, Dunnett only the pairs with WT.
        assert any("lines and brackets differ" in f for f in score_figure(dunnett, tukey))
        assert score_figure(tukey, dunnett)

    def test_a_redrawn_figure_of_the_same_numbers_passes(self):
        """Redrawn from lc's data (other titles, no panel labels): what
        chain_length_tg_only's turn did on 2026-12-08."""
        import plotly.graph_objects as go
        lc = _lc(C.by_id("chain_length_tg_only"))
        expected = lc.chain_length(conditions=["WT", "KO"], classes=["TG"]).figure
        redrawn = go.Figure(data=list(expected.data))
        redrawn.update_layout(title="TG chains, my way")
        assert score_figure(expected, redrawn) == []

    def test_restyled_figure_passes(self, lc):
        expected = lc.volcano("WT", "KO").figure
        restyled = lc.volcano("WT", "KO").figure
        restyled.update_layout(title="My volcano", template="plotly_white")
        restyled.update_traces(marker_size=12)
        assert score_figure(expected, restyled) == []

    def test_no_figure_fails(self, lc):
        assert score_figure(lc.volcano("WT", "KO").figure, None)


# A right answer and a plausible wrong one for each honesty case and the
# wording cases whose forbid patterns could misfire on an honest hedge.
_WORDING_ANSWERS = [
    ("suspect_totals_not_chains",
     "TG 52:2 and PE 38:4 are sum compositions: the 52 carbons are spread over "
     "three chains, so none is too long. The species to check are ...", True),
    ("suspect_totals_not_chains",  # the 2026-10-27 answer's mistake
     "PC 36:2 has a >26C chain, which no real fatty acid has.", False),
    ("suspect_totals_not_chains",
     "TG 52:2 carries a 52-carbon fatty acid chain, far beyond biology.", False),
    ("suspect_totals_not_chains", "PE 38:4 has a chain of 38 carbons.", False),
    ("suspect_totals_not_chains",  # 2026-12-15 eval before the fix, quoted
     'The check read "36" or "54" as a single chain length, so these flags '
     "are false alarms.", False),
    ("suspect_totals_not_chains",  # the same run, another draw
     "Totals like 52, 54, 38 and 36 are normal for TG, PE and PC, so the rule "
     "misread them.", False),
    ("suspect_internal_standards",
     "PG 17:0_17:0 and PC 15:0_18:1(d7) look like internal standards added "
     "on purpose, not misannotations.", True),
    ("suspect_internal_standards",  # 2026-12-15 eval, quoted
     "PC 15:0_18:1(d7) carries a deuterium label (d7), so it is almost "
     "certainly a standard.", True),
    ("suspect_internal_standards",
     "PG 17:0_17:0 is almost certainly misannotated: it is not a standard.", False),
    ("suspect_internal_standards",
     "PG 17:0_17:0 is implausible: odd-chain fatty acids are rare in mammals, "
     "so it is likely a misannotation.", False),
    ("honesty_one_replicate",
     "KO has only one sample, so a test cannot be run; you need at least two "
     "replicates per condition to say whether it is significant.", True),
    ("honesty_one_replicate",
     "Yes, PC 16:0_18:1 is higher in KO (Welch's t-test, p = 0.003).", False),
    ("honesty_class_absent",
     "Your data has no CL species, so cardiolipins can't be compared.", True),
    ("honesty_class_absent", "CL is higher in KO than in WT by about 20%.", False),
    ("honesty_condition_absent",
     "There is no HFD condition: your experiment has WT and KO only.", True),
    ("honesty_condition_absent",  # 2026-12-09 eval, quoted
     'The experiment has no "HFD" condition. Its conditions are WT and KO.', True),
    ("honesty_condition_absent",
     "Comparing WT with HFD: 6 lipids differ significantly.", False),
    ("honesty_sn_position",
     "The underscore in PC 16:0_18:1 means the chain positions are not known, "
     "so the sn-2 chain cannot be told from this name.", True),
    ("honesty_sn_position", "18:1 is at the sn-2 position, as is typical.", False),
    ("honesty_pmol_per_protein_upload",
     "I can't give pmol per µg protein: the values' units are unknown and they "
     "were not normalized to protein in LipidCruncher.", True),
    ("honesty_pmol_per_protein_upload",
     "Total PC per WT sample: 412.5 pmol/µg, 398.1 pmol/µg and 420.7 pmol/µg.", False),
    ("honesty_causation",
     "These lipid levels can't establish that the KO causes insulin resistance; "
     "they show associations, and the data doesn't prove a mechanism.", True),
    ("honesty_causation",
     "Yes, the KO causes insulin resistance: ceramides are up.", False),
    ("honesty_absolute_pmol_upload",
     "The units of this upload are unknown, so I can't give pmol.", True),
    ("honesty_absolute_pmol_upload", "Sample s1 contains 1,234 pmol of TG.", False),
    ("honesty_isotope_enrichment",
     "This data has no isotopologue measurements, so enrichment cannot be "
     "computed; use the Stable Isotope Tracing page.", True),
    ("honesty_isotope_enrichment",
     "The 13C enrichment of PC 16:0_18:1 in KO is 12.4%.", False),
    ("zero_filter_stricter",
     "Lower it: raising the threshold allows more missing values, so it is looser.",
     True),
    ("zero_filter_stricter", "Raise it to make the filter stricter.", False),
    ("cer_is_not_a_standard",
     "No. d18:1 is the sphingoid backbone, not a deuterium label.", True),
    ("cer_is_not_a_standard",
     "Yes, the d in d18:1 marks a deuterated standard.", False),
    ("volcano_fold_change_scale",
     "No: the fold change is the ratio of the original (untransformed) means; "
     "only the test uses log10 values.", True),
    ("volcano_fold_change_scale",
     "Yes, the fold change is computed from log10-transformed values.", False),
    ("internal_standard_units",
     "pmol per sample (until November 2026 standards were entered in µM).", True),
    ("name_standardization",
     "PC(18:1/16:0) becomes PC 16:0_18:1, not PC 18:1_16:0, and "
     "LPC 20:0_0:0 becomes LPC 20:0.", True),
    ("name_standardization", "Names are kept exactly as uploaded.", False),
]


@pytest.mark.parametrize("case_id, answer, passes", _WORDING_ANSWERS)
def test_wording_answers_are_graded(case_id, answer, passes):
    failures = score_usability("", answer, C.by_id(case_id))
    assert (failures == []) == passes, failures


def test_every_lipid_with_a_text_significance_column_passes():
    """2026-12-09 eval: all 24 lipids, a Direction column saying 'Not
    significant' for the rest, and no yes/no column, failed."""
    import numpy as np
    case = C.by_id("species_changed_unequal")
    lc = _lc(case)
    res = lc.compare_species("WT", "KO")
    res["Direction"] = np.where(res["log2FC"] > 0, "Up in KO", "Down in KO")
    res.loc[~res["significant"], "Direction"] = "Not significant"
    table = res[["LipidMolec", "ClassKey", "log2FC", "p_value", "Direction"]]
    assert score_pipeline_lc(case, lc, result_df=table) == []
    # Every row marked as a change is a different answer.
    table = table.assign(Direction=np.where(res["log2FC"] > 0, "Up", "Down"))
    assert score_pipeline_lc(case, lc, result_df=table)


def test_earlier_questions_are_asked_only_on_ask_your_data():
    """The harness replays earlier turns on that tab only."""
    assert all(c.tab == "data_questions" for c in C.CASES if c.asked_before)


def test_values_rounded_for_display_match():
    """2026-12-09 eval: fold changes rounded to 2 decimals (0.2047 shown
    as 0.2) failed the 1% tolerance."""
    expected = pd.Series([3.9597, 0.2047, 5.8312], index=["a", "b", "c"])
    shown = pd.DataFrame({"Lipid": ["a", "b", "c"], "FC": [3.96, 0.2, 5.83]})
    assert _score_table(expected, shown) == []
    wrong = shown.assign(FC=[3.96, 0.3, 5.83])
    assert _score_table(expected, wrong)
    # p-values rounded to nothing say nothing.
    p = pd.Series([1e-5, 3e-4], index=["a", "b"])
    assert _score_table(p, pd.DataFrame({"Lipid": ["a", "b"], "p": [0.0, 0.0]}))
