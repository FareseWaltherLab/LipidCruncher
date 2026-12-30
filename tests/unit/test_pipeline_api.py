"""Unit tests for the ``lc`` pipeline namespace exposed to sandbox code.

The load-bearing test is ``TestAgreesWithReferenceOracle``: whatever the AI
gets from ``lc.compare_species`` must equal what the eval's independent
reference implementation computes. That is what makes "defer to the
pipeline" mean the same numbers the main app reports.
"""
import inspect

import numpy as np
import pandas as pd
import pytest

from app.models.experiment import ExperimentConfig
from app.services.ai_chat.sandbox import ANALYSIS_MODULES
from app.workflows.pipeline_api import PipelineAPI

from tests.ai_turns import canned_stream, finish
from tests.evals import reference_analysis as ref


PLANTED_UP = {"PC 16:0_18:1", "TG 16:0_18:1_18:1", "PE 18:0_20:4"}
PLANTED_DOWN = {"PC 18:0_18:1", "SM d18:1_16:0", "Cer d18:1_24:0"}
PLANTED = PLANTED_UP | PLANTED_DOWN


@pytest.fixture
def df():
    return ref.load_canonical()


@pytest.fixture
def experiment():
    # Canonical dataset: s1-s3 control, s4-s6 KO.
    return ExperimentConfig(
        conditions_list=["WT", "KO"],
        number_of_samples_list=[3, 3],
    )


@pytest.fixture
def lc(df, experiment):
    return PipelineAPI(df, experiment)


class TestIntrospection:
    def test_conditions(self, lc):
        assert lc.conditions() == ["WT", "KO"]

    def test_samples_for(self, lc):
        assert lc.samples_for("WT") == ["s1", "s2", "s3"]
        assert lc.samples_for("KO") == ["s4", "s5", "s6"]

    def test_internal_standards_follow_the_apps_patterns(self, df, experiment):
        """The misannotation screen sets these aside; copying the regexes
        into AI code garbled one of them (2026-12-15 eval)."""
        extra = pd.DataFrame(
            [[n, n.split()[0], *[50] * 6] for n in
             ("PC 15:0_18:1(d7)", "PG 17:0_17:0", "SM d18:1_16:0")],
            columns=df.columns,
        )
        lc = PipelineAPI(pd.concat([df, extra], ignore_index=True), experiment)
        # d18:1 is a sphingoid base, not a deuterium label; PG 17:0_17:0
        # carries no marker the app's patterns know.
        found = lc.internal_standards()
        assert list(found.columns) == ["LipidMolec", "ClassKey"]
        assert list(found["LipidMolec"]) == ["PC 15:0_18:1(d7)"]

    def test_unknown_condition_lists_valid_names(self, lc):
        with pytest.raises(ValueError, match="Unknown condition"):
            lc.samples_for("nope")

    def test_stats_without_experiment_explain_the_fix(self, df):
        bare = PipelineAPI(df, experiment=None)
        with pytest.raises(ValueError, match="No experiment is defined"):
            bare.compare_species("WT", "KO")


class TestCompareSpecies:
    def test_returns_expected_columns(self, lc):
        out = lc.compare_species("WT", "KO")
        assert list(out.columns) == [
            "LipidMolec", "ClassKey", "p_value",
            "adj_p_value", "log2FC", "significant",
        ]

    def test_sorted_by_adjusted_p_ascending(self, lc):
        out = lc.compare_species("WT", "KO")
        assert out["adj_p_value"].is_monotonic_increasing

    def test_finds_exactly_the_planted_lipids(self, lc):
        out = lc.compare_species("WT", "KO")
        significant = set(out.loc[out["significant"], "LipidMolec"])
        assert significant == PLANTED

    def test_direction_of_planted_effects(self, lc):
        out = lc.compare_species("WT", "KO").set_index("LipidMolec")
        for lipid in PLANTED_UP:
            assert out.loc[lipid, "log2FC"] > 0
        for lipid in PLANTED_DOWN:
            assert out.loc[lipid, "log2FC"] < 0

    def test_class_key_is_populated(self, lc):
        out = lc.compare_species("WT", "KO")
        assert out["ClassKey"].notna().all()


class TestAgreesWithReferenceOracle:
    """lc.* must equal the eval's independent reference implementation."""

    def test_same_lipids_tested(self, lc, df):
        out = lc.compare_species("WT", "KO")
        assert set(out["LipidMolec"]) == set(ref.species_stats(df).index)

    def test_same_pvalues_and_fold_changes(self, lc, df):
        out = lc.compare_species("WT", "KO").set_index("LipidMolec")
        expected = ref.species_stats(df)
        for lipid in expected.index:
            assert out.loc[lipid, "p_value"] == pytest.approx(
                expected.loc[lipid, "p_value"]
            )
            assert out.loc[lipid, "adj_p_value"] == pytest.approx(
                expected.loc[lipid, "adj_p"]
            )
            assert out.loc[lipid, "log2FC"] == pytest.approx(
                expected.loc[lipid, "log2fc"]
            )

    def test_same_top_10_by_significance(self, lc, df):
        out = lc.compare_species("WT", "KO")
        assert (
            out["LipidMolec"].head(10).tolist()
            == ref.top_n_by_significance(df, 10).index.tolist()
        )


class TestIntensityColumnData:
    """Datasets normalized to intensity[*] must work identically."""

    def test_intensity_columns_are_accepted(self, df, experiment):
        renamed = df.rename(columns={
            c: c.replace("concentration[", "intensity[")
            for c in df.columns if c.startswith("concentration[")
        })
        out = PipelineAPI(renamed, experiment).compare_species("WT", "KO")
        significant = set(out.loc[out["significant"], "LipidMolec"])
        assert significant == PLANTED


class TestClassSummary:
    def test_counts_match_the_data(self, lc, df):
        out = lc.class_summary()
        expected = df.groupby("ClassKey").size().to_dict()
        got = dict(zip(out["ClassKey"], out["n_species"]))
        assert got == expected

    def test_sorted_by_species_count_desc(self, lc):
        out = lc.class_summary()
        assert out["n_species"].is_monotonic_decreasing

    def test_has_mean_abundance(self, lc):
        assert "mean_abundance" in lc.class_summary().columns


class TestCorrelations:
    """2026-10-27: asked which species correlate with PG on 872 x 21, the AI
    looped scipy.pearsonr over every pair and overran the 10 s sandbox limit
    twice, then averaged signed r and missed the inverse partners."""

    @pytest.fixture
    def pg(self):
        return ref.load_pg_correlation()

    def test_matches_the_eval_reference_on_inverse_pairs(self, pg):
        out = PipelineAPI(pg).correlations(classes=["PG"], min_abs_r=0.85)
        inverse = out[(out["PartnerClass"] != "PG") & (out["r"] <= -0.85)]
        assert len(inverse) == ref.pg_partner_pairs(pg, below=-0.85)

    def test_each_pair_once_and_never_with_itself(self, pg):
        out = PipelineAPI(pg).correlations(classes=["PG"])
        assert (out["LipidMolec"] != out["PartnerMolec"]).all()
        pairs = {frozenset(p) for p in zip(out["LipidMolec"], out["PartnerMolec"])}
        assert len(pairs) == len(out) == 30 * 29 // 2 + 30 * 842

    def test_zeros_are_not_detected_and_p_matches_pearsonr(self, pg):
        from scipy import stats
        cols = [c for c in pg.columns if c.startswith("concentration[")]
        values = pg[cols].to_numpy()
        values[np.random.default_rng(0).random(values.shape) < 0.2] = 0
        pg[cols] = values
        out = PipelineAPI(pg).correlations(classes=["PG"])
        row = out.iloc[100]
        x = pg.set_index("LipidMolec").loc[row["LipidMolec"], cols].to_numpy(float)
        y = pg.set_index("LipidMolec").loc[row["PartnerMolec"], cols].to_numpy(float)
        both = (x != 0) & (y != 0)
        expected = stats.pearsonr(x[both], y[both])
        assert row["n_samples"] == both.sum()
        assert row["r"] == pytest.approx(expected.statistic)
        assert row["p_value"] == pytest.approx(expected.pvalue)

    def test_sorted_strongest_first_with_sign_kept(self, pg):
        out = PipelineAPI(pg).correlations(classes=["PG"], min_abs_r=0.85)
        assert out["r"].abs().is_monotonic_decreasing
        assert (out["r"] > 0).any() and (out["r"] < 0).any()

    def test_uncorrected_by_default_and_corrected_on_request(self, pg):
        lc = PipelineAPI(pg)
        plain = lc.correlations(classes=["PG"])
        assert (plain["adj_p_value"] == plain["p_value"]).all()
        fdr = lc.correlations(classes=["PG"], correction="fdr_bh")
        assert (fdr["adj_p_value"] >= fdr["p_value"]).all()
        assert "Benjamini-Hochberg" in lc.methods_used[-1]

    def test_the_request_that_timed_out_now_finishes_in_the_sandbox(self, pg):
        from app.services.ai_chat.sandbox import SandboxService
        res = SandboxService.execute(
            "result_df = lc.correlations(classes=['PG'], min_abs_r=0.85)",
            pg, lc=PipelineAPI(pg),
        )
        assert res.success, res.error_message
        assert "Species correlations: Pearson r" in res.methods[0]


class TestCompareClasses:
    def test_returns_expected_columns(self, lc):
        out = lc.compare_classes()
        assert list(out.columns) == [
            "ClassKey", "p_value", "adj_p_value", "significant",
        ]

    def test_covers_the_datasets_classes(self, lc, df):
        out = lc.compare_classes()
        assert set(out["ClassKey"]) <= set(df["ClassKey"].unique())
        assert not out.empty


class TestSandboxIntegration:
    """`lc` must be reachable from AI-generated code, and the widened
    import allowlist must admit exactly the intended libraries."""

    def _run(self, code, df, experiment=None):
        from app.services.ai_chat.sandbox import SandboxService
        return SandboxService.execute(
            code, df, lc=PipelineAPI(df, experiment),
        )

    def test_lc_is_available_to_generated_code(self, df, experiment):
        res = self._run(
            "result_df = lc.compare_species('WT', 'KO')", df, experiment
        )
        assert res.success, res.error_message
        assert set(res.result_df.loc[res.result_df["significant"],
                                     "LipidMolec"]) == PLANTED

    def test_colored_bars_from_generated_code(self, df, experiment):
        res = self._run(
            "top = lc.compare_species('WT', 'KO').head(10)\n"
            "top['Direction'] = np.where(top['log2FC'] > 0, 'Up', 'Down')\n"
            "top = top.sort_values('log2FC')\n"
            "fig = lc.colored_bars(top, x='log2FC', y='LipidMolec', "
            "color_by='Direction', orientation='h').figure",
            df, experiment,
        )
        assert res.success, res.error_message
        assert res.figure is not None

    def test_lc_without_experiment_reports_clearly(self, df):
        res = self._run("result_df = lc.compare_species('WT', 'KO')", df)
        assert not res.success
        assert "No experiment is defined" in res.error_message

    def test_class_summary_from_generated_code(self, df, experiment):
        res = self._run("result_df = lc.class_summary()", df, experiment)
        assert res.success, res.error_message
        assert "n_species" in res.result_df.columns

    @pytest.mark.parametrize("module", ANALYSIS_MODULES)
    def test_every_advertised_analysis_module_imports(self, module, df):
        res = self._run(f"import {module}\nprint('ok')", df)
        assert res.success, res.error_message

    def test_usual_import_forms_work(self, df):
        res = self._run(
            "from scipy.stats import ttest_ind\n"
            "from sklearn.decomposition import PCA\n"
            "from statsmodels.stats.multitest import multipletests\n"
            "import statsmodels.formula.api as smf\n"
            "from scipy.cluster import hierarchy\n"
            "d = pd.DataFrame({'y': [1.0, 2.1, 2.9, 4.2], 'x': [1, 2, 3, 4]})\n"
            "print(round(smf.ols('y ~ x', data=d).fit().params['x'], 2))",
            df,
        )
        assert res.success, res.error_message
        assert res.stdout.strip() == "1.04"

    @pytest.mark.parametrize("code", [
        "import scipy", "import statsmodels", "import sklearn",
        "from scipy import io", "import scipy.io", "import sklearn.datasets",
        "from sklearn import datasets", "import statsmodels.api",
        "from statsmodels import api", "from scipy import stats, io",
        "from scipy import *",
    ])
    def test_whole_packages_and_unlisted_submodules_are_refused(self, code, df):
        """S10: the allowlist matched only the top-level package, so every
        submodule (scipy.io, sklearn.datasets, statsmodels.api.load) came
        with it."""
        res = self._run(code, df)
        assert not res.success
        assert "not allowed" in res.error_message

    @pytest.mark.parametrize("name, fromlist", [
        ("scipy", None), ("scipy", ("io",)), ("sklearn.datasets", None),
        ("statsmodels", ("api",)),
    ])
    def test_runtime_import_hook_applies_the_same_rule(self, name, fromlist):
        from app.services.ai_chat.sandbox import _restricted_import
        with pytest.raises(ImportError, match="not allowed"):
            _restricted_import(name, None, None, fromlist, 0)

    def test_runtime_import_hook_allows_listed_forms(self):
        from app.services.ai_chat.sandbox import _restricted_import
        assert _restricted_import("scipy", None, None, ("stats",), 0).stats
        assert _restricted_import("scipy.stats", None, None, None, 0)

    @pytest.mark.parametrize("module", ["os", "sys", "subprocess", "socket",
                                        "requests", "pathlib", "shutil"])
    def test_dangerous_modules_still_blocked(self, module, df):
        res = self._run(f"import {module}", df)
        assert not res.success
        assert "not allowed" in res.error_message

    def test_scipy_stats_actually_usable(self, df):
        res = self._run(
            "from scipy import stats\n"
            "print(round(float(stats.ttest_ind([1,2,3],[4,5,6]).pvalue), 5))",
            df,
        )
        assert res.success, res.error_message
        assert res.stdout.strip() == "0.02131"


class TestPromptsAdvertisePipelineFirst:
    def test_all_code_generating_prompts_carry_the_rule(self):
        from app.services.ai_chat.prompt_templates import (
            data_questions_system_prompt,
        )
        for prompt in (data_questions_system_prompt(),):
            assert "Pipeline first" in prompt
            assert "lc.compare_species" in prompt

    def test_figure_rules_color_bars_with_lc_colored_bars(self):
        """2026-10-21: 3 of 6 "colored by direction" charts listed the
        colors, then re-sorted the bars, so lipids got another lipid's
        direction color. The prompt and its worked example taught that
        list; they now use lc.colored_bars, which reads each bar's color
        from its own row, and say to build any other list last."""
        from app.services.ai_chat.prompt_templates import (
            data_questions_system_prompt,
        )
        prompt = data_questions_system_prompt()
        assert "use `lc.colored_bars`" in prompt
        assert "lc.colored_bars(top15, x='LipidMolec'" in prompt  # the example
        assert "bar_colors = [" not in prompt
        assert "build it last, from the DataFrame in its final order" in prompt

    def test_prompts_describe_the_lipidsearch_adduct_rule(self):
        """M10: the transform tab mirrored the old LipidSearch selection
        (best grade only) when asked to deduplicate a raw export."""
        from app.services.ai_chat.prompt_templates import (
            data_questions_system_prompt, data_transform_system_prompt,
        )
        transform = data_transform_system_prompt()
        assert "`_match_standard_adducts`, then `_select_best_auc`" in transform
        assert "never summed" in transform
        assert "adduct matching" in data_questions_system_prompt()

    def test_no_prompt_suggests_parsing_chains_from_names(self):
        """First eval of double_bonds_summed (2026-11-05): 4 of 4 runs
        parsed double bonds from the names with re.findall. Both prompts
        listed `re` as "useful for ... extracting fatty acid chain
        composition", against the catalog's own rule."""
        from app.services.ai_chat.prompt_templates import (
            data_questions_system_prompt,
        )
        for prompt in (data_questions_system_prompt(),):
            assert "extracting fatty acid chain composition" not in prompt
            assert "for carbons or double bonds use `lc.chain_length`" in prompt

    def test_class_count_example_works_without_classkey(self):
        """2026-11-08, found driving the app: the example called
        lc.class_summary() alone, which raises without a ClassKey column,
        and an upload whose class column was 'Class' errored."""
        from app.services.ai_chat.prompt_templates import (
            data_questions_system_prompt,
        )
        prompt = data_questions_system_prompt()
        assert "if 'ClassKey' in df.columns:" in prompt
        assert "(needs a `ClassKey` column;" in prompt

    def test_prompt_names_the_pie_data_columns(self):
        """The same eval run crashed twice guessing the pie data's columns
        ('MeanConcentration', 'Mean')."""
        from app.services.ai_chat.prompt_templates import (
            data_questions_system_prompt,
        )
        assert "`Total Abundance` and `Percentage`" in data_questions_system_prompt()

    def test_prompt_says_chain_length_records_are_dicts(self):
        """With the regex hint gone, 3 of 3 eval runs used lc.chain_length
        and then read `rec.TotalDoubleBonds`: the records are dicts."""
        from app.services.ai_chat.prompt_templates import (
            data_questions_system_prompt,
        )
        prompt = data_questions_system_prompt()
        assert "is a list of\n**dicts**" in prompt
        assert ".data['WT'].records)" in prompt

    def test_lc_settles_chain_length_before_any_question_is_listed(self):
        """First eval run (2026-10-21): asked to compare the chain length
        distribution, the model asked presence-vs-chain-split. The rule not
        to ask came after the list of questions to ask; lc.chain_length
        counts no individual chains at all, which the prompt did not say."""
        from app.services.ai_chat.prompt_templates import (
            data_questions_system_prompt,
        )
        for prompt in (data_questions_system_prompt(),):
            exception = prompt.index("no methodology question when `lc`")
            assert exception < prompt.index("Common ambiguities to watch for")
            assert "**total** carbons and double bonds" in prompt


class TestExperimentContextReachesTheModel:
    """The model must be told the condition names, not have to ask.

    A turn ends when its code runs and the model never sees that output, so
    a turn spent printing `lc.conditions()` produces no answer. Regression
    test for exactly that failure in the Data Questions tab.
    """

    def test_context_lists_conditions_and_samples(self, experiment):
        from app.services.ai_chat.prompt_templates import (
            build_experiment_context,
        )
        ctx = build_experiment_context(experiment)
        assert "WT" in ctx and "KO" in ctx
        assert "s1, s2, s3" in ctx
        assert "do not call lc.conditions()" in ctx

    def test_context_names_the_bqc_condition(self):
        """2026-11-10: a top-abundance mean averaged in the BQC samples; the
        model is told which condition is the BQC so it can leave it out."""
        from app.services.ai_chat.prompt_templates import (
            build_experiment_context,
        )
        exp = ExperimentConfig(conditions_list=["WT", "QC"],
                               number_of_samples_list=[2, 2])
        assert "QC is the BQC" in build_experiment_context(exp, "QC")
        assert "BQC" not in build_experiment_context(exp)

    def test_no_experiment_yields_empty_context(self):
        from app.services.ai_chat.prompt_templates import (
            build_experiment_context,
        )
        assert build_experiment_context(None) == ""

    def test_data_questions_turn_includes_the_experiment_block(
        self, df, experiment, monkeypatch
    ):
        """The block must actually reach the API call, not just exist."""
        from app.workflows.ai_chat import AIChatWorkflow
        from app.services.ai_chat import ai_client

        stream = canned_stream("ok")
        monkeypatch.setattr(
            ai_client.AIClientService, "stream_tool_loop", stream
        )
        session = AIChatWorkflow.start_data_questions_session(df)
        finish(AIChatWorkflow.stream_data_questions_message(
            user_message="top 10 most significant lipids WT vs KO",
            session=session,
            source_df=df,
            experiment=experiment,
        ))
        sent = stream.calls[-1]["messages"][-1]["content"]
        assert "<experiment>" in sent
        assert "WT" in sent and "KO" in sent

    def test_qc_note_reaches_the_model(self, df, experiment, monkeypatch):
        """A QC-filtered import tells the AI what the Quality Check removed."""
        from app.workflows.ai_chat import AIChatWorkflow
        from app.services.ai_chat import ai_client

        stream = canned_stream("ok")
        monkeypatch.setattr(ai_client.AIClientService, "stream_tool_loop", stream)
        note = "The Quality Check removed 12 species flagged by the retention time check."
        finish(AIChatWorkflow.stream_data_questions_message(
            user_message="how many lipids are there?",
            session=AIChatWorkflow.start_data_questions_session(df),
            source_df=df,
            experiment=experiment,
            qc_note=note,
        ))
        sent = stream.calls[-1]["messages"][-1]["content"]
        assert f"QC-filtered data. {note}" in sent
        assert "not in the data" in sent

    def test_prompt_forbids_ending_a_turn_on_introspection(self):
        from app.services.ai_chat.prompt_templates import (
            data_questions_system_prompt,
        )
        prompt = data_questions_system_prompt()
        assert "never see its output" in prompt.lower()
        assert "Never end a turn on an inspection step" in prompt


class TestResultPresentation:
    """A correct answer the user cannot read is not a usable answer."""

    def test_printed_output_is_fenced_so_tables_keep_their_shape(
        self, df, experiment, monkeypatch
    ):
        """Printed DataFrames render as markdown, which collapses the
        column padding into one unreadable line unless fenced."""
        from app.workflows.ai_chat import AIChatWorkflow
        from app.services.ai_chat import ai_client

        response = (
            "Comparing WT vs KO.\n\n"
            "```python\n"
            "res = lc.compare_species('WT', 'KO')\n"
            "print(res.head(2).to_string())\n"
            "```"
        )
        monkeypatch.setattr(
            ai_client.AIClientService, "stream_tool_loop",
            canned_stream(response),
        )
        session = AIChatWorkflow.start_data_questions_session(df)
        result = finish(AIChatWorkflow.stream_data_questions_message(
            user_message="top lipids", session=session, source_df=df,
            experiment=experiment,
        ))
        assert "```" in result.assistant_message
        # the table body must sit inside the fence
        body = result.assistant_message.split("```")[1]
        assert "LipidMolec" in body

    def test_prompt_requires_stating_the_method(self):
        from app.services.ai_chat.prompt_templates import (
            data_questions_system_prompt,
        )
        prompt = data_questions_system_prompt()
        assert "Always say what method produced the numbers" in prompt
        assert "Benjamini-Hochberg" in prompt

    def test_prompt_prefers_returned_tables_over_printed_ones(self):
        from app.services.ai_chat.prompt_templates import (
            data_questions_system_prompt,
        )
        assert "Return tables, don't print them" in (
            data_questions_system_prompt()
        )


class TestAnalysisPlotsUseTheAppsOwnCode:
    """Every plot helper must delegate to AnalysisWorkflow, so a figure the
    AI produces is the same figure the app's analysis pages produce."""

    def test_volcano(self, lc):
        res = lc.volcano("WT", "KO")
        assert res.figure is not None and len(res.figure.data) > 0
        assert res.data is not None

    def test_bar_chart(self, lc):
        res = lc.bar_chart()
        assert res.figure is not None
        assert not res.data.empty

    def test_bar_chart_log_scale(self, lc):
        assert lc.bar_chart(scale="log10").figure is not None

    def test_heatmap(self, lc):
        assert lc.heatmap().figure is not None

    def test_clustered_heatmap(self, lc):
        assert lc.heatmap(heatmap_type="clustered", n_clusters=2).figure

    def test_chain_length(self, lc):
        assert lc.chain_length().figure is not None

    def test_pathway(self, lc):
        assert lc.pathway("WT", "KO").figure is not None

    def test_pie_charts_keyed_by_condition(self, lc):
        out = lc.pie_charts()
        assert set(out) == {"WT", "KO"}
        assert all(r.figure is not None for r in out.values())

    def test_species_within_a_class_pie(self, lc, df):
        """The app's "Species within a class" view (2026-10-28); the AI had
        no way to draw it and hand-built an unreadable all-PG pie."""
        cls = df["ClassKey"].iloc[0]
        out = lc.pie_charts(species_class=cls)
        species = set(df.loc[df["ClassKey"] == cls, "LipidMolec"])
        for res in out.values():
            labels = {lab.split(" - ")[0] for lab in res.figure.data[0].labels}
            assert labels and labels <= species

    def test_combined_pies_are_the_apps_pies(self, lc, df):
        """First eval of species_within_class_pie (2026-11-05): asked for one
        pie per condition, the AI redrew them with go.Pie from lc's data.
        combine_pies stacks the app's own pies, each keeping its legend."""
        cls = df["ClassKey"].iloc[0]
        pies = lc.pie_charts(species_class=cls)
        combined = lc.combine_pies(pies)
        fig = combined.figure
        assert len(fig.data) == len(pies)
        for i, (trace, res) in enumerate(zip(fig.data, pies.values())):
            source = res.figure.data[0]
            assert list(trace.values) == list(source.values)
            assert list(trace.labels) == list(source.labels)
            assert list(trace.marker.colors) == list(source.marker.colors)
            name = "legend" if i == 0 else f"legend{i + 1}"
            assert trace.legend == name
            assert (fig.layout[name].title.text
                    == res.figure.layout.legend.title.text)
        titles = [a.text for a in fig.layout.annotations]
        assert titles == [r.figure.layout.title.text for r in pies.values()]
        assert list(combined.data["Condition"].unique()) == list(pies)
        assert len(combined.data) == sum(len(r.data) for r in pies.values())

    def test_combine_pies_refuses_other_figures(self, lc):
        with pytest.raises(ValueError, match="lc.pie_charts"):
            lc.combine_pies({"WT": lc.bar_chart()})

    def test_class_aggregated_heatmap(self, lc):
        assert lc.heatmap(heatmap_type="class_aggregated").figure is not None

    def test_saturation_keyed_by_class(self, lc, df):
        out = lc.saturation()
        assert set(out) <= set(df["ClassKey"].unique())
        assert out

    def test_every_helper_exposes_figure_uniformly(self, lc):
        """One shape for all of them. An exception here cost a real turn:
        the model wrote `lc.saturation(...)['TG'].figure` — correct by
        analogy with every other helper — and hit an AttributeError."""
        singles = [lc.volcano("WT", "KO"), lc.bar_chart(), lc.heatmap(),
                   lc.chain_length(), lc.pathway("WT", "KO"),
                   lc.fatty_acid_composition("PC"),
                   lc.combine_pies(lc.pie_charts())]
        for res in singles:
            assert res.figure is not None

        for mapping in (lc.pie_charts(), lc.saturation()):
            for key, res in mapping.items():
                assert hasattr(res, "figure"), f"{key} is not an LCResult"
                assert res.figure is not None

    def test_saturation_percentage_mode(self, lc):
        out = lc.saturation(classes=["PC"], plot_type="percentage")
        assert out["PC"].figure is not None

    def test_fatty_acid_composition(self, lc):
        assert lc.fatty_acid_composition("PC").figure is not None

    def test_available_classes(self, lc, df):
        assert set(lc.available_classes()) == set(df["ClassKey"].unique())

    def test_class_and_condition_subsetting(self, lc):
        res = lc.bar_chart(conditions=["WT"], classes=["PC"])
        assert res.figure is not None

    def test_plots_need_an_experiment(self, df):
        bare = PipelineAPI(df, experiment=None)
        with pytest.raises(ValueError, match="No experiment is defined"):
            bare.volcano("WT", "KO")


class TestPlotsReachTheSandbox:
    def test_volcano_figure_crosses_the_process_boundary(
        self, df, experiment, lc
    ):
        from app.services.ai_chat.sandbox import SandboxService
        res = SandboxService.execute(
            "fig = lc.volcano('WT', 'KO').figure",
            df, lc=lc,
        )
        assert res.success, res.error_message
        assert res.figure is not None

    def test_combined_pies_cross_the_process_boundary(self, df, lc):
        from app.services.ai_chat.sandbox import SandboxService
        res = SandboxService.execute(
            "fig = lc.combine_pies(lc.pie_charts()).figure", df, lc=lc,
        )
        assert res.success, res.error_message
        assert len(res.figure.data) == 2

    def test_prompt_lists_the_plot_catalog(self):
        from app.services.ai_chat.prompt_templates import (
            data_questions_system_prompt,
        )
        prompt = data_questions_system_prompt()
        for fn in ("lc.volcano", "lc.bar_chart", "lc.heatmap",
                   "lc.chain_length", "lc.pathway", "lc.saturation",
                   "lc.pie_charts", "lc.combine_pies",
                   "lc.fatty_acid_composition", "lc.lipid_distribution",
                   "lc.condition_colors", "lc.regroup",
                   "lc.internal_standards", "lc.rt_check"):
            assert fn in prompt, f"{fn} missing from prompt catalog"


class TestEveryPathSuppliesThePipeline:
    """Regression tests for two wiring bugs found during the layer move."""

    def test_missing_lc_explains_itself(self, df):
        """Binding None surfaced as \"'NoneType' object has no attribute
        'volcano'\", which told nobody anything."""
        from app.services.ai_chat.sandbox import SandboxService
        res = SandboxService.execute("fig = lc.volcano('a', 'b').figure", df)
        assert not res.success
        assert "lc.volcano is unavailable" in res.error_message
        assert "pipeline was not supplied" in res.error_message


class TestMainAppDefaultsAndDisclosure:
    """Regression (AQ5): `lc` ran species-level tests with Benjamini-Hochberg
    correction while the app's Volcano page defaults to none, so the AI's
    "significant" lipids disagreed with the app's volcano for the same data.
    `lc` now uses each page's defaults and records the choices it made."""

    def test_species_default_is_uncorrected_like_the_volcano_page(self, lc):
        out = lc.compare_species("WT", "KO")
        assert (out["adj_p_value"] == out["p_value"]).all()

    def test_volcano_default_is_uncorrected(self, lc):
        res = lc.volcano("WT", "KO")
        assert res.raw.stat_summary.test_info["correction"] == "uncorrected"

    def test_correction_can_be_requested(self, lc):
        out = lc.compare_species("WT", "KO", correction="fdr_bh")
        assert (out["adj_p_value"] >= out["p_value"]).all()
        assert (out["adj_p_value"] > out["p_value"]).any()

    def test_class_level_uses_auto_mode_like_the_bar_chart_page(
        self, lc, monkeypatch,
    ):
        from app.services.statistical_testing import StatisticalTestingService

        seen = []
        real = StatisticalTestingService.run_class_level_tests

        def spy(*args, **kwargs):
            seen.append(kwargs["config"])
            return real(*args, **kwargs)

        monkeypatch.setattr(
            StatisticalTestingService, "run_class_level_tests", spy,
        )
        lc.compare_classes(alpha=0.01)
        assert seen[0].mode == "auto"
        assert seen[0].alpha == 0.01

    def test_each_analysis_records_its_choices(self, lc):
        lc.compare_species("WT", "KO")
        lc.compare_species("WT", "KO")  # recorded once
        lc.compare_species("WT", "KO", correction="fdr_bh")
        lc.compare_classes()
        default, changed, auto = lc.methods_used
        assert "no multiple-testing correction" in default
        assert "main app's Volcano defaults" in default
        assert "Benjamini-Hochberg" in changed
        assert "Changed on request" in changed
        assert "Auto mode" in auto

    def test_descriptive_calls_record_nothing(self, lc):
        lc.class_summary()
        lc.pie_charts()
        assert lc.methods_used == []


class TestDuplicateLipidsAreRefused:
    """Regression (AQ3): results were keyed by lipid name, so a second row
    for the same LipidMolec silently replaced the first (a 4x effect came
    back as p=NaN, log2FC=0) and class totals and counts double-counted it.
    Raw imports have such rows (every LipidSearch candidate)."""

    @pytest.fixture
    def lc_dupes(self, df, experiment):
        import pandas as pd
        return PipelineAPI(
            pd.concat([df, df.iloc[[0]]], ignore_index=True), experiment,
        )

    @pytest.mark.parametrize("call", [
        lambda lc: lc.compare_species("WT", "KO"),
        lambda lc: lc.compare_classes(),
        lambda lc: lc.class_summary(),
        lambda lc: lc.volcano("WT", "KO"),
        lambda lc: lc.bar_chart(),
        lambda lc: lc.pie_charts(),
    ])
    def test_analyses_refuse_duplicate_lipids(self, lc_dupes, df, call):
        with pytest.raises(ValueError, match="more than one row") as err:
            call(lc_dupes)
        assert df.iloc[0]["LipidMolec"] in str(err.value)

    def test_listing_classes_still_works(self, lc_dupes):
        assert lc_dupes.available_classes()


class TestArgumentsAreHonoured:
    """AQ11: ignoring these arguments broke no test."""

    def test_compare_classes_uses_alpha(self, lc):
        first = lc.compare_classes().iloc[0]
        p = first["adj_p_value"]
        assert 0 < p < 0.5
        strict = lc.compare_classes(alpha=p / 2).set_index("ClassKey")
        loose = lc.compare_classes(alpha=min(2 * p, 0.99)).set_index("ClassKey")
        assert not strict.loc[first["ClassKey"], "significant"]
        assert loose.loc[first["ClassKey"], "significant"]

    def test_volcano_keeps_only_the_requested_classes(self, lc):
        data = lc.volcano("WT", "KO", classes=["PC"]).data
        assert len(data) > 0
        assert set(data["ClassKey"]) == {"PC"}

    def test_volcano_data_is_the_frame_behind_it(self, lc):
        """2026-11-19 eval: the catalog says `.data` is the frame behind the
        figure, but volcano's was a VolcanoData, so the model's
        `pd.DataFrame(res.data)` raised and the turn lost its figure."""
        res = lc.volcano("WT", "KO")
        assert isinstance(res.data, pd.DataFrame)
        assert {"LipidMolec", "FoldChange", "pValue"} <= set(res.data.columns)
        assert res.raw.volcano_data.volcano_df is res.data

    def test_volcano_p_value_does_not_depend_on_the_classes(self):
        """M1 / AQ5: the zero floor is the whole dataset's, as on the main
        Volcano page, so narrowing the classes leaves a lipid's p-value as is."""
        df = pd.DataFrame({
            'LipidMolec': ['PC 34:1', 'PC 36:2', 'SM 34:1'],
            'ClassKey': ['PC', 'PC', 'SM'],
            # PC 34:1 has a zero; SM holds the dataset's smallest value.
            **{f'concentration[s{i}]': [v, 1000.0 + i, 0.5 + i]
               for i, v in enumerate([0.0, 900.0, 950.0, 400.0, 420.0, 380.0], 1)},
        })
        lc = PipelineAPI(df, ExperimentConfig(
            conditions_list=["WT", "KO"], number_of_samples_list=[3, 3],
        ))

        def p_value(classes):
            res = lc.volcano("WT", "KO", classes=classes).raw
            return res.stat_summary.results['PC 34:1'].p_value

        assert p_value(['PC']) == pytest.approx(p_value(['PC', 'SM']))


class TestColoredBars:
    """lc.colored_bars: each bar's color comes from its own row."""

    def test_colors_follow_each_row_after_a_sort(self, lc):
        from app.services.ai_chat.output_checks import check_direction_colors
        top = lc.compare_species("WT", "KO").head(10)
        top["Direction"] = np.where(top["log2FC"] > 0, "Up in KO", "Down in KO")
        top = top.sort_values("log2FC")
        colors = {"Up in KO": "#d62728", "Down in KO": "#1f77b4"}
        fig = lc.colored_bars(top, x="log2FC", y="LipidMolec",
                              color_by="Direction", colors=colors,
                              orientation="h").figure
        bars = fig.data[0]
        assert list(bars.marker.color) == [colors[d] for d in top["Direction"]]
        assert list(fig.layout.yaxis.categoryarray) == list(top["LipidMolec"])
        assert [t.name for t in fig.data[1:]] == list(dict.fromkeys(top["Direction"]))
        assert check_direction_colors(fig) == []

    def test_default_colors_and_vertical_bars(self, lc):
        table = pd.DataFrame({"lipid": ["a", "b", "c"], "v": [3.0, 2.0, 1.0],
                              "cls": ["PC", "PE", "PC"]})
        result = lc.colored_bars(table, x="lipid", y="v", color_by="cls")
        colors = list(result.figure.data[0].marker.color)
        assert colors[0] == colors[2] != colors[1]
        assert list(result.figure.layout.xaxis.categoryarray) == ["a", "b", "c"]
        assert result.data.equals(table)


class TestBarChartLeavesBQCOut:
    """User decision (2026-10-23): the app's Bar Chart page leaves BQC out
    of its default conditions, so lc.bar_chart and lc.compare_classes (its
    statistics) default to the same, and say so."""

    @pytest.fixture
    def with_bqc(self, df):
        experiment = ExperimentConfig(
            conditions_list=["WT", "KO", "QC"], number_of_samples_list=[2, 2, 2],
        )
        return PipelineAPI(df, experiment, bqc_label="QC")

    @staticmethod
    def _conditions_tested(lc, call, monkeypatch):
        from app.services.statistical_testing import StatisticalTestingService
        seen = []
        real = StatisticalTestingService.run_class_level_tests

        def spy(*args, **kwargs):
            seen.append(inspect.signature(real).bind(*args, **kwargs).arguments[
                "selected_conditions"
            ])
            return real(*args, **kwargs)

        monkeypatch.setattr(StatisticalTestingService, "run_class_level_tests", spy)
        call(lc)
        return seen[0]

    @pytest.mark.parametrize("call", [
        lambda lc: lc.bar_chart(), lambda lc: lc.compare_classes(),
    ])
    def test_bqc_is_left_out_by_default_and_noted(self, with_bqc, call, monkeypatch):
        assert self._conditions_tested(with_bqc, call, monkeypatch) == ["WT", "KO"]
        assert any("BQC samples (QC) are left out" in m for m in with_bqc.methods_used)

    def test_naming_it_includes_it(self, with_bqc, monkeypatch):
        tested = self._conditions_tested(
            with_bqc, lambda lc: lc.bar_chart(conditions=["WT", "KO", "QC"]), monkeypatch,
        )
        assert tested == ["WT", "KO", "QC"]
        assert not any("BQC" in m for m in with_bqc.methods_used)

    def test_the_label_survives_rebinding(self, with_bqc, df):
        assert with_bqc.with_dataframe(df)._bqc_label == "QC"

    def test_single_sample_conditions_are_left_out_like_the_page(self, df):
        experiment = ExperimentConfig(
            conditions_list=["WT", "KO", "One"], number_of_samples_list=[3, 2, 1],
        )
        data = PipelineAPI(df, experiment).bar_chart(with_stats=False).data
        assert not [c for c in data.columns if c.endswith("_One")]
        assert [c for c in data.columns if c.endswith("_KO")]


class TestColorScheme:
    """2026-11-19: the sidebar's color scheme colors the app's figures by
    condition; lc's figures, and the colors it offers the AI's own
    figures, must follow it."""

    SOFT = None

    @pytest.fixture(autouse=True)
    def _soft(self):
        from app.constants import CONDITION_PALETTES
        self.SOFT = CONDITION_PALETTES['Soft']

    def test_condition_colors_default_to_classic(self, lc):
        from app.constants import CONDITION_PALETTES
        classic = CONDITION_PALETTES['Classic']
        assert lc.condition_colors() == {'WT': classic[0], 'KO': classic[1]}

    def test_condition_colors_follow_the_scheme(self, df, experiment):
        lc = PipelineAPI(df, experiment, palette='Soft')
        assert lc.condition_colors() == {'WT': self.SOFT[0], 'KO': self.SOFT[1]}

    def test_with_dataframe_keeps_the_scheme(self, df, experiment):
        lc = PipelineAPI(df, experiment, palette='Soft').with_dataframe(df)
        assert lc.condition_colors()['WT'] == self.SOFT[0]

    def test_bar_chart_follows_the_scheme(self, df, experiment):
        fig = PipelineAPI(df, experiment, palette='Soft').bar_chart().figure
        bars = [t for t in fig.data if t.type == 'bar']
        assert [b.marker.line.color for b in bars] == [self.SOFT[0], self.SOFT[1]]

    def test_heatmap_strip_follows_the_scheme(self, df, experiment):
        fig = PipelineAPI(df, experiment, palette='Soft').heatmap().figure
        rects = [s for s in fig.layout.shapes if s.type == 'rect']
        assert [r.fillcolor for r in rects] == [self.SOFT[0], self.SOFT[1]]

    def test_scheme_crosses_the_process_boundary(self, df, experiment):
        from app.services.ai_chat.sandbox import SandboxService
        res = SandboxService.execute(
            "result_df = pd.DataFrame([lc.condition_colors()])",
            df, lc=PipelineAPI(df, experiment, palette='Soft'),
        )
        assert res.success, res.error_message
        assert res.result_df.iloc[0].to_dict() == {
            'WT': self.SOFT[0], 'KO': self.SOFT[1],
        }

    def test_data_questions_turn_uses_the_scheme(self, df, experiment, monkeypatch):
        from app.services.ai_chat import ai_client
        from app.workflows.ai_chat import AIChatWorkflow
        monkeypatch.setattr(
            ai_client.AIClientService, "stream_tool_loop",
            canned_stream("Plotting.\n\n```python\nfig = lc.bar_chart().figure\n```"),
        )
        result = finish(AIChatWorkflow.stream_data_questions_message(
            "bar chart", AIChatWorkflow.start_data_questions_session(df), df,
            experiment=experiment, palette='Soft',
        ))
        bars = [t for t in result.figure.data if t.type == 'bar']
        assert bars[0].marker.line.color == self.SOFT[0]


class TestLipidDistribution:
    """lc.lipid_distribution is the volcano page's Individual Lipid
    Analysis: the same figure, with the volcano test's brackets."""

    LIPIDS = ["PC 16:0_18:1", "SM d18:1_16:0", "PE 16:0_16:0"]

    def test_one_panel_per_lipid(self, lc):
        fig = lc.lipid_distribution("WT", "KO", self.LIPIDS).figure
        titles = [a.text for a in fig.layout.annotations][:3]
        assert titles == [f"<b>{name}</b>" for name in self.LIPIDS]

    def test_brackets_use_the_volcano_p_values(self, lc):
        from app.services.plotting._shared import p_value_to_marker
        res = lc.lipid_distribution("WT", "KO", self.LIPIDS)
        vdf = lc.volcano("WT", "KO").data.set_index("LipidMolec")
        expected = [p_value_to_marker(vdf.loc[n, "pValue"]) or "ns" for n in self.LIPIDS]
        assert [a.text for a in res.figure.layout.annotations][3:6] == expected
        assert list(res.data["LipidMolec"]) == self.LIPIDS

    def test_correction_uses_adjusted_p(self, lc):
        res = lc.lipid_distribution("WT", "KO", self.LIPIDS, correction="fdr_bh")
        assert "adjusted p" in res.figure.layout.annotations[-1].text
        assert "unadjusted" not in res.figure.layout.annotations[-1].text

    def test_box_style(self, lc):
        fig = lc.lipid_distribution("WT", "KO", self.LIPIDS[:1], style="box").figure
        assert {t.type for t in fig.data} == {"box"}

    def test_states_the_method(self, lc):
        lc.lipid_distribution("WT", "KO", self.LIPIDS[:1])
        assert any("Volcano plot (KO vs WT)" in line for line in lc.methods_used)

    def test_crosses_the_process_boundary(self, df, lc):
        from app.services.ai_chat.sandbox import SandboxService
        res = SandboxService.execute(
            "fig = lc.lipid_distribution('WT', 'KO', ['PC 16:0_18:1']).figure",
            df, lc=lc,
        )
        assert res.success, res.error_message
        assert res.figure is not None


class TestThreeGroupsAndDunnett:
    """lc.lipid_panels (the Individual Lipid Panels page) and the post-hoc
    choice on the class-level helpers."""

    @pytest.fixture
    def lc3(self, df):
        three = df.copy()
        for ko, new in zip(("s4", "s5", "s6"), ("s7", "s8", "s9")):
            three[f"concentration[{new}]"] = three[f"concentration[{ko}]"] * 0.5
        return PipelineAPI(three, ExperimentConfig(
            conditions_list=["WT", "KO", "KO2"], number_of_samples_list=[3, 3, 3],
        ))

    def test_lipid_panels_runs_the_pages_analysis(self, lc3):
        res = lc3.lipid_panels(["PE 18:0_20:4", "PC 16:0_18:1"])
        assert res.figure is not None
        assert set(res.data["Condition"]) == {"WT", "KO", "KO2"}
        summary = res.raw.stat_summary
        assert set(summary.results) == {"PE 18:0_20:4", "PC 16:0_18:1"}
        # The page's default: Manual, Level 1 uncorrected, Tukey for 3+ conditions.
        assert summary.test_info["correction"] == "uncorrected"
        assert summary.test_info["posthoc"] == "tukey"
        note = next(m for m in lc3.methods_used if "Lipid panel significance" in m)
        assert "no multiple-testing correction" in note
        assert "Level 1 uncorrected, as on the Volcano Plot" in note
        assert "changed on request" not in note

    def test_lipid_panels_takes_a_level_1_correction(self, lc3):
        res = lc3.lipid_panels(["PE 18:0_20:4", "PC 16:0_18:1"], correction="fdr_bh")
        assert res.raw.stat_summary.test_info["correction"] == "fdr_bh"
        note = next(m for m in lc3.methods_used if "Lipid panel" in m)
        assert "Benjamini-Hochberg" in note and "changed on request" in note

    def test_lipid_panels_with_dunnett(self, lc3):
        res = lc3.lipid_panels(["PE 18:0_20:4"], posthoc="dunnett", control="WT")
        pairs = res.raw.stat_summary.posthoc_results["PE 18:0_20:4"]
        assert [(p.group1, p.group2) for p in pairs] == [("WT", "KO"), ("WT", "KO2")]
        note = next(m for m in lc3.methods_used if "Lipid panel" in m)
        assert "Dunnett's post-hoc tests against WT" in note
        assert "changed on request" in note

    def test_lipid_panels_give_their_p_values_as_a_table(self, lc3):
        """AI code dug into raw.stat_summary with getattr, which the sandbox
        blocks: the panels turn failed (2026-12-15 evals)."""
        res = lc3.lipid_panels(["PE 18:0_20:4"], posthoc="dunnett", control="WT")
        summary = res.raw.stat_summary
        assert list(res.stats["Comparison"]) == [
            "All: WT, KO, KO2", "WT vs KO", "WT vs KO2"]
        assert res.stats["p_value"].iloc[0] == summary.results["PE 18:0_20:4"].p_value
        assert list(res.stats["adj_p_value"].iloc[1:]) == [
            p.adjusted_p_value for p in summary.posthoc_results["PE 18:0_20:4"]]

    def test_two_condition_panels_name_the_pair(self, lc):
        res = lc.lipid_panels(["PE 18:0_20:4"])
        assert list(res.stats["Comparison"]) == ["WT vs KO"]

    def test_panels_stats_read_in_the_sandbox(self, lc3):
        from app.services.ai_chat.sandbox import SandboxService
        res = SandboxService.execute(
            "r = lc.lipid_panels(['PE 18:0_20:4'])\nresult_df = r.stats",
            lc3._df, lc=lc3,
        )
        assert res.success, res.error_message
        assert len(res.result_df) == 4  # the test across, then 3 Tukey pairs

    def test_saturation_takes_a_posthoc(self, lc3):
        res = next(iter(lc3.saturation(posthoc="dunnett", control="KO").values()))
        assert res.raw.stat_summary.test_info["control"] == "KO"

    def test_bar_chart_takes_a_posthoc(self, lc3, monkeypatch):
        from app.services.statistical_testing import StatisticalTestingService
        seen = []
        real = StatisticalTestingService.run_class_level_tests
        monkeypatch.setattr(
            StatisticalTestingService, "run_class_level_tests",
            lambda *a, **k: seen.append(a[4] if len(a) > 4 else k["config"]) or real(*a, **k),
        )
        lc3.bar_chart(posthoc="dunnett", control="KO")
        assert (seen[-1].posthoc_correction, seen[-1].control_condition) == ("dunnett", "KO")
        assert seen[-1].mode == "manual"
        lc3.bar_chart()
        assert seen[-1].mode == "auto"

    def test_dunnett_without_a_control_says_what_to_pass(self, lc3):
        with pytest.raises(ValueError, match="control=<condition name>"):
            lc3.bar_chart(posthoc="dunnett")


class TestRegroup:
    """2026-12 logs: users pool conditions ('treat KO-A and KO-B as one
    knockout', 'ignore the blanks'), and `lc` took only the experiment's
    conditions, so the AI wrote its own t-tests in about 37 turns."""

    @pytest.fixture
    def split(self, df):
        # The canonical data with KO split in two: s4-s5 KO-A, s6 KO-B, and a
        # blank condition in front to leave out.
        blank = df["concentration[s1]"] * 0.01
        shifted = df.rename(columns={
            f"concentration[s{i}]": f"concentration[s{i + 1}]" for i in range(1, 7)
        })
        shifted.insert(shifted.columns.get_loc("concentration[s2]"),
                       "concentration[s1]", blank)
        experiment = ExperimentConfig(
            conditions_list=["Blank", "WT", "KO-A", "KO-B"],
            number_of_samples_list=[1, 3, 2, 1],
        )
        return PipelineAPI(shifted, experiment, bqc_label="Blank")

    def test_pooled_conditions_give_the_pipeline_numbers(self, split, lc):
        pooled = split.regroup({"WT": ["WT"], "KO": ["KO-A", "KO-B"]})
        assert pooled.conditions() == ["WT", "KO"]
        pd.testing.assert_frame_equal(
            pooled.compare_species("WT", "KO"), lc.compare_species("WT", "KO"),
        )
        pd.testing.assert_frame_equal(
            pooled.compare_classes(), lc.compare_classes(),
        )

    def test_samples_for_names_the_users_columns(self, split):
        """2026-12-10 logs: after pooling, the AI summed df's columns for
        pooled.samples_for('sgControl'), which named the renumbered copy's
        s1-s4: in df, QC samples. Every class fold change came out near 0
        and contradicted lc's own plots."""
        pooled = split.regroup({"WT": ["WT"], "KO": ["KO-A", "KO-B"]})
        assert pooled.samples_for("WT") == split.samples_for("WT") == ["s2", "s3", "s4"]
        assert pooled.samples_for("KO") == ["s5", "s6", "s7"]
        # df's columns by those names hold the values the pooled lc analyses.
        for condition in ("WT", "KO"):
            mine = split._df[[f"concentration[{s}]" for s in pooled.samples_for(condition)]]
            its = pooled._df[[f"concentration[{s}]" for s in pooled._own_samples(condition)]]
            np.testing.assert_array_equal(mine.to_numpy(), its.to_numpy())

    def test_sample_columns_are_dfs_columns(self, split):
        """2026-12-30 eval: the AI selected df[pooled.samples_for(...)],
        bare names, and got a KeyError."""
        pooled = split.regroup({"WT": ["WT"], "KO": ["KO-A", "KO-B"]})
        assert pooled.sample_columns("KO") == [
            "concentration[s5]", "concentration[s6]", "concentration[s7]"]
        assert set(pooled.sample_columns("WT")) <= set(split._df.columns)

    def test_regrouping_twice_still_names_the_users_columns(self, split):
        once = split.regroup({"WT": ["WT"], "KO": ["KO-A", "KO-B"]})
        twice = once.regroup({"KO": ["KO"]})
        assert twice.samples_for("KO") == ["s5", "s6", "s7"]

    def test_the_order_of_the_groups_is_the_new_order(self, lc):
        swapped = lc.regroup({"KO": ["KO"], "WT": ["WT"]})
        assert swapped.conditions() == ["KO", "WT"]
        pd.testing.assert_frame_equal(
            swapped.compare_species("WT", "KO"), lc.compare_species("WT", "KO"),
        )

    def test_the_user_is_told_what_was_pooled_and_left_out(self, split):
        pooled = split.regroup({"WT": ["WT"], "KO": ["KO-A", "KO-B"]})
        pooled.compare_species("WT", "KO")
        assert split.methods_used[0] == (
            "Conditions regrouped on request: WT = WT; KO = KO-A + KO-B; "
            "left out: Blank."
        )
        assert pooled.methods_used is split.methods_used
        assert any("Welch" in m for m in split.methods_used[1:])

    def test_the_bqc_stays_the_bqc_only_on_its_own(self, split):
        kept = split.regroup({"QC": ["Blank"], "WT": ["WT"], "KO": ["KO-A"]})
        assert kept._bqc_label == "QC"
        merged = split.regroup({"All": ["Blank", "WT"], "KO": ["KO-A"]})
        assert merged._bqc_label is None

    @pytest.mark.parametrize("groups, message", [
        ({"KO": ["nope"]}, "Unknown condition"),
        ({"A": ["WT"], "B": ["WT", "KO"]}, "only one group"),
        ({"A": []}, "at least one condition"),
        ({}, "at least one condition"),
    ])
    def test_bad_groups_explain_themselves(self, lc, groups, message):
        with pytest.raises(ValueError, match=message):
            lc.regroup(groups)

    def test_intensity_columns_regroup_too(self, df, experiment):
        intensity = df.rename(columns=lambda c: c.replace("concentration[", "intensity["))
        lc = PipelineAPI(intensity, experiment)
        pooled = lc.regroup({"KO": ["KO"], "WT": ["WT"]})
        assert pooled.samples_for("KO") == ["s4", "s5", "s6"]  # the user's names
        pd.testing.assert_frame_equal(
            pooled.compare_species("WT", "KO"), lc.compare_species("WT", "KO"),
        )

    def test_regroup_runs_in_the_sandbox_and_reports_it(self, split):
        from app.services.ai_chat.sandbox import SandboxService
        res = SandboxService.execute(
            "pooled = lc.regroup({'WT': ['WT'], 'KO': ['KO-A', 'KO-B']})\n"
            "result_df = pooled.compare_species('WT', 'KO')",
            split._df, lc=split,
        )
        assert res.success, res.error_message
        assert set(res.result_df.loc[res.result_df["significant"],
                                     "LipidMolec"]) == PLANTED
        assert any("regrouped" in m for m in res.methods)


class TestRtCheck:
    """lc.rt_check is the Quality Check page's retention time check."""

    @pytest.fixture
    def rt_lc(self, experiment):
        return PipelineAPI(ref.load_rt_trend(), experiment)

    def _flagged(self, result):
        return set(result.data.loc[result.data["Flagged"], "LipidMolec"])

    def test_flags_the_planted_species_at_the_pages_defaults(self, rt_lc):
        from app.workflows.quality_check import QualityCheckWorkflow
        result = rt_lc.rt_check()
        assert self._flagged(result) == set(ref.RT_OFF_TREND)
        page = QualityCheckWorkflow.check_retention_time_model(ref.load_rt_trend(), 3.0, 0.2)
        assert self._flagged(result) == set(page.flagged_lipids)
        assert "the Quality Check page's defaults" in rt_lc.methods_used[-1]

    def test_settings_are_honoured(self, rt_lc):
        assert self._flagged(rt_lc.rt_check(min_deviation=0.5)) == {"PC 34:2", "PC 38:4"}
        assert "0.5 min" in rt_lc.methods_used[-1]
        assert "defaults" not in rt_lc.methods_used[-1]

    def test_figure_and_groups(self, rt_lc):
        result = rt_lc.rt_check(group="PE")
        assert result.figure.layout.title.text == "PE"
        assert list(result.raw.groups["Group"]) == ["PC", "PE"]

    def test_without_retention_times_says_why(self, lc):
        with pytest.raises(ValueError, match="no retention times"):
            lc.rt_check()

    def test_crosses_the_process_boundary(self, rt_lc):
        from app.services.ai_chat.sandbox import SandboxService
        res = SandboxService.execute(
            "r = lc.rt_check()\n"
            "fig = r.figure\n"
            "result_df = r.data[r.data['Flagged']].merge(r.raw.groups, on='Group')",
            ref.load_rt_trend(), lc=rt_lc,
        )
        assert res.success, res.error_message
        assert res.figure is not None
        assert set(res.result_df["LipidMolec"]) == set(ref.RT_OFF_TREND)

