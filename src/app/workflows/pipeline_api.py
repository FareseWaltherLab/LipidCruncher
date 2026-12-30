"""
The ``lc`` namespace exposed to AI-generated sandbox code.

Gives AI-generated code direct access to LipidCruncher's own pipeline
services, so questions the main pipeline can already answer are answered
*by the pipeline* instead of being re-derived with looser ad-hoc
statistics. The AI is instructed (see ``prompt_templates``) to check this
catalog first and only write from-scratch code when nothing here fits.

Lives in the workflows layer because it delegates to ``AnalysisWorkflow``
for the plots; a service may not import a workflow. The sandbox therefore
receives a constructed instance rather than building one itself.

Pure — no Streamlit. Bound to one DataFrame + ExperimentConfig and
injected into the sandbox globals as ``lc``.
"""
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats

from ..constants import DEFAULT_CONDITION_PALETTE
from ..models.experiment import ExperimentConfig
from ..models.statistics import StatisticalTestConfig
from ..services.plotting._shared import generate_condition_color_mapping
from ..services.plotting.retention_time import RetentionTimePlotterService
from ..services.plotting.volcano_plot import VolcanoPlotterService
from ..services.retention_time_model import DEFAULT_MIN_DEVIATION, DEFAULT_THRESHOLD
from ..services.standards import StandardsService
from ..services.statistical_testing import StatisticalTestingService
from .quality_check import QualityCheckWorkflow


# The main app's own defaults, so `lc` answers match what the user sees on
# the analysis pages: the Volcano page runs a parametric test with no
# multiple-testing correction; the Bar Chart and Saturation pages run in
# Auto mode. `tests/ui/test_pipeline_api_defaults.py` pins these to the
# pages' untouched widgets.
VOLCANO_STATS = StatisticalTestConfig.create_manual(
    test_type='parametric',
    correction_method='uncorrected',
    posthoc_correction='uncorrected',
)
CLASS_STATS = StatisticalTestConfig.create_auto()

_CORRECTION_TEXT = {
    'uncorrected': 'no multiple-testing correction',
    'fdr_bh': 'Benjamini-Hochberg FDR correction',
    'bonferroni': 'Bonferroni correction',
}
_POSTHOC_TEXT = {
    'uncorrected': 'uncorrected pairwise post-hoc tests',
    'tukey': "Tukey's HSD post-hoc tests",
    'bonferroni': 'Bonferroni-corrected pairwise post-hoc tests',
    'dunnett': "Dunnett's post-hoc tests against {control}",
}


def describe_stats(what: str, summary, default_note: str) -> str:
    """One plain-language line saying which statistical choices were made."""
    info = summary.test_info if summary is not None else {}
    tests = sorted({r.test_name for r in summary.results.values()}) \
        if summary is not None else []
    test = ", ".join(tests) or info.get('test_type', 'no test run')
    if info.get('transform') == 'log10':
        test += " on log10-transformed values (zeros replaced)"
    parts = [test]
    parts.append(_CORRECTION_TEXT.get(info.get('correction'), 'no correction'))
    if summary is not None and summary.posthoc_results:
        parts.append(_POSTHOC_TEXT.get(info.get('posthoc'), 'post-hoc tests').format(
            control=info.get('control')))
    alpha = (summary.parameters.get('alpha') if summary is not None else None)
    if alpha is not None:
        parts.append(f"significance at p < {alpha:g}")
    return f"{what}: " + "; ".join(parts) + f". {default_note}"


def _sample_columns(df: pd.DataFrame, prefix: str) -> List[str]:
    return [c for c in df.columns
            if c.startswith(f'{prefix}[') and c.endswith(']')]


def _as_concentration_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Return a frame whose sample columns are named ``concentration[sN]``.

    The statistics services address sample columns as ``concentration[sN]``.
    Data normalized by intensity carries ``intensity[sN]`` instead, so
    rename a copy rather than duplicating the service logic.
    """
    if _sample_columns(df, 'concentration'):
        return df
    intensity_cols = _sample_columns(df, 'intensity')
    if not intensity_cols:
        return df
    rename = {
        c: f"concentration[{c[len('intensity['):-1]}]"
        for c in intensity_cols
    }
    return df.rename(columns=rename)


@dataclass(frozen=True)
class LCResult:
    """Uniform return shape for every ``lc`` plot helper.

    ``figure`` is LipidCruncher's own Plotly figure — assign it to ``fig``
    to display it. ``data`` is the frame behind it. ``raw`` is the
    workflow's native result object for anything else it carries.
    ``stats``, where a helper sets it, is its p-values as a DataFrame.
    """
    figure: Any = None
    data: Any = None
    raw: Any = None
    stats: Any = None


def _panel_stats(summary, conditions: List[str]) -> pd.DataFrame:
    """The panels' p-values as a table, so AI code reads them without
    digging into the summary's objects (``getattr`` is blocked there)."""
    overall = (" vs ".join(conditions) if len(conditions) == 2
               else "All: " + ", ".join(conditions))
    rows = []
    for lipid, r in (summary.results.items() if summary else ()):
        rows.append((lipid, overall, r.test_name, r.p_value,
                     r.adjusted_p_value, r.significant))
        for p in summary.posthoc_results.get(lipid, []):
            rows.append((lipid, f"{p.group1} vs {p.group2}", p.test_name,
                         p.p_value, p.adjusted_p_value, p.significant))
    return pd.DataFrame(rows, columns=[
        "Lipid", "Comparison", "Test", "p_value", "adj_p_value", "significant",
    ])


class PipelineAPI:
    """LipidCruncher pipeline capabilities, callable from sandbox code.

    Exposed to AI-generated code as ``lc``. Statistics come back as plain
    DataFrames, plots as ``LCResult`` (or a dict of them), introspection as
    lists. Every method that runs statistics uses the main app's defaults
    for that analysis and records the choices it made in
    ``methods_used``, which the app shows the user with the answer.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        experiment: Optional[ExperimentConfig] = None,
        bqc_label: Optional[str] = None,
        palette: str = DEFAULT_CONDITION_PALETTE,
    ):
        self._df = df
        self._experiment = experiment
        self._bqc_label = bqc_label
        # The sidebar's condition color scheme, so lc's figures match the app's.
        self._palette = palette
        self.methods_used: List[str] = []
        # On a regrouped lc: each renumbered sample's name in the user's df.
        self._source_names: Dict[str, str] = {}

    def with_dataframe(self, df: pd.DataFrame) -> "PipelineAPI":
        """Return a copy bound to ``df``.

        The sandbox coerces sample columns to numeric before exposing the
        frame; this rebinds ``lc`` to that same prepared copy so both see
        identical data.
        """
        return PipelineAPI(df, self._experiment, self._bqc_label, self._palette)

    def regroup(self, groups: Dict[str, List[str]]) -> "PipelineAPI":
        """Return ``lc`` over the same data with the conditions grouped anew.

        ``groups`` maps each new condition to the experiment's conditions it
        pools, in order: ``{'KO': ['KO-A', 'KO-B'], 'WT': ['WT']}``.
        Conditions in no group are left out (QC or blank samples), and one
        condition alone may be renamed. Every method of the returned ``lc``
        then runs as the main app would on that experiment. Users pool
        conditions often (2026-12 logs), and without this the AI wrote its
        own tests.
        """
        self._require_experiment()
        names = list(self._experiment.conditions_list)
        members = [c for pooled in groups.values() for c in pooled]
        unknown = [c for c in members if c not in names]
        if unknown:
            raise ValueError(
                f"Unknown condition(s) {unknown}. Available conditions: {names}"
            )
        if len(set(members)) != len(members):
            raise ValueError("A condition can be in only one group.")
        if not groups or not all(groups.values()):
            raise ValueError("Every group needs at least one condition.")

        prefix = ('concentration' if _sample_columns(self._df, 'concentration')
                  else 'intensity')
        samples = [s for c in members for s in self._experiment.samples_for(c)]
        old = [f'{prefix}[{s}]' for s in samples]
        pooled = self._df[old].set_axis(
            [f'{prefix}[s{i}]' for i in range(1, len(old) + 1)], axis=1,
        )
        df = pd.concat(
            [self._df.drop(columns=_sample_columns(self._df, prefix)), pooled],
            axis=1,
        )
        experiment = ExperimentConfig(
            conditions_list=list(groups),
            number_of_samples_list=[
                sum(len(self._experiment.samples_for(c)) for c in pooled_names)
                for pooled_names in groups.values()
            ],
        )
        bqc = next((new for new, pooled_names in groups.items()
                    if list(pooled_names) == [self._bqc_label]), None)
        regrouped = PipelineAPI(df, experiment, bqc, self._palette)
        # samples_for names the user's columns, not the renumbered copy's
        # (2026-12-10: s1-s4 of the copy were the controls, but QC in df).
        regrouped._source_names = {
            f's{i}': self._source_names.get(s, s)
            for i, s in enumerate(samples, start=1)
        }
        # One list, so the app reports what the regrouped lc ran too.
        regrouped.methods_used = self.methods_used
        described = "; ".join(f"{new} = {' + '.join(pooled_names)}"
                              for new, pooled_names in groups.items())
        left_out = [c for c in names if c not in members]
        self._note(
            f"Conditions regrouped on request: {described}"
            + (f"; left out: {', '.join(left_out)}" if left_out else "") + "."
        )
        return regrouped

    # -- introspection ------------------------------------------------

    def conditions(self) -> List[str]:
        """Return the experiment's condition names."""
        self._require_experiment()
        return list(self._experiment.conditions_list)

    def condition_colors(self) -> Dict[str, str]:
        """Condition -> color in the user's chosen color scheme, as the
        app's figures color each condition."""
        self._require_experiment()
        return generate_condition_color_mapping(
            self._experiment.conditions_list, self._palette,
        )

    def samples_for(self, condition: str) -> List[str]:
        """Return the sample names belonging to ``condition``, as the
        columns of the user's ``df`` name them, also on a regrouped ``lc``
        (whose own copy of the data is renumbered)."""
        return [self._source_names.get(s, s) for s in self._own_samples(condition)]

    def sample_columns(self, condition: str) -> List[str]:
        """Return the columns of the user's ``df`` holding ``condition``'s
        samples (``concentration[s4]``, ...), also on a regrouped ``lc``.
        The AI used ``samples_for``'s bare names as columns (2026-12-30
        eval), a KeyError."""
        prefix = ('concentration' if _sample_columns(self._df, 'concentration')
                  else 'intensity')
        return [f'{prefix}[{s}]' for s in self.samples_for(condition)]

    def _own_samples(self, condition: str) -> List[str]:
        """The sample names of ``condition`` in this lc's own data."""
        self._require_experiment()
        names = list(self._experiment.conditions_list)
        if condition not in names:
            raise ValueError(
                f"Unknown condition '{condition}'. "
                f"Available conditions: {names}"
            )
        idx = names.index(condition)
        return list(self._experiment.individual_samples_list[idx])

    # -- statistics ---------------------------------------------------

    def compare_species(
        self,
        control: str,
        experimental: str,
        alpha: float = 0.05,
        test_type: str = VOLCANO_STATS.test_type,
        correction: str = VOLCANO_STATS.correction_method,
    ) -> pd.DataFrame:
        """Per-lipid statistical comparison between two conditions.

        Runs LipidCruncher's species-level method — the engine behind the
        volcano plot — with the Volcano page's defaults: Welch's t-test on
        zero-replaced, log10-transformed concentrations, no multiple-testing
        correction.

        Args:
            control: Control condition name (e.g. 'WT').
            experimental: Experimental condition name (e.g. 'ADGAT-DKO').
            alpha: Significance threshold.
            test_type: 'parametric' (Welch's t-test) or 'non_parametric'
                (Mann-Whitney U).
            correction: 'uncorrected', 'fdr_bh' or 'bonferroni'.

        Returns:
            DataFrame with one row per tested lipid and columns
            ``LipidMolec``, ``ClassKey``, ``p_value``, ``adj_p_value``,
            ``log2FC`` (experimental / control), ``significant``,
            sorted by ``adj_p_value`` ascending. Lipids the pipeline skips
            (fewer than 2 valid replicates, or all-zero in a condition)
            are absent, exactly as in the main pipeline.
        """
        self._require_experiment()
        frame = self._frame()
        config = self._species_config(test_type, correction, alpha)

        summary = StatisticalTestingService.run_species_level_tests(
            df=frame,
            control_samples=self._own_samples(control),
            experimental_samples=self._own_samples(experimental),
            config=config,
        )
        self._note_species(
            f"Species comparison ({experimental} vs {control})", summary, config,
        )

        class_by_lipid = {}
        if 'LipidMolec' in frame.columns and 'ClassKey' in frame.columns:
            class_by_lipid = dict(
                zip(frame['LipidMolec'], frame['ClassKey'])
            )

        rows = [{
            'LipidMolec': lipid,
            'ClassKey': class_by_lipid.get(lipid),
            'p_value': r.p_value,
            'adj_p_value': r.adjusted_p_value,
            'log2FC': r.effect_size,
            'significant': r.significant,
        } for lipid, r in summary.results.items()]

        out = pd.DataFrame(rows)
        if out.empty:
            return out
        # Stable sort so tied adjusted p-values keep a deterministic order
        # (matches the eval reference implementation).
        return out.sort_values(
            'adj_p_value', kind='stable'
        ).reset_index(drop=True)

    def compare_classes(
        self,
        conditions: Optional[List[str]] = None,
        classes: Optional[List[str]] = None,
        alpha: float = 0.05,
    ) -> pd.DataFrame:
        """Class-level statistical comparison across conditions.

        Sums species concentrations per class per sample, then compares
        across the given conditions using LipidCruncher's class-level
        method (the engine behind the abundance bar chart), in Auto mode
        like the Bar Chart page: the test and corrections are chosen from
        the number of conditions and classes.

        Args:
            conditions: Condition names to compare. Defaults to the Bar
                Chart page's: conditions with 2+ samples, BQC left out.
            classes: Lipid classes to test. Defaults to all in the data.
            alpha: Significance threshold.

        Returns:
            DataFrame with ``ClassKey``, ``p_value``, ``adj_p_value``,
            ``significant``, sorted by ``adj_p_value`` ascending.
        """
        self._require_experiment()
        frame = self._frame()

        conditions = self._bar_chart_conditions(conditions)
        if classes is None:
            classes = sorted(frame['ClassKey'].dropna().unique().tolist())

        summary = StatisticalTestingService.run_class_level_tests(
            df=frame,
            experiment=self._experiment,
            selected_conditions=conditions,
            selected_classes=classes,
            config=CLASS_STATS.model_copy(update={'alpha': alpha}),
        )
        self._note_class("Class comparison", summary)

        rows = [{
            'ClassKey': key,
            'p_value': r.p_value,
            'adj_p_value': r.adjusted_p_value,
            'significant': r.significant,
        } for key, r in summary.results.items()]

        out = pd.DataFrame(rows)
        if out.empty:
            return out
        return out.sort_values(
            'adj_p_value', kind='stable'
        ).reset_index(drop=True)

    # -- descriptive --------------------------------------------------

    def class_summary(self) -> pd.DataFrame:
        """Per-class species counts and mean abundance.

        Returns:
            DataFrame with ``ClassKey``, ``n_species``, and
            ``mean_abundance`` (mean across all sample columns of the
            summed class concentration), sorted by ``n_species``
            descending.
        """
        frame = self._frame()
        sample_cols = _sample_columns(frame, 'concentration')
        if 'ClassKey' not in frame.columns:
            raise ValueError(
                "This dataset has no 'ClassKey' column, so per-class "
                "summaries are unavailable."
            )

        grouped = frame.groupby('ClassKey')
        out = pd.DataFrame({
            'ClassKey': list(grouped.groups.keys()),
            'n_species': grouped.size().values,
        })
        if sample_cols:
            out['mean_abundance'] = (
                grouped[sample_cols].sum().mean(axis=1).values
            )
        return out.sort_values(
            'n_species', ascending=False
        ).reset_index(drop=True)

    def correlations(
        self,
        classes: Optional[List[str]] = None,
        partner_classes: Optional[List[str]] = None,
        min_abs_r: float = 0.0,
        correction: str = VOLCANO_STATS.correction_method,
    ) -> pd.DataFrame:
        """Pearson correlation between species across all samples.

        Correlates each species of ``classes`` with each species of
        ``partner_classes`` the way the main app's QC correlation treats
        values: as they are, with a zero meaning not detected, so each pair
        is correlated over the samples where both were detected. All pairs
        at once, as matrix products: 30 x 872 species takes milliseconds,
        where a loop of ``scipy.stats.pearsonr`` overran the sandbox's time
        limit (2026-10-27).

        Args:
            classes: Lipid classes whose species to correlate. Defaults to all.
            partner_classes: Classes to correlate them with. Defaults to all.
            min_abs_r: Keep pairs with ``|r|`` at least this, of either sign.
            correction: 'uncorrected' (the Volcano page's default),
                'fdr_bh' or 'bonferroni', over every pair tested, before
                the ``min_abs_r`` filter.

        Returns:
            DataFrame with one row per pair (each pair once) and columns
            ``LipidMolec``, ``ClassKey``, ``PartnerMolec``, ``PartnerClass``,
            ``r`` (signed: negative is an inverse relationship),
            ``n_samples``, ``p_value``, ``adj_p_value``, sorted by ``|r|``
            descending. Pairs detected together in fewer than 3 samples
            are left out.
        """
        if correction not in _CORRECTION_TEXT:
            raise ValueError(
                f"Unknown correction '{correction}'. "
                f"Use one of {sorted(_CORRECTION_TEXT)}."
            )
        frame = self._frame()
        sample_cols = _sample_columns(frame, 'concentration')
        if (classes or partner_classes) and 'ClassKey' not in frame.columns:
            raise ValueError(
                "This dataset has no 'ClassKey' column, so species cannot "
                "be chosen by class."
            )
        keys = (frame['ClassKey'].to_numpy() if 'ClassKey' in frame.columns
                else np.full(len(frame), None))
        in_a = np.isin(keys, classes) if classes else np.ones(len(frame), bool)
        in_b = (np.isin(keys, partner_classes) if partner_classes
                else np.ones(len(frame), bool))
        ia, ib = np.flatnonzero(in_a), np.flatnonzero(in_b)

        values = frame[sample_cols].to_numpy(float)
        values[values == 0] = np.nan
        # Centring each species changes no r, and keeps the sums of
        # squares below small enough not to lose precision.
        with np.errstate(all='ignore'):
            values = values - np.nanmean(values, axis=1, keepdims=True)
        seen = ~np.isnan(values)
        filled = np.where(seen, values, 0.0)
        a, b = filled[ia], filled[ib]
        sa, sb = seen[ia].astype(float), seen[ib].astype(float)

        # Sums over the samples each pair shares.
        n = sa @ sb.T
        sx, sy = a @ sb.T, sa @ b.T
        with np.errstate(all='ignore'):
            r = (n * (a @ b.T) - sx * sy) / np.sqrt(
                (n * ((a ** 2) @ sb.T) - sx ** 2)
                * (n * (sa @ (b ** 2).T) - sy ** 2)
            )
        r = np.clip(r, -1.0, 1.0)

        row, col = ia[:, None], ib[None, :]
        # Each pair once: a pair whose two species are both in both sets
        # appears twice, so keep the one with the earlier species first.
        keep = (n >= 3) & np.isfinite(r) & (row != col) & ~(
            in_a[col] & in_b[row] & (col < row)
        )
        r, n = r[keep], n[keep].astype(int)
        first = np.broadcast_to(row, keep.shape)[keep]
        second = np.broadcast_to(col, keep.shape)[keep]

        with np.errstate(all='ignore'):
            t = r * np.sqrt((n - 2) / (1 - r ** 2))
        p = 2 * stats.t.sf(np.abs(t), n - 2)
        _, adj_p = StatisticalTestingService.apply_correction(p, correction)

        names = frame['LipidMolec'].to_numpy()
        out = pd.DataFrame({
            'LipidMolec': names[first],
            'ClassKey': keys[first],
            'PartnerMolec': names[second],
            'PartnerClass': keys[second],
            'r': r,
            'n_samples': n,
            'p_value': p,
            'adj_p_value': adj_p,
        })
        self._note(
            f"Species correlations: Pearson r across {len(sample_cols)} "
            f"samples on the values as they are, zeros counted as not "
            f"detected (as in the main app's QC correlation), pairs detected "
            f"together in fewer than 3 samples left out; "
            f"{_CORRECTION_TEXT[correction]} over {len(out)} pairs."
        )
        out = out[out['r'].abs() >= min_abs_r]
        return out.iloc[
            np.argsort(-out['r'].abs().to_numpy(), kind='stable')
        ].reset_index(drop=True)

    # -- internals ----------------------------------------------------

    def _frame(self) -> pd.DataFrame:
        """The bound data as a concentration frame, one row per lipid.

        Every analysis here keys or sums by lipid, so two rows for one
        LipidMolec were silently merged (the later overwriting the earlier)
        or counted twice. Raw imports can have such rows: raw LipidSearch
        keeps every grade/quality candidate until Module 1 picks one.
        """
        frame = _as_concentration_frame(self._df)
        if 'LipidMolec' in frame.columns:
            names = frame['LipidMolec']
            dupes = names[names.duplicated()].unique()
            if len(dupes):
                examples = ", ".join(str(d) for d in dupes[:3])
                raise ValueError(
                    f"{len(dupes)} lipid(s) appear in more than one row "
                    f"(e.g. {examples}), so per-lipid statistics and totals "
                    f"would silently merge or double-count them. "
                    f"LipidCruncher's pipeline keeps one row per lipid "
                    f"(grade A>B>C>D, then highest TotalSmpIDRate(%)): use "
                    f"the normalized or QC-filtered import from the main "
                    f"pipeline, or build a one-row-per-lipid frame, say how, "
                    f"and pass it to lc.with_dataframe(...)."
                )
        return frame

    @staticmethod
    def _species_config(
        test_type: str, correction: str, alpha: float,
    ) -> StatisticalTestConfig:
        return VOLCANO_STATS.model_copy(update={
            'test_type': test_type,
            'correction_method': correction,
            'alpha': alpha,
        })

    def _note(self, line: str) -> None:
        if line not in self.methods_used:
            self.methods_used.append(line)

    def _note_species(self, what: str, summary, config) -> None:
        if (config.test_type, config.correction_method) == (
            VOLCANO_STATS.test_type, VOLCANO_STATS.correction_method,
        ):
            note = "These are the main app's Volcano defaults."
        else:
            note = ("Changed on request; the main app's Volcano page defaults "
                    "to a parametric test with no correction.")
        self._note(describe_stats(what, summary, note))

    def _note_class(self, what: str, summary, posthoc: Optional[str] = None) -> None:
        self._note(describe_stats(
            what, summary,
            "Auto mode, the main app's default on the Bar Chart and "
            "Saturation pages, chose these from the number of conditions "
            "and classes." if posthoc is None else
            "The post-hoc test was changed on request (Manual mode); the main "
            "app's pages default to Auto mode, which uses Tukey's HSD for 3+ "
            "conditions.",
        ))

    @staticmethod
    def _require_control(posthoc: Optional[str], control: Optional[str]) -> None:
        if posthoc == 'dunnett' and not control:
            raise ValueError(
                "posthoc='dunnett' compares each condition with a control: "
                "pass control=<condition name>."
            )

    @staticmethod
    def _class_config(
        posthoc: Optional[str], control: Optional[str],
    ) -> StatisticalTestConfig:
        """Auto mode, or the pages' Manual defaults with ``posthoc``."""
        if posthoc is None:
            return CLASS_STATS
        PipelineAPI._require_control(posthoc, control)
        return StatisticalTestConfig.create_manual(
            posthoc_correction=posthoc, control_condition=control,
        )

    @staticmethod
    def _panels_config(
        correction: Optional[str], posthoc: Optional[str], control: Optional[str],
    ) -> StatisticalTestConfig:
        """The Individual Lipid Panels page's default: Manual, Level 1
        uncorrected (the volcano's default), Level 2 Tukey's HSD."""
        PipelineAPI._require_control(posthoc, control)
        return StatisticalTestConfig.create_manual(
            correction_method=correction or 'uncorrected',
            posthoc_correction=posthoc or 'tukey', control_condition=control,
        )

    def _require_experiment(self) -> None:
        if self._experiment is None:
            raise ValueError(
                "No experiment is defined for this dataset, so conditions "
                "cannot be compared. Define the conditions and sample "
                "groups in the sidebar first."
            )

    # -- analysis plots -----------------------------------------------
    #
    # Each delegates to AnalysisWorkflow, i.e. the exact code path the main
    # app's own analysis pages use, so a figure produced here matches the
    # built-in one rather than approximating it.

    def _analysis(self):
        from .analysis import AnalysisWorkflow
        return AnalysisWorkflow

    def _conditions_or_all(self, conditions: Optional[List[str]]) -> List[str]:
        self._require_experiment()
        if conditions:
            return list(conditions)
        return self._analysis().get_all_conditions(self._experiment)

    def _bar_chart_conditions(self, conditions: Optional[List[str]]) -> List[str]:
        """``conditions``, or the Bar Chart page's default: conditions with
        2+ samples, BQC left out (a pooled technical control, not a group
        to compare), which is noted for the user."""
        self._require_experiment()
        if conditions:
            return list(conditions)
        eligible = self._analysis().get_eligible_conditions(self._experiment)
        if self._bqc_label in eligible:
            self._note(
                f"The BQC samples ({self._bqc_label}) are left out, as on the "
                "main app's Bar Chart page; name them in conditions= to "
                "include them."
            )
        return [c for c in eligible if c != self._bqc_label]

    def _classes_or_all(self, classes: Optional[List[str]]) -> List[str]:
        if classes:
            return list(classes)
        return self._analysis().get_available_classes(
            _as_concentration_frame(self._df)
        )

    @staticmethod
    def _check(result, what: str):
        """Surface a workflow's validation errors as a readable exception."""
        errors = getattr(result, 'validation_errors', None)
        if getattr(result, 'success', True) is False:
            detail = '; '.join(errors) if errors else 'unknown error'
            raise ValueError(f"{what} could not be produced: {detail}")
        return result

    def bar_chart(
        self,
        conditions: Optional[List[str]] = None,
        classes: Optional[List[str]] = None,
        scale: str = 'linear',
        with_stats: bool = True,
        posthoc: Optional[str] = None,
        control: Optional[str] = None,
    ) -> LCResult:
        """Class-level abundance bar chart (the app's Abundance Bar Chart).

        Args:
            conditions: Conditions to include. Defaults to the Bar Chart
                page's: conditions with 2+ samples, BQC left out.
            classes: Lipid classes to include. Defaults to all.
            scale: 'linear' or 'log10'.
            with_stats: Run the class-level tests and annotate significance.
            posthoc: None for Auto mode (the page's default), or the
                Level 2 test for 3+ conditions in Manual mode: 'tukey',
                'bonferroni', 'uncorrected' or 'dunnett'.
            control: The control condition, for posthoc='dunnett'.

        Returns:
            LCResult with ``figure`` and ``data`` (mean/std per class).
        """
        res = self._analysis().run_bar_chart(
            df=self._frame(),
            experiment=self._experiment,
            selected_conditions=self._bar_chart_conditions(conditions),
            selected_classes=self._classes_or_all(classes),
            stat_config=self._class_config(posthoc, control) if with_stats else None,
            scale=scale,
            palette=self._palette,
        )
        self._check(res, "Bar chart")
        if with_stats:
            self._note_class("Bar chart significance", res.stat_summary, posthoc)
        return LCResult(res.figure, res.abundance_df, res)

    def pie_charts(
        self,
        conditions: Optional[List[str]] = None,
        classes: Optional[List[str]] = None,
        species_class: Optional[str] = None,
    ) -> Dict[str, LCResult]:
        """Class-composition pie charts, one per condition.

        Args:
            species_class: When given (e.g. 'PG'), the slices are that
                class's species, each as a share of the class — the app's
                "Species within a class" view.

        Returns:
            Dict of condition name -> LCResult.
        """
        out = self._analysis().run_pie_charts(
            df=self._frame(),
            experiment=self._experiment,
            selected_conditions=self._conditions_or_all(conditions),
            selected_classes=self._classes_or_all(classes),
            species_class=species_class,
        )
        return {
            cond: LCResult(r.figure, r.data_df, r) for cond, r in out.items()
        }

    @staticmethod
    def combine_pies(pies: Dict[str, LCResult]) -> LCResult:
        """The app's pie charts stacked into one figure, as the Pie Charts
        page lays them out: each pie unchanged (slices, colors, title) with
        its own legend beside it.

        A turn shows one figure, and copying the traces into plain subplots
        would merge every pie's legend into one list (each label carries its
        condition's percentage), so this does the stacking.

        Args:
            pies: What ``pie_charts`` returned, or some of its entries.

        Returns:
            LCResult whose ``data`` is the pies' tables with a
            ``Condition`` column.
        """
        figures = [r.figure for r in pies.values()]
        if not figures or any(
            len(f.data) != 1 or f.data[0].type != 'pie' for f in figures
        ):
            raise ValueError(
                "combine_pies takes the dict lc.pie_charts returned"
            )
        heights = [f.layout.height for f in figures]
        gap = 40
        total = sum(heights) + gap * (len(figures) - 1)
        fig = make_subplots(
            rows=len(figures), cols=1,
            specs=[[{'type': 'domain'}]] * len(figures),
            row_heights=heights,
            vertical_spacing=gap / total,
            subplot_titles=[f.layout.title.text for f in figures],
        )
        for row, source in enumerate(figures, start=1):
            name = 'legend' if row == 1 else f'legend{row}'
            fig.add_trace(source.data[0], row=row, col=1)
            fig.data[-1].legend = name
            top = fig.get_subplot(row, 1).y[1]
            fig.update_layout({name: source.layout.legend.to_plotly_json()})
            fig.update_layout({name: dict(x=1.02, xanchor='left',
                                          y=top, yanchor='top')})
        first = figures[0].layout
        fig.update_layout(
            width=first.width, height=total + 50,
            margin=first.margin, plot_bgcolor=first.plot_bgcolor,
            paper_bgcolor=first.paper_bgcolor,
        )
        fig.update_annotations(font_color='black')
        data = pd.concat(
            [r.data.assign(Condition=c) for c, r in pies.items()],
            ignore_index=True,
        )
        return LCResult(fig, data, pies)

    def saturation(
        self,
        conditions: Optional[List[str]] = None,
        classes: Optional[List[str]] = None,
        plot_type: str = 'concentration',
        show_significance: bool = True,
        posthoc: Optional[str] = None,
        control: Optional[str] = None,
    ) -> Dict[str, LCResult]:
        """Saturation profile (SFA/MUFA/PUFA) per lipid class.

        Args:
            plot_type: 'concentration' or 'percentage'.
            posthoc, control: As for ``bar_chart``; posthoc defaults to 'tukey'.
            correction: Level 1 across the given lipids, 'fdr_bh' or
                'bonferroni'; default 'uncorrected'.

        Returns:
            Dict of lipid class -> LCResult, matching every other plot
            helper — so ``lc.saturation(classes=['TG'])['TG'].figure`` works
            the same way as ``lc.volcano(...).figure``. The shared
            statistical summary is on each result's ``raw``.
        """
        res = self._analysis().run_saturation(
            df=self._frame(),
            experiment=self._experiment,
            selected_conditions=self._conditions_or_all(conditions),
            selected_classes=self._classes_or_all(classes),
            stat_config=self._class_config(posthoc, control),
            plot_type=plot_type,
            show_significance=show_significance,
        )
        self._check(res, "Saturation plot")
        if show_significance:
            self._note_class("Saturation significance", res.stat_summary, posthoc)
        return {
            lipid_class: LCResult(figure, None, res)
            for lipid_class, figure in res.plots.items()
        }

    def chain_length(
        self,
        conditions: Optional[List[str]] = None,
        classes: Optional[List[str]] = None,
    ) -> LCResult:
        """Fatty-acid chain-length distribution (the app's Chain Length plot).

        Uses LipidCruncher's own chain-parsing rules, which decide how mixed
        species and sphingoid/ether chains are counted — do not re-derive
        these by parsing lipid names yourself.
        """
        res = self._analysis().run_chain_length(
            df=self._frame(),
            experiment=self._experiment,
            selected_conditions=self._conditions_or_all(conditions),
            selected_classes=self._classes_or_all(classes),
        )
        self._check(res, "Chain length plot")
        return LCResult(res.figure, res.per_condition_data, res)

    def fatty_acid_composition(
        self,
        lipid_class: str,
        conditions: Optional[List[str]] = None,
    ) -> LCResult:
        """Fatty-acid composition heatmap (FACH) for one lipid class."""
        res = self._analysis().run_fach(
            df=self._frame(),
            experiment=self._experiment,
            selected_class=lipid_class,
            selected_conditions=self._conditions_or_all(conditions),
        )
        self._check(res, "Fatty-acid composition plot")
        return LCResult(res.figure, res.data_dict, res)

    def pathway(self, control: str, experimental: str) -> LCResult:
        """Lipid pathway visualization comparing two conditions (the pathway
        page's data, drawn with its default layout)."""
        from ..services.plotting.pathway_viz import PathwayVizPlotterService

        self._require_experiment()
        data = self._analysis().compute_pathway_data(
            df=self._frame(),
            experiment=self._experiment,
            control=control,
            experimental=experimental,
        )
        figure, _ = PathwayVizPlotterService.create_pathway_viz(
            data.fold_change_df, data.saturation_df,
        )
        return LCResult(figure, data.fold_change_df, data)

    def volcano(
        self,
        control: str,
        experimental: str,
        classes: Optional[List[str]] = None,
        p_threshold: float = 0.05,
        fc_threshold: float = 1.0,
        test_type: str = VOLCANO_STATS.test_type,
        correction: str = VOLCANO_STATS.correction_method,
    ) -> LCResult:
        """The app's volcano plot for two conditions.

        Same statistics and defaults as ``compare_species``; use this when
        the user wants the plot, and ``compare_species`` when they want the
        numbers.
        """
        self._require_experiment()
        config = self._species_config(test_type, correction, p_threshold)
        res = self._analysis().run_volcano(
            df=self._frame(),
            experiment=self._experiment,
            control=control,
            experimental=experimental,
            selected_classes=self._classes_or_all(classes),
            stat_config=config,
            p_threshold=p_threshold,
            fc_threshold=fc_threshold,
        )
        self._check(res, "Volcano plot")
        self._note_species(
            f"Volcano plot ({experimental} vs {control})",
            res.stat_summary, config,
        )
        return LCResult(res.figure, res.volcano_data.volcano_df, res)

    def lipid_distribution(
        self,
        control: str,
        experimental: str,
        lipids: List[str],
        style: str = 'bar',
        test_type: str = VOLCANO_STATS.test_type,
        correction: str = VOLCANO_STATS.correction_method,
    ) -> LCResult:
        """The volcano page's Individual Lipid Analysis for ``lipids``.

        One panel per lipid: a bar (mean ± SD) or, with ``style='box'``, a
        box per condition, a dot for each sample, and a bracket with the
        volcano test's significance for that lipid (same statistics and
        defaults as ``volcano``).

        Returns:
            LCResult with ``figure`` and ``data`` (the lipids' volcano rows).
        """
        volcano = self.volcano(
            control, experimental, test_type=test_type, correction=correction,
        )
        vdf = volcano.data
        p_values, p_label = VolcanoPlotterService.distribution_p_values(
            vdf, lipids, use_adjusted_p=correction != 'uncorrected',
        )
        figure = VolcanoPlotterService.create_distribution_plot(
            self._frame(), list(lipids), [control, experimental],
            self._experiment, p_values=p_values, p_label=p_label,
            style=style, palette=self._palette,
        )
        rows = vdf[vdf['LipidMolec'].isin(lipids)].reset_index(drop=True)
        return LCResult(figure, rows, volcano.raw)

    def lipid_panels(
        self,
        lipids: List[str],
        conditions: Optional[List[str]] = None,
        style: str = 'bar',
        posthoc: Optional[str] = None,
        control: Optional[str] = None,
        correction: Optional[str] = None,
    ) -> LCResult:
        """The app's Individual Lipid Panels: one panel per lipid across
        any number of conditions, each lipid tested as the bar chart tests a
        class, brackets on the significant pairs. Defaults to the page's
        Manual settings: Level 1 uncorrected, as on the volcano, and Tukey's
        HSD for 3+ conditions.

        Args:
            lipids: Lipid names, as in ``LipidMolec``.
            conditions: Defaults to the page's: conditions with 2+ samples,
                BQC left out.
            style: 'bar' (mean ± SD) or 'box'.
            posthoc, control: As for ``bar_chart``; posthoc defaults to 'tukey'.
            correction: Level 1 across the given lipids, 'fdr_bh' or
                'bonferroni'; default 'uncorrected'.

        Returns:
            LCResult with ``figure``, ``data`` (Lipid, Condition, Sample,
            Concentration) and ``stats``: per lipid, the test across the
            conditions, then each post-hoc pair (Lipid, Comparison, Test,
            p_value, adj_p_value, significant).
        """
        conditions = self._bar_chart_conditions(conditions)
        res = self._analysis().run_lipid_panels(
            self._frame(), self._experiment, conditions,
            list(lipids), self._panels_config(correction, posthoc, control),
            style=style, palette=self._palette,
        )
        if res.stat_summary is not None:
            note = ("The Individual Lipid Panels page defaults to Manual mode "
                    "with Level 1 uncorrected, as on the Volcano Plot, and "
                    "Tukey's HSD for 3+ conditions.")
            if correction or posthoc:
                note = "Settings changed on request. " + note
            self._note(describe_stats("Lipid panel significance", res.stat_summary, note))
        return LCResult(res.figure, res.data, res,
                        stats=_panel_stats(res.stat_summary, conditions))

    def heatmap(
        self,
        conditions: Optional[List[str]] = None,
        classes: Optional[List[str]] = None,
        heatmap_type: str = 'regular',
        n_clusters: int = 3,
    ) -> LCResult:
        """Lipidomic heatmap of z-scores.

        Args:
            heatmap_type: 'regular', 'clustered', 'class_grouped' (species
                grouped by class) or 'class_aggregated' (class totals; the
                app's page opens on this one).
            n_clusters: Cluster count when clustered.
        """
        res = self._analysis().run_heatmap(
            df=self._frame(),
            experiment=self._experiment,
            selected_conditions=self._conditions_or_all(conditions),
            selected_classes=self._classes_or_all(classes),
            heatmap_type=heatmap_type,
            n_clusters=n_clusters,
            palette=self._palette,
        )
        self._check(res, "Heatmap")
        return LCResult(res.figure, res.z_scores_df, res)

    def colored_bars(
        self,
        table: pd.DataFrame,
        x: str,
        y: str,
        color_by: str,
        colors: Optional[Dict[Any, str]] = None,
        orientation: str = 'v',
    ) -> LCResult:
        """One bar per row of ``table``, in its row order, colored by the
        row's ``color_by`` value.

        Each bar's color is read from its own row as the figure is drawn,
        so sorting or filtering ``table`` first cannot give a bar another
        row's color (a per-bar color list built before a re-sort does).
        One trace keeps the bars evenly spaced; legend entries name the
        categories; the category axis keeps the table's order. For
        horizontal bars pass ``orientation='h'`` with the numbers in ``x``.
        ``colors`` maps categories to colors (default: Plotly's palette).
        """
        rows = table.reset_index(drop=True)
        categories = list(dict.fromkeys(rows[color_by]))
        palette = px.colors.qualitative.Plotly
        colors = {
            **{c: palette[i % len(palette)] for i, c in enumerate(categories)},
            **(colors or {}),
        }
        fig = go.Figure(go.Bar(
            x=rows[x], y=rows[y], orientation=orientation,
            marker_color=[colors[c] for c in rows[color_by]],
            showlegend=False,
        ))
        for category in categories:
            fig.add_trace(go.Bar(
                x=[None], y=[None], orientation=orientation,
                marker_color=colors[category], name=str(category),
            ))
        labels = list(rows[y] if orientation == 'h' else rows[x])
        if orientation == 'h':
            fig.update_yaxes(categoryorder='array', categoryarray=labels)
        else:
            fig.update_xaxes(categoryorder='array', categoryarray=labels)
        return LCResult(fig, rows, None)

    def rt_check(
        self,
        threshold: float = DEFAULT_THRESHOLD,
        min_deviation: float = DEFAULT_MIN_DEVIATION,
        group: Optional[str] = None,
    ) -> LCResult:
        """The Quality Check's Retention Time Consistency Check: species far
        from their class's retention time trend, which may be misidentified.

        Args:
            threshold: Flag at more than this many robust SD (the page's 3).
            min_deviation: ... and at least this many minutes off (0.2).
            group: Plot one modelled group (e.g. 'PE P-'); None plots all.

        Returns:
            LCResult with ``figure`` (observed vs. predicted retention time,
            flagged species in red), ``data`` (one row per species with a
            retention time: LipidMolec, ClassKey, Group, Carbons,
            DoubleBonds, BaseRt, PredictedRt, Deviation, Score, Flagged,
            LowSignal) and ``raw`` (the check's result; ``raw.groups`` is
            the per-group table: Group, Species, Model, Spread, Flagged,
            Note).
        """
        result = QualityCheckWorkflow.check_retention_time_model(
            self._frame(), threshold, min_deviation,
        )
        if result is None:
            raise ValueError(
                "This dataset has no retention times (a BaseRt column), so "
                "the retention time check cannot run. LipidSearch and "
                "MS-DIAL data from the main pipeline carry them, and Generic "
                "data uploaded with a retention time column; for an "
                "upload, rename its retention time column to BaseRt and pass "
                "the frame to lc.with_dataframe(...)."
            )
        defaults = (threshold, min_deviation) == (DEFAULT_THRESHOLD, DEFAULT_MIN_DEVIATION)
        self._note(
            "Retention time check: each class's robust trend of retention time "
            "on carbons and double bonds (ether, hydroxylated and oxidized "
            "species fitted apart), each species judged against the trend "
            f"fitted without it; flagged at more than {threshold:g} robust SD "
            f"and at least {min_deviation:g} min off"
            + (" (the Quality Check page's defaults)" if defaults else "")
        )
        figure = RetentionTimePlotterService.plot_model_fit(result.species, group)
        return LCResult(figure, result.species, result)

    def available_classes(self) -> List[str]:
        """Lipid classes present in the data."""
        return self._analysis().get_available_classes(
            _as_concentration_frame(self._df)
        )

    def internal_standards(self) -> pd.DataFrame:
        """The lipids LipidCruncher's own name and class patterns mark as
        internal standards (deuterium labels, ISTD, SPLASH, ...): their
        ``LipidMolec`` and ``ClassKey``."""
        found = StandardsService.detect_standards(self._df)
        cols = [c for c in ('LipidMolec', 'ClassKey') if c in self._df.columns]
        return self._df.loc[found, cols].reset_index(drop=True)
