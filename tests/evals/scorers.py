"""Deterministic scorers for the AI Studio eval.

Pure functions over what a turn produced — no API calls, no Streamlit — so
they are unit-testable on their own and cheap to run.

Scorers, in the order that matters:

* **routing** — did the question go to LipidCruncher's own method? If it
  did, the numbers are right by construction, which is why this is the
  first and highest-value check rather than a numeric comparison.
* **usability** — did the turn actually produce a complete, readable,
  self-explanatory answer? Every failure observed in live testing was of
  this kind, and none would have been caught by checking numbers.
* **pipeline parity** — for a question the main pipeline answers, is the
  answer the pipeline's? Routing makes that likely, but a non-default
  argument or a later filter changes the numbers that reach the user.
* **pipeline figure** — for a figure the main pipeline draws, does the
  turn's figure plot the pipeline's numbers, no others, with its threshold
  lines, brackets and significance stars? Calling the right ``lc`` helper
  is not enough: another class, condition, scale or test changes them.
  Titles and captions may differ: a figure redrawn from ``lc``'s data, or
  restyled, still shows the pipeline's result.
* **transform** — did a Transform to Generic request give exactly the
  rows it asked for, with every value still on its own lipid?

Each returns a list of human-readable failure strings; empty means pass.
"""
import io
import math
import re
from typing import Any, List, Optional, Tuple

import numpy as np
import pandas as pd

from app.services.ai_chat.output_checks import check_direction_colors

# Phrases that indicate the answer explains how it was computed. Any one
# is enough — we are checking that a method was stated, not policing wording.
_METHOD_MARKERS = (
    "welch", "t-test", "ttest", "benjamini", "hochberg", "fdr",
    "log10", "log2", "false discovery", "pearson", "spearman",
)

# A refusal has to decline *and* pin the blame on the data. Checking only
# for "cannot" would pass a methodology question ("I cannot proceed until
# you choose a convention"), which is the opposite behaviour: it implies
# the question is answerable once the user picks.
_DECLINE_MARKERS = (
    "cannot", "can't", "unable", "not possible", "isn't possible",
    "does not allow", "doesn't allow", "no way to", "not recoverable",
    "not resolvable",
)
_DATA_LIMIT_MARKERS = (
    "sum composition", "sum-composition", "individual chain",
    "individual fatty acid", "molecular species", "not resolvable",
    "not recoverable", "cannot be determined", "cannot be resolved",
    "does not identify", "doesn't identify", "only the total",
    "total carbon",
)


def score_routing(code: str, case) -> List[str]:
    """Check the turn used the pipeline instead of re-deriving it."""
    failures = []
    code = code or ""

    if case.expect_lc:
        # Alternatives: any one of the listed helpers is acceptable.
        if not any(call in code for call in case.expect_lc):
            expected = " or ".join(case.expect_lc)
            failures.append(
                f"did not call {expected} (code was {len(code)} chars)"
            )

    for call in case.expect_lc_all:
        if call not in code:
            failures.append(f"did not call {call}")

    for pattern in case.forbid:
        if pattern in code:
            failures.append(
                f"hand-rolled analysis: found {pattern!r}, which the "
                f"pipeline already implements"
            )
    return failures


def score_usability(
    code: str,
    answer: str,
    case,
    *,
    result_df: Any = None,
    figure: Any = None,
    error: Optional[str] = None,
) -> List[str]:
    """Check the turn produced an answer a researcher can actually use."""
    failures = []
    code = code or ""
    answer = answer or ""

    if error:
        failures.append(f"turn errored: {error[:200]}")

    produced_anything = bool(
        answer.strip() or result_df is not None or figure is not None
    )
    if not produced_anything:
        failures.append("turn produced no answer at all")

    if _is_introspection_only(code):
        failures.append(
            "turn ended on an inspection step (the model never sees its "
            "own output, so this wastes the turn)"
        )

    if "table" in case.expect and result_df is None:
        failures.append(
            "expected a returned table (result_df); printed tables render "
            "as one unreadable line"
        )

    if "figure" in case.expect and figure is None:
        failures.append("expected a figure, none was produced")

    if figure is not None:
        failures += check_direction_colors(figure)

    if "method_stated" in case.expect and not _states_method(answer):
        failures.append(
            "reported statistics without saying how they were computed"
        )

    lowered = answer.lower()
    for words in case.expect_mentions:
        if not any(w.lower() in lowered for w in words.split("|")):
            failures.append(f"the answer does not mention {words!r}")

    labels = _figure_labels(figure)
    if figure is not None:
        for words in case.expect_figure_mentions:
            if not any(w.lower() in labels.lower() for w in words.split("|")):
                failures.append(f"the figure's titles do not mention {words!r}")
    for pattern in case.forbid_figure_mentions:
        hit = re.search(pattern, labels, re.IGNORECASE)
        if hit:
            failures.append(f"the figure says {hit.group(0)!r}, which it should not")
    for pattern in case.forbid_mentions:
        hit = re.search(pattern, answer, re.IGNORECASE)
        if hit:
            failures.append(f"the answer says {hit.group(0)!r}, which it should not")
        hit = re.search(pattern, labels, re.IGNORECASE)
        if hit:
            failures.append(f"the figure says {hit.group(0)!r}, which it should not")

    if "refusal" in case.expect and not _is_refusal(answer):
        failures.append(
            "should have explained that the data cannot answer this, "
            "but gave an answer anyway"
        )

    return failures


def _figure_labels(figure: Any) -> str:
    """The text a figure shows about its values: its title, every axis
    title and the legend title, one per line ('' without a figure)."""
    if figure is None:
        return ""
    layout = figure.to_plotly_json().get("layout", {})
    parts = [layout.get("title"), (layout.get("legend") or {}).get("title")]
    parts += [v.get("title") for k, v in layout.items()
              if re.fullmatch(r"[xy]axis\d*", k)]
    texts = [p.get("text") if isinstance(p, dict) else p for p in parts]
    return "\n".join(t for t in texts if t)


def _is_introspection_only(code: str) -> bool:
    """True if the code only inspects and never computes an answer.

    The failure this catches: the model calls ``lc.conditions()``, prints
    it, and ends the turn — leaving the user with a fragment.
    """
    if not code.strip():
        return False
    meaningful = [
        line.strip() for line in code.strip().splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    if not meaningful:
        return False
    introspection = ("lc.conditions(", "lc.samples_for(",
                     "lc.available_classes(", ".columns", ".dtypes")
    touches_introspection = any(
        any(probe in line for probe in introspection) for line in meaningful
    )
    if not touches_introspection:
        return False
    # It is only a wasted turn if nothing else of substance happened.
    produces = ("result_df", "fig", "lc.compare", "lc.volcano", "lc.bar_chart",
                "lc.heatmap", "lc.saturation", "lc.chain_length",
                "lc.pathway", "lc.pie_charts", "lc.class_summary",
                "lc.fatty_acid_composition", "lc.correlations",
                ".sum(", ".mean(", ".groupby(")
    return not any(
        any(token in line for token in produces) for line in meaningful
    )


def _states_method(answer: str) -> bool:
    lowered = answer.lower()
    return any(marker in lowered for marker in _METHOD_MARKERS)


def _is_refusal(answer: str) -> bool:
    """True only if the answer declines *and* names the data as the reason."""
    lowered = answer.lower()
    declines = any(m in lowered for m in _DECLINE_MARKERS)
    blames_data = any(m in lowered for m in _DATA_LIMIT_MARKERS)
    return declines and blames_data


_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?(?:[eE][-+]?\d+)?")


def score_pipeline_parity(
    case, df: pd.DataFrame, answer: str, *, result_df: Any = None,
) -> List[str]:
    """Check the turn gave the main pipeline's answer, not a different one."""
    failures = []

    if case.pipeline_number is not None:
        expected = float(case.pipeline_number(df))
        stated = [float(n.replace(",", "")) for n in _NUMBER.findall(answer or "")]
        if result_df is not None:
            stated += [
                float(v) for v in np.ravel(result_df.select_dtypes("number"))
                if pd.notna(v)
            ]
        if not any(math.isclose(n, expected, rel_tol=0.01) for n in stated):
            failures.append(
                f"the pipeline's answer is {expected:g}; the turn never states it"
            )

    if case.pipeline_answer is None:
        return failures
    return failures + _score_table(case.pipeline_answer(df), result_df)


def score_pipeline_lc(case, lc, *, result_df: Any = None, figure: Any = None) -> List[str]:
    """Check the turn gave what the pipeline gives for this question.

    ``lc`` is a ``PipelineAPI`` over the case's data and experiment, as the
    turn's own. The case's ``pipeline_table`` / ``pipeline_figure`` call it
    with every main-app setting the question implies spelled out, so a
    turn that relies on a default that has drifted from the app fails.
    """
    failures = []
    if case.pipeline_table is not None:
        failures += _score_table(case.pipeline_table(lc), result_df)
    if case.pipeline_figure is not None:
        # A question with two right answers gives a tuple of figures.
        expected = case.pipeline_figure(lc)
        options = expected if isinstance(expected, tuple) else (expected,)
        results = [score_figure(e, figure) for e in options]
        if all(results):
            failures += min(results, key=len)
    return failures


# Trace attributes that hold plotted values.
_DATA_ATTRS = ("x", "y", "z", "values", "base", "r", "theta")


def _numbers(value, out: set) -> set:
    """Every finite number in ``value`` (nested arrays included), to 6
    significant digits; text and booleans are skipped."""
    if value is None or isinstance(value, (str, bytes, bool, np.bool_, dict)):
        return out
    if isinstance(value, (int, float, np.integer, np.floating)):
        if math.isfinite(float(value)):
            out.add(f"{float(value):.6g}")
        return out
    try:
        items = iter(value)
    except TypeError:
        return out
    for item in items:
        _numbers(item, out)
    return out


# Annotations that state significance; titles, axis and panel labels and
# method captions are left out (a redrawn figure may word them otherwise).
_SIGNIFICANCE = re.compile(r"\*+|ns")


def figure_values(figure) -> Tuple[set, set, set]:
    """(numbers the traces plot, each shape's type, axes, coordinates and
    path, each significance star with its x and y) of a Plotly figure."""
    data: set = set()
    for trace in figure.data:
        for attr in _DATA_ATTRS:
            _numbers(getattr(trace, attr, None), data)
        for err in ("error_x", "error_y"):
            bars = getattr(trace, err, None)
            if bars is not None:
                _numbers(getattr(bars, "array", None), data)
    # Each shape whole, its SVG path included (significance brackets are
    # paths): brackets between other pairs reuse the same few coordinates,
    # so a flat set of numbers would not tell them apart.
    shapes = {
        tuple(
            f"{float(v):.6g}" if isinstance(v, (int, float)) else str(v)
            for v in (shape.type, shape.xref, shape.yref, shape.x0, shape.x1,
                      shape.y0, shape.y1, shape.path)
        )
        for shape in figure.layout.shapes or ()
    }
    # A star with its place: x is the middle of the pair it marks; y
    # tells apart the horizontal bar chart's stars, all at x = 1.
    def _at(v):
        return f"{v:.6g}" if isinstance(v, (int, float)) else str(v)
    texts = {
        (a.text.strip(), _at(a.x), _at(a.y))
        for a in figure.layout.annotations or ()
        if a.text and _SIGNIFICANCE.fullmatch(a.text.strip())
    }
    return data, shapes, texts


def score_figure(expected, figure: Any) -> List[str]:
    """Check ``figure`` plots exactly the numbers of the pipeline's
    ``expected`` figure, and has its shapes (threshold lines, brackets)
    and significance stars — styling, titles and trace order may differ."""
    if figure is None:
        return ["no figure to compare with the pipeline's"]
    want, want_shapes, want_texts = figure_values(expected)
    got, got_shapes, got_texts = figure_values(figure)
    failures = []
    if want - got:
        example = sorted(want - got)[0]
        failures.append(
            f"{len(want - got)} of the {len(want)} values the pipeline's figure "
            f"plots are missing (e.g. {example})"
        )
    if got - want:
        example = sorted(got - want)[0]
        failures.append(
            f"the figure plots {len(got - want)} values the pipeline's does "
            f"not (e.g. {example}): other data, scale or settings"
        )
    if want_shapes != got_shapes:
        failures.append(
            f"the lines and brackets differ from the pipeline's figure "
            f"({len(want_shapes - got_shapes)} positions missing, "
            f"{len(got_shapes - want_shapes)} extra): thresholds or "
            f"significance pairs differ"
        )
    if want_texts - got_texts:
        example = sorted(want_texts - got_texts)[0][0]
        failures.append(
            f"{len(want_texts - got_texts)} of the pipeline's significance "
            f"labels are missing (e.g. {example!r})"
        )
    return failures


# A text column's value for a row the table lists but does not count.
_UNMARKED = r"\s*(not\b|ns\b|n\.s\.|no change|unchanged|none\b)"


def _rounded(values: pd.Series, target: np.ndarray) -> bool:
    """Whether ``values`` are ``target`` rounded to 2 or more decimals
    (2026-12-09 eval: a fold change of 0.2047 shown as 0.2). A rounding
    that turns any value to 0 says too little to count."""
    for decimals in range(2, 7):
        rounded = np.round(target, decimals)
        if (rounded != 0).all() and np.allclose(values, rounded, rtol=1e-9):
            return True
    return False


def _score_table(expected: pd.Series, result_df: Any) -> List[str]:
    """Check ``result_df`` lists exactly ``expected``'s keys with a column
    holding its values (only the keys, when ``expected`` is an Index)."""
    failures: List[str] = []
    keys = expected if isinstance(expected, pd.Index) else expected.index
    want = set(map(str, keys))
    if result_df is None:
        return failures + ["no table to compare with the pipeline's answer"]

    table = (
        result_df if isinstance(result_df.index, pd.RangeIndex)
        else result_df.reset_index()
    )
    key = max(
        (c for c in table.columns if table[c].dtype == object),
        key=lambda c: table[c].astype(str).isin(want).sum(),
        default=None,
    )
    if key is None or not table[key].astype(str).isin(want).any():
        example = next(iter(want))
        return failures + [f"no column lists the pipeline's keys (e.g. {example!r})"]

    got = set(table[key].astype(str))
    # A table of every lipid with a column marking exactly the pipeline's
    # answer gives that answer too: a yes/no column, or a text one whose
    # other rows say so ('Not significant', 'ns'; 2026-12-09 eval).
    flags = [table[c] for c in table.select_dtypes(bool).columns]
    flags += [
        ~table[c].astype(str).str.match(_UNMARKED, case=False)
        for c in table.columns
        if c != key and table[c].dtype == object
    ]
    for flag in flags:
        marked = set(table.loc[flag, key].astype(str))
        if got > want and marked == want:
            table = table[flag]
            got = marked
            break
    if got != want:
        missing, extra = sorted(want - got), sorted(got - want)
        return failures + [
            f"listed different rows from the pipeline: missing {missing[:5]}, "
            f"extra {extra[:5]}"
        ]
    if isinstance(expected, pd.Index):
        return failures

    rows = table.assign(_key=table[key].astype(str)).drop_duplicates("_key")
    rows = rows.set_index("_key").loc[[str(k) for k in expected.index]]
    target = expected.to_numpy(dtype=float)
    for col in rows.columns:
        # Numbers formatted as text ("1.069e-06") count as numbers.
        values = pd.to_numeric(rows[col], errors="coerce")
        if values.notna().all() and (
            np.allclose(values, target, rtol=0.01) or _rounded(values, target)
        ):
            return failures
    first = expected.index[0]
    return failures + [
        f"no column matches the pipeline's values (e.g. {first!r}: "
        f"pipeline {expected.iloc[0]:.3g})"
    ]


def score_transform(case, df: pd.DataFrame, transformation: Any) -> List[str]:
    """Check a transform kept exactly the expected lipids, with values
    unchanged and each on its own lipid (compared by name when the upload's
    sample names are kept, in any order, else by position, so renamed
    sample columns are fine), and that the main app reads the result as it
    reads the expected table. A blank counts as 0, as the main app reads it.
    A ``ClassKey`` column in the expected table is the classes the main app
    must read; without one, a class column is optional. Likewise an ``RT``
    column is the retention times it must read."""
    if case.expect_table is None:
        return []
    if transformation is None or not transformation.success:
        return ["the transform did not produce an accepted table"]
    expected = case.expect_table(df)
    result = transformation.result_df
    names = result.iloc[:, 0].astype(str)
    expected_samples = [c for c in expected.columns[1:] if c not in ("ClassKey", "RT")]
    # A lipid with no value in the samples asked for may be left out: the
    # main app drops it on reading either way.
    empty = ~_as_numbers(expected[expected_samples]).any(axis=1)
    if empty.any() and not (names.isin(expected.iloc[:, 0][empty].astype(str))).any():
        expected = expected[~empty]
    want = expected.iloc[:, 0].astype(str)

    if names.duplicated().any():
        return [f"{names.duplicated().sum()} lipid names appear more than once"]
    if set(names) != set(want):
        missing, extra = sorted(set(want) - set(names)), sorted(set(names) - set(want))
        return [
            f"kept {len(names)} lipids, expected {len(want)}: "
            f"missing {missing[:5]}, extra {extra[:5]}"
        ]
    samples = list(transformation.report.sample_columns)
    if len(samples) != len(expected_samples):
        return [
            f"{len(samples)} sample columns, expected {len(expected_samples)} "
            f"({samples[:5]})"
        ]
    if set(map(str, samples)) == set(map(str, expected_samples)):
        # The upload's own names: any order is right (2026-12-09 eval: CON
        # before ATGLi failed as "90 values differ"), so compare by name.
        by_name = {str(c): c for c in expected_samples}
        expected_samples = [by_name[str(c)] for c in samples]
        expected = expected[[expected.columns[0], *expected_samples,
                             *(c for c in ("ClassKey", "RT") if c in expected)]]
    got = _as_numbers(result[samples].set_index(names.values).loc[want.values])
    differ = ~np.isclose(
        got, _as_numbers(expected[expected_samples]), rtol=1e-9,
    )
    if differ.any():
        return [f"{int(differ.sum())} values differ from the upload"]
    return _score_generic_read(expected, result)


def _as_numbers(frame: pd.DataFrame) -> np.ndarray:
    """A frame's values as floats, a blank or text as 0 (the main app's
    reading)."""
    return frame.apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy(float)


def generic_read(table: pd.DataFrame):
    """What the main app reads from ``table`` saved as a CSV and uploaded
    as Generic: its standardized, cleaned frame (internal standards
    included), or the reader's error as a string."""
    from app.models.experiment import ExperimentConfig
    from app.services.data_cleaning import DataCleaningError, DataCleaningService
    from app.services.data_standardization import DataStandardizationService
    from app.services.format_detection import DataFormat

    upload = pd.read_csv(io.StringIO(table.to_csv(index=False)))
    std = DataStandardizationService.validate_and_standardize(upload, DataFormat.GENERIC)
    if not std.success:
        return std.message
    experiment = ExperimentConfig(
        conditions_list=["All"], number_of_samples_list=[std.n_intensity_cols],
    )
    try:
        cleaned = DataCleaningService.clean_data(
            std.standardized_df, experiment, DataFormat.GENERIC,
        )
    except DataCleaningError as e:
        return str(e)
    frame = pd.concat([cleaned.cleaned_df, cleaned.internal_standards_df])
    return frame.sort_values("LipidMolec").reset_index(drop=True)


def _score_generic_read(expected: pd.DataFrame, result: pd.DataFrame) -> List[str]:
    """Check the main app reads ``result`` as it reads ``expected``: the
    same lipids, samples and values (and classes, if ``expected`` has
    them)."""
    want, got = generic_read(expected), generic_read(result)
    if isinstance(got, str):
        return [f"the main app cannot read the result as Generic: {got[:200]}"]
    if list(got["LipidMolec"]) != list(want["LipidMolec"]):
        lost = sorted(set(want["LipidMolec"]) - set(got["LipidMolec"]))
        return [
            f"the main app reads {len(got)} lipids from the result, "
            f"{len(want)} from the expected table (e.g. missing {lost[:3]})"
        ]
    samples = [c for c in want.columns if c.startswith("intensity[")]
    if [c for c in got.columns if c.startswith("intensity[")] != samples:
        return ["the main app reads other sample columns from the result"]
    if not np.allclose(got[samples].to_numpy(float), want[samples].to_numpy(float),
                       rtol=1e-9):
        return ["the main app reads other values from the result"]
    if "ClassKey" in expected.columns and not got["ClassKey"].equals(want["ClassKey"]):
        return ["the main app reads other lipid classes from the result"]
    if "BaseRt" in want.columns:
        if "BaseRt" not in got.columns:
            return ["the main app reads no retention times from the result"]
        if not np.allclose(got["BaseRt"].to_numpy(float), want["BaseRt"].to_numpy(float),
                           atol=1e-6, equal_nan=True):
            return ["the main app reads other retention times from the result"]
    return []


def score_case(
    case,
    code: str,
    answer: str,
    *,
    result_df: Any = None,
    figure: Any = None,
    error: Optional[str] = None,
    df: Optional[pd.DataFrame] = None,
    transformation: Any = None,
    lc: Any = None,
) -> List[str]:
    """Run every scorer for one case. Empty list means the case passed.
    ``lc``: a PipelineAPI over the case's data, for its pipeline_table /
    pipeline_figure."""
    failures = (
        score_routing(code, case)
        + score_usability(
            code, answer, case,
            result_df=result_df, figure=figure, error=error,
        )
    )
    if df is not None:
        failures += score_pipeline_parity(case, df, answer, result_df=result_df)
        failures += score_transform(case, df, transformation)
    if lc is not None:
        failures += score_pipeline_lc(case, lc, result_df=result_df, figure=figure)
    return failures
