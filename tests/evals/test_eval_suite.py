"""The eval suite: runs golden-set questions against the real AI.

Excluded from the normal test run — it costs API calls and is non-
deterministic. Run it deliberately, when prompts, the model, or the `lc`
catalog change:

    pytest tests/evals/test_eval_suite.py -m eval -v

    # one case
    pytest tests/evals/test_eval_suite.py -m eval -k top10_significant

Scoring lives in ``scorers.py`` and is unit-tested separately, so a failure
here means the *AI's answer* regressed, not the grader.

The API key comes from ``ANTHROPIC_API_KEY``, else from
``.streamlit/secrets.toml``, where the app reads it locally; it is set only
while these tests run.
"""
import os
import re
import tomllib
import warnings
from pathlib import Path

import pandas as pd
import pytest

from app.models.experiment import ExperimentConfig
from app.workflows.ai_chat import AIChatWorkflow
from app.workflows.ai_studio import AIStudioWorkflow

from tests.ai_turns import finish
from tests.conftest import make_skyline_long
from tests.evals import cases as C
from tests.evals import reference_analysis as ref
from tests.evals.scorers import score_case

pytestmark = pytest.mark.eval

SECRETS = Path(__file__).resolve().parents[2] / ".streamlit" / "secrets.toml"


@pytest.fixture(scope="module", autouse=True)
def _api_key():
    """The key from the environment, else from the app's local secrets
    file, for this module's tests only: the rest of the suite stays
    offline, and the key is never put in a shell's environment (Claude
    Code reads ANTHROPIC_API_KEY for its own login)."""
    if os.environ.get("ANTHROPIC_API_KEY"):
        yield
        return
    key = None
    if SECRETS.is_file():
        with SECRETS.open("rb") as f:
            key = tomllib.load(f).get("ANTHROPIC_API_KEY")
    if not key:
        pytest.skip(
            "eval suite needs ANTHROPIC_API_KEY (environment or "
            ".streamlit/secrets.toml)"
        )
    os.environ["ANTHROPIC_API_KEY"] = key
    try:
        yield
    finally:
        del os.environ["ANTHROPIC_API_KEY"]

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
    if name == C.THREE_GROUPS:
        df = ref.load_canonical()
        for ko, new in zip(("s4", "s5", "s6"), ("s7", "s8", "s9")):
            df[f"concentration[{new}]"] = df[f"concentration[{ko}]"] * 0.5
        return df, ExperimentConfig(
            conditions_list=["WT", "KO", "KO2"], number_of_samples_list=[3, 3, 3],
        )
    if name == C.SKYLINE_LONG:
        # Raw, pre-Generic data: the Transform tab needs no experiment.
        return make_skyline_long(), None
    if name == C.APP:
        return None, None
    if name == C.STUDIO:
        # Raw, pre-Generic data: the Transform tab needs no experiment.
        return pd.read_csv(os.path.join(FIXTURES, "ai_studio_test_dataset.csv")), None
    raise KeyError(f"Unknown dataset {name!r}")


def run_case(case: C.EvalCase) -> dict:
    """Execute one case against the real AI and normalise what came back."""
    df, experiment = load_dataset(case.dataset)
    outcome = {"code": "", "answer": "", "result_df": None,
               "figure": None, "error": None, "transformation": None, "df": df,
               "unverified_numbers": ()}

    try:
        if case.tab == "lc_questions":
            _, stream = AIChatWorkflow.stream_lc_questions_message(
                case.question, AIChatWorkflow.start_lc_questions_session(),
            )
            outcome["answer"] = "".join(stream)
        elif case.tab == "transform":
            # As the app opens the tab: from the AI's reading of the
            # upload's columns, which the sidebar asked for (2026-12-08).
            _, session = AIChatWorkflow.start_transform_chat(
                df, roles=AIStudioWorkflow.detect_column_roles(df),
            )
            result = finish(AIChatWorkflow.stream_transform_message(
                user_message=case.question,
                session=session,
                source_df=df,
                # As confirmed in the sidebar: the 15 intensity columns.
                sample_columns=list(df.columns[6:]),
            ))
            outcome["answer"] = result.assistant_message
            t = result.transformation
            outcome["transformation"] = t
            if t is not None:
                outcome["code"] = t.code
                outcome["result_df"] = t.result_df
                if not t.success:
                    outcome["error"] = "; ".join(t.validation_errors)
        else:
            session = AIChatWorkflow.start_data_questions_session(df)
            result = finish(AIChatWorkflow.stream_data_questions_message(
                user_message=case.question,
                session=session,
                source_df=df,
                experiment=experiment,
                bqc_label="BQC" if case.dataset == C.CANONICAL_BQC else None,
                normalization=case.normalization,
            ))
            outcome["answer"] = result.assistant_message
            outcome["code"] = result.code or ""
            outcome["result_df"] = result.result_df
            outcome["figure"] = result.figure
            outcome["unverified_numbers"] = result.unverified_numbers
            if (result.sandbox_result is not None
                    and not result.sandbox_result.success):
                outcome["error"] = result.sandbox_result.error_message
    except Exception as e:  # a crash is a graded failure, not a test error
        outcome["error"] = f"{type(e).__name__}: {e}"

    return outcome


@pytest.mark.parametrize("case", C.CASES, ids=lambda c: c.id)
def test_eval_case(case):
    outcome = run_case(case)
    if outcome["unverified_numbers"]:
        # Measured, not graded (plan B2): shows in the warnings summary,
        # with each number's sentence so it can be judged.
        sentences = [
            s.strip() for s in re.split(r"(?<=[.!?])\s|\n", outcome["answer"])
            if any(n in s for n in outcome["unverified_numbers"])
        ]
        warnings.warn(
            f"{case.id}: numbers the answer states that the code never "
            f"produced: {', '.join(outcome['unverified_numbers'])} — "
            + " | ".join(sentences)[:600]
        )
    failures = score_case(
        case,
        code=outcome["code"],
        answer=outcome["answer"],
        result_df=outcome["result_df"],
        figure=outcome["figure"],
        error=outcome["error"],
        df=outcome["df"],
        transformation=outcome["transformation"],
    )
    if failures:
        pytest.fail(
            f"\n{case.id} — {case.note}\n"
            f"\nQuestion: {case.question}\n"
            + "\nFailures:\n" + "\n".join(f"  - {f}" for f in failures)
            + f"\n\nCode:\n{outcome['code'][:1500]}"
            + f"\n\nAnswer:\n{outcome['answer'][:800]}\n"
        )


# ---- The sidebar's column reading (AIStudioWorkflow.detect_column_roles) ---

def test_the_ai_reads_a_long_upload():
    """Wei's Skyline export (2026-12-03): one row per lipid and replicate."""
    roles = AIStudioWorkflow.detect_column_roles(make_skyline_long())
    assert roles is not None, "no usable answer"
    assert (roles.layout, roles.lipid_column, roles.sample_column,
            roles.value_column) == ("long", "Molecule", "Replicate", "Area")


def test_the_ai_reads_a_wide_upload_with_metadata():
    """Numeric metadata (retention time, m/z, quality score) is not a sample."""
    df = pd.read_csv(os.path.join(FIXTURES, "ai_studio_test_dataset.csv"))
    roles = AIStudioWorkflow.detect_column_roles(df)
    assert roles is not None, "no usable answer"
    assert (roles.layout, roles.lipid_column) == ("wide", "feature")
    assert list(roles.sample_columns) == list(df.columns[6:])


def test_the_ai_picks_one_measurement_per_sample():
    """Area[...] and Height[...] for each sample: the samples are the areas."""
    df = pd.DataFrame({
        "Lipid": ["PC 34:1", "PE 36:2", "TG 52:2", "SM 42:1"],
        "RT": [10.1, 12.3, 20.5, 15.2],
        **{f"Area[{s}]": [1e6, 2e6, 3e6, 4e6] for s in ("WT1", "WT2", "KO1", "KO2")},
        **{f"Height[{s}]": [1e5, 2e5, 3e5, 4e5] for s in ("WT1", "WT2", "KO1", "KO2")},
    })
    roles = AIStudioWorkflow.detect_column_roles(df)
    assert roles is not None, "no usable answer"
    assert roles.layout == "wide"
    assert list(roles.sample_columns) == [
        "Area[WT1]", "Area[WT2]", "Area[KO1]", "Area[KO2]",
    ]


def test_the_ai_reads_a_generic_upload():
    """An upload already in Generic shape is read too (2026-12-08): every
    intensity[...] column is a sample."""
    df = ref.load_canonical().rename(columns=lambda c: c.replace(
        "concentration[", "intensity["))
    roles = AIStudioWorkflow.detect_column_roles(df)
    assert roles is not None, "no usable answer"
    assert roles.layout == "wide"
    assert list(roles.sample_columns) == [
        c for c in df.columns if c.startswith("intensity[")
    ]
