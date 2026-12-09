"""The eval suite: runs golden-set questions against the real AI.

Excluded from the normal test run — it costs API calls and is non-
deterministic. Run it deliberately, when prompts, the model, or the `lc`
catalog change:

    pytest tests/evals/test_eval_suite.py -m eval -v

    # one case
    pytest tests/evals/test_eval_suite.py -m eval -k top10_significant

    # each case 3 times, with each case's pass rate at the end
    EVAL_REPEATS=3 pytest tests/evals/test_eval_suite.py -m eval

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

from app.workflows.ai_chat import AIChatWorkflow
from app.workflows.ai_studio import AIStudioWorkflow
from app.workflows.pipeline_api import PipelineAPI

from tests.ai_turns import finish
from tests.conftest import make_skyline_long
from tests.evals import cases as C
from tests.evals.datasets import FIXTURES, confirmed_samples, load_dataset
from tests.evals.datasets import bqc_label as dataset_bqc_label
from tests.evals import reference_analysis as ref
from tests.evals.scorers import score_case

pytestmark = [pytest.mark.eval, pytest.mark.usefixtures("_record_usage")]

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

def run_case(case: C.EvalCase) -> dict:
    """Execute one case against the real AI and normalise what came back."""
    df, experiment = load_dataset(case.dataset)
    bqc_label = dataset_bqc_label(case.dataset)
    outcome = {"code": "", "answer": "", "result_df": None,
               "figure": None, "error": None, "transformation": None, "df": df,
               "unverified_numbers": (),
               # The pipeline over the same data, for pipeline_table/_figure.
               "lc": (PipelineAPI(df, experiment, bqc_label)
                      if experiment is not None else None)}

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
                # As confirmed in the sidebar (none for a long upload).
                sample_columns=confirmed_samples(case.dataset, df),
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
            # Earlier turns first, as the user asked them; only the last
            # is graded, and it sees their answers and code.
            for question in (*case.asked_before, case.question):
                result = finish(AIChatWorkflow.stream_data_questions_message(
                    user_message=question,
                    session=session,
                    source_df=df,
                    experiment=experiment,
                    bqc_label=bqc_label,
                    normalization=case.normalization,
                    raw_import=case.raw_import,
                ))
                session = result.session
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


# Answers vary between runs: run each case this many times (EVAL_REPEATS)
# to see a pass rate rather than one draw (conftest prints the rates).
REPEATS = int(os.environ.get("EVAL_REPEATS", "1"))


@pytest.mark.parametrize("run", range(1, REPEATS + 1), ids=lambda r: f"run{r}")
@pytest.mark.parametrize("case", C.CASES, ids=lambda c: c.id)
def test_eval_case(case, run):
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
        lc=outcome["lc"],
    )
    if failures:
        pytest.fail(
            f"\n{case.id} — {case.note}\n"
            + "".join(f"\nAsked before: {q}" for q in case.asked_before)
            + f"\nQuestion: {case.question}\n"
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
