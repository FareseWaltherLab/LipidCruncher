"""
Unit tests for the AI chat workflow.

Tests workflow orchestration with a mocked AI client to avoid real API calls.
"""
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

from app.models.chat import ChatMode
from app.models.experiment import ExperimentConfig
from app.workflows.ai_chat import AIChatWorkflow, TransformStepResult
from tests.ai_turns import canned_stream, finish


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def source_df():
    """Non-standard DataFrame for transformation tests."""
    return pd.DataFrame({
        "lipid_name": ["PC(34:1)", "PE(36:2)", "SM(42:1)"],
        "lipid_class": ["PC", "PE", "SM"],
        "area_s1": [100.0, 200.0, 300.0],
        "area_s2": [110.0, 190.0, 310.0],
    })


@pytest.fixture
def transform_session(source_df):
    """A fresh transform session."""
    return AIChatWorkflow.start_transform_session(source_df)


# Mock response with valid transformation code
MOCK_CODE_RESPONSE = """\
I'll rename the columns to match the Generic format.

```python
result_df = pd.DataFrame()
result_df['LipidMolec'] = df['lipid_name'].str.replace(r'^([A-Za-z]+)\\((.+)\\)$', r'\\1 \\2', regex=True)
result_df['Sample1'] = pd.to_numeric(df['area_s1'])
result_df['Sample2'] = pd.to_numeric(df['area_s2'])
```
"""

# Mock response with no code (AI asking a clarifying question)
MOCK_QUESTION_RESPONSE = (
    "I see your data has columns lipid_name, lipid_class, area_s1, area_s2. "
    "Could you confirm that area_s1 and area_s2 are raw intensity values for two samples?"
)


# ---------------------------------------------------------------------------
# Start Session
# ---------------------------------------------------------------------------

class TestStartTransformSession:

    def test_creates_data_transform_session(self, source_df):
        session = AIChatWorkflow.start_transform_session(source_df)
        assert session.mode == ChatMode.DATA_TRANSFORM
        assert session.messages == ()

    def test_schema_context_populated(self, source_df):
        session = AIChatWorkflow.start_transform_session(source_df)
        assert "lipid_name" in session.schema_context
        assert "4 columns" in session.schema_context

    def test_schema_includes_sample_rows(self, source_df):
        session = AIChatWorkflow.start_transform_session(source_df)
        assert "PC(34:1)" in session.schema_context


# ---------------------------------------------------------------------------
# Transform turn — with mocked AI
# ---------------------------------------------------------------------------

class TestTransformTurn:

    @patch("app.services.ai_chat.ai_client.AIClientService.stream_tool_loop")
    def test_successful_transformation(self, mock_send, source_df, transform_session):
        mock_send.side_effect = canned_stream(
            "I'll rename the columns to match the Generic format.\n\n"
            "```python\n"
            "result_df = pd.DataFrame()\n"
            "result_df['LipidMolec'] = df['lipid_name'].str.replace("
            "r'^([A-Za-z]+)\\\\((.+)\\\\)$', r'\\\\1 \\\\2', regex=True)\n"
            "result_df['Sample1'] = pd.to_numeric(df['area_s1'])\n"
            "result_df['Sample2'] = pd.to_numeric(df['area_s2'])\n"
            "```"
        )

        result = finish(AIChatWorkflow.stream_transform_message(
            user_message="Transform my data",
            session=transform_session,
            source_df=source_df,
        ))

        assert isinstance(result, TransformStepResult)
        assert result.transformation is not None
        assert result.transformation.success is True
        assert result.transformation.result_df is not None
        assert "LipidMolec" in result.transformation.result_df.columns
        assert len(result.session.messages) == 2  # user + assistant

    @patch("app.services.ai_chat.ai_client.AIClientService.stream_tool_loop")
    def test_success_message_reports_the_change_against_the_upload(
        self, mock_send, source_df, transform_session,
    ):
        mock_send.side_effect = canned_stream(
            "Keeping lipids above 150 in s1.\n\n"
            "```python\n"
            "kept = df[df['area_s1'] > 150].reset_index(drop=True)\n"
            "result_df = kept[['lipid_name', 'area_s1', 'area_s2']]\n"
            "```"
        )
        result = finish(AIChatWorkflow.stream_transform_message(
            "Keep lipids above 150", transform_session, source_df,
        ))
        assert result.transformation.report.lipids_removed == ("PC(34:1)",)
        assert (
            "**Compared with your upload:** 2 of 3 lipids kept, 1 removed; "
            "2 sample columns; 1 columns dropped (`lipid_class`); "
            "0 values changed."
        ) in result.assistant_message

    @patch("app.services.ai_chat.ai_client.AIClientService.stream_tool_loop")
    def test_ai_asks_question(self, mock_send, source_df, transform_session):
        mock_send.side_effect = canned_stream(MOCK_QUESTION_RESPONSE)

        result = finish(AIChatWorkflow.stream_transform_message(
            user_message="Please transform my data",
            session=transform_session,
            source_df=source_df,
        ))

        assert result.transformation is None
        assert "confirm" in result.assistant_message.lower()
        assert len(result.session.messages) == 2

    @patch("app.services.ai_chat.ai_client.AIClientService.stream_tool_loop")
    def test_failed_transformation_reports_errors(self, mock_send, source_df, transform_session):
        mock_send.side_effect = canned_stream(
            "Here's the transformation.\n\n"
            "```python\n"
            "result_df = pd.DataFrame({'wrong': [1]})\n"
            "```"
        )

        result = finish(AIChatWorkflow.stream_transform_message(
            user_message="Transform it",
            session=transform_session,
            source_df=source_df,
        ))

        assert result.transformation is not None
        assert result.transformation.success is False
        assert len(result.transformation.validation_errors) > 0
        assert "issues" in result.assistant_message.lower()

    @patch("app.services.ai_chat.ai_client.AIClientService.stream_tool_loop")
    def test_session_accumulates_messages(self, mock_send, source_df, transform_session):
        mock_send.side_effect = canned_stream("Got it.")

        result1 = finish(AIChatWorkflow.stream_transform_message(
            "First message", transform_session, source_df
        ))
        assert len(result1.session.messages) == 2

        mock_send.side_effect = canned_stream("Sure.")
        result2 = finish(AIChatWorkflow.stream_transform_message(
            "Second message", result1.session, source_df
        ))
        assert len(result2.session.messages) == 4  # 2 from first turn + 2 from second

    @patch("app.services.ai_chat.ai_client.AIClientService.stream_tool_loop")
    def test_code_included_in_assistant_message(self, mock_send, source_df, transform_session):
        code = "result_df = df.rename(columns={'lipid_name': 'LipidMolec'})"
        mock_send.side_effect = canned_stream(f"Renaming columns.\n\n```python\n{code}\n```")

        result = finish(AIChatWorkflow.stream_transform_message(
            "Transform", transform_session, source_df
        ))

        assistant_msg = result.session.messages[-1]
        assert assistant_msg.code == code


class TestStatisticalChoicesAreShown:
    """Regression (AQ5): the user was never told which statistical choices
    `lc` made. The answer now ends with a note listing them."""

    def test_data_questions_answer_lists_the_choices(self):
        from app.models.chat import ChatMode, ChatSession, SandboxConfig
        from app.models.experiment import ExperimentConfig
        from app.workflows.ai_chat import AIChatWorkflow
        from tests.evals import reference_analysis as ref

        result = AIChatWorkflow._finalize_data_questions(
            ChatSession(mode=ChatMode.DATA_QUESTIONS),
            "Comparing WT and KO.\n\n```python\n"
            "result_df = lc.compare_species('WT', 'KO')\n```",
            ref.load_canonical(),
            SandboxConfig(),
            None,
            ExperimentConfig(
                conditions_list=["WT", "KO"], number_of_samples_list=[3, 3],
            ),
        )
        assert result.result_df is not None
        assert "**Statistical choices**" in result.assistant_message
        assert "no multiple-testing correction" in result.assistant_message
        assert "main app's Volcano defaults" in result.assistant_message

    def test_no_note_when_lc_ran_no_statistics(self):
        from app.models.chat import ChatMode, ChatSession, SandboxConfig
        from app.workflows.ai_chat import AIChatWorkflow
        from tests.evals import reference_analysis as ref

        result = AIChatWorkflow._finalize_data_questions(
            ChatSession(mode=ChatMode.DATA_QUESTIONS),
            "Counting.\n\n```python\nprint(len(df))\n```",
            ref.load_canonical(), SandboxConfig(), None, None,
        )
        assert "Statistical choices" not in result.assistant_message

    def test_the_result_carries_how_the_code_ran_for_the_log(self):
        """2026-10-27: a timed-out turn was logged as error-free; the
        sandbox's outcome now goes back with the result to be logged."""
        from app.models.chat import ChatMode, ChatSession, SandboxConfig
        from app.workflows.ai_chat import AIChatWorkflow
        from tests.evals import reference_analysis as ref

        result = AIChatWorkflow._finalize_data_questions(
            ChatSession(mode=ChatMode.DATA_QUESTIONS),
            "Dividing.\n\n```python\nprint(1 / 0)\n```",
            ref.load_canonical(), SandboxConfig(), None, None,
        )
        assert "ZeroDivisionError" in result.sandbox_result.error_message
        assert result.sandbox_result.startup_time > 0


class TestFigureHasData:
    """Regression (AQ2): only x/y were checked, so pies, treemaps, heatmaps
    and other non-cartesian figures (including lc.pie_charts()) were told
    to the user as "an empty figure (no data was plotted)"."""

    @pytest.fixture
    def frame(self):
        import pandas as pd
        return pd.DataFrame({"a": ["x", "y"], "b": ["p", "q"], "v": [1, 2]})

    def test_non_cartesian_figures_have_data(self, frame):
        import numpy as np
        import pandas as pd
        import plotly.express as px
        import plotly.graph_objects as go

        from app.workflows.ai_chat import figure_has_data

        figures = [
            px.pie(values=[1, 2], names=["a", "b"]),
            px.imshow(np.ones((2, 2))),
            go.Figure(go.Heatmap(z=[[1, 2]])),
            px.treemap(frame, path=["a", "b"], values="v"),
            px.sunburst(frame, path=["a", "b"], values="v"),
            px.parallel_coordinates(pd.DataFrame({"x": [1, 2], "y": [3, 4]})),
            go.Figure(go.Table(header={"values": ["a"]},
                               cells={"values": [[1, 2]]})),
            px.scatter(x=[1], y=[2]),
        ]
        assert all(figure_has_data(f) for f in figures)

    def test_empty_figures_have_none(self):
        import plotly.graph_objects as go

        from app.workflows.ai_chat import figure_has_data

        assert not figure_has_data(go.Figure(go.Scatter(x=[], y=[])))
        assert not figure_has_data(go.Figure())
        assert not figure_has_data(None)

    @patch("app.services.ai_chat.ai_client.AIClientService.stream_tool_loop")
    def test_lc_pie_chart_is_not_called_empty(self, mock_loop):
        result = _figure_turn(mock_loop, "fig = lc.pie_charts()['WT'].figure")
        assert result.figure is not None
        assert "empty figure" not in result.assistant_message


def _figure_turn(mock_loop, code, plan="Plotting.", raw_import=False):
    """One Ask Your Data turn over the canonical data whose code is ``code``."""
    from app.models.experiment import ExperimentConfig
    from tests.evals import reference_analysis as ref
    df = ref.load_canonical()
    mock_loop.side_effect = canned_stream(f"{plan}\n\n```python\n{code}\n```")
    return finish(AIChatWorkflow.stream_data_questions_message(
        "plot it", AIChatWorkflow.start_data_questions_session(df), df,
        experiment=ExperimentConfig(conditions_list=["WT", "KO"],
                                    number_of_samples_list=[3, 3]),
        normalization="none" if raw_import else None, raw_import=raw_import,
    ))


@patch("app.services.ai_chat.ai_client.AIClientService.stream_tool_loop")
class TestFiguresInAskYourData:
    """Custom Visualization merged into Data Questions (2026-11-08): a turn
    may return a figure, a table, or both, with the viz tab's checks."""

    def test_a_figure_turn_returns_the_figure(self, mock_loop):
        result = _figure_turn(
            mock_loop, "fig = px.bar(df, x='ClassKey', y='concentration[s1]')",
        )
        assert result.figure is not None and result.result_df is None
        assert result.session.messages[-1].code

    def test_a_figure_and_a_table_together(self, mock_loop):
        result = _figure_turn(
            mock_loop,
            "result_df = df.groupby('ClassKey').size().reset_index(name='n')\n"
            "fig = px.bar(result_df, x='ClassKey', y='n')",
        )
        assert result.figure is not None and result.result_df is not None

    def test_an_empty_figure_is_not_shown_and_says_why(self, mock_loop):
        result = _figure_turn(
            mock_loop,
            "fig = px.bar(df[df['ClassKey'] == 'nope'], x='ClassKey', "
            "y='concentration[s1]')",
        )
        assert result.figure is None
        assert "empty figure" in result.assistant_message

    def test_printed_output_is_part_of_the_answer(self, mock_loop):
        """Regression (AQ7, from Custom Visualization): printed output
        vanished with a rerun and later turns could not see it."""
        result = _figure_turn(
            mock_loop,
            "print('rows plotted: 24')\n"
            "fig = px.bar(df, x='ClassKey', y='concentration[s1]')",
        )
        assert "```\nrows plotted: 24\n```" in result.assistant_message
        assert "rows plotted: 24" in result.session.messages[-1].content

    def test_the_answer_is_written_from_the_figure(self, mock_loop, monkeypatch):
        """Custom Visualization's answers had no lead-in (feedback
        2026-10-27); the answer call now sees what the figure holds."""
        from app.services.ai_chat.ai_client import AIClientService
        sent = {}

        def _complete(messages, system_prompt, config, on_text=None):
            sent["request"] = messages[0]["content"]
            return "PC has the most species."

        monkeypatch.setattr(AIClientService, "complete", staticmethod(_complete))
        result = _figure_turn(
            mock_loop,
            "counts = df.groupby('ClassKey').size().reset_index(name='n')\n"
            "fig = px.bar(counts, x='ClassKey', y='n', title='Species per class')",
        )
        assert "<figure>" in sent["request"]
        assert "title: Species per class" in sent["request"]
        assert result.assistant_message.startswith("PC has the most species.")

    def test_raw_data_is_said_to_be_raw(self, mock_loop, monkeypatch):
        """Raw pipeline imports were refused by Custom Visualization; now
        they are plotted, and the model is told to say they are raw."""
        from app.services.ai_chat.ai_client import AIClientService
        sent = {}

        def _complete(messages, system_prompt, config, on_text=None):
            sent["request"] = messages[0]["content"]
            return "Done."

        monkeypatch.setattr(AIClientService, "complete", staticmethod(_complete))
        _figure_turn(mock_loop, "fig = px.bar(df, x='ClassKey', y='concentration[s1]')",
                     raw_import=True)
        question = mock_loop.call_args.kwargs["messages"][-1]["content"]
        for text in (question, sent["request"]):
            assert "main pipeline's raw data" in text
            assert "any figure's title" in text


class TestRegressions:
    """AQ11: fixes that had no test."""

    @patch("app.services.ai_chat.ai_client.AIClientService.stream_tool_loop")
    def test_printing_without_a_result_is_an_info_turn(
        self, mock_loop, source_df, transform_session,
    ):
        """8af20ad: a turn that prints what it found (to plan a transform)
        and sets no result_df is a successful info-only turn, its output
        shown as the answer, not a failed transformation."""
        mock_loop.side_effect = canned_stream(
            "Listing the classes.\n\n"
            "```python\nprint(sorted(df['lipid_class'].unique()))\n```"
        )
        result = finish(AIChatWorkflow.stream_transform_message(
            "Which classes are there?", transform_session, source_df,
        ))
        t = result.transformation
        assert t.success and t.is_info_only
        assert t.result_df is None
        assert "['PC', 'PE', 'SM']" in result.assistant_message

    @patch("app.services.ai_chat.ai_client.AIClientService.stream_tool_loop")
    def test_bare_code_block_with_a_table_is_not_an_empty_answer(
        self, mock_loop, source_df,
    ):
        """d9f3ac6: a reply that is only a code block setting result_df got
        the "I wasn't able to generate a response" fallback."""
        mock_loop.side_effect = canned_stream(
            "```python\nresult_df = df.head(2)\n```"
        )
        session = AIChatWorkflow.start_data_questions_session(source_df)
        result = finish(AIChatWorkflow.stream_data_questions_message(
            "first two rows", session, source_df,
        ))
        assert result.result_df is not None and len(result.result_df) == 2
        assert result.assistant_message == "Here's the result:"


@patch("app.services.ai_chat.ai_client.AIClientService.stream_tool_loop")
def test_data_questions_table_with_moved_values_is_not_an_answer(mock_loop):
    """B1: the 2026-10-20 misalignment, written as Data Questions code. The
    table is withheld and the reason goes back to the model."""
    path = Path(__file__).parents[1] / "fixtures" / "ai_studio_test_dataset.csv"
    df = pd.read_csv(path)
    code = (
        "kept = df[df['QualityScore'] > 70]\n"
        "result_df = pd.DataFrame({'feature': kept['feature'].values})\n"
        "for col in ['KO-1', 'KO-2', 'KO-3']:\n"
        "    result_df[col] = kept[col]\n"
    )
    mock_loop.side_effect = canned_stream(
        f"Here are the KO values.\n\n```python\n{code}```"
    )
    session = AIChatWorkflow.start_data_questions_session(df)
    result = finish(AIChatWorkflow.stream_data_questions_message(
        "KO values of lipids with quality above 70", session, df,
    ))
    assert result.result_df is None
    assert "failed a check" in result.assistant_message
    assert "reset_index(drop=True)" in result.session.messages[-1].content

    mock_loop.side_effect = canned_stream(
        "Here are the KO values.\n\n```python\n"
        + code.replace("df['QualityScore'] > 70]",
                       "df['QualityScore'] > 70].reset_index(drop=True)")
        + "```"
    )
    result = finish(AIChatWorkflow.stream_data_questions_message(
        "KO values of lipids with quality above 70", session, df,
    ))
    assert result.result_df is not None
    assert "failed a check" not in result.assistant_message


@patch("app.services.ai_chat.ai_client.AIClientService.stream_tool_loop")
def test_keeping_refused_columns_reruns_the_last_code(mock_loop):
    """The user confirms 'Reference_1' is a sample: the same code runs
    again without an AI call, and the choice is in the conversation."""
    df = pd.DataFrame({
        "name": ["PC 34:1", "PE 36:2"],
        "Reference_1": [1.0, 2.0],
        "Sample_2": [3.0, 4.0],
    })
    mock_loop.side_effect = canned_stream(
        "Converting.\n\n```python\nresult_df = df.copy()\n```"
    )
    _, session = AIChatWorkflow.start_transform_chat(df)
    refused = finish(AIChatWorkflow.stream_transform_message(
        "convert", session, df,
    ))
    assert refused.transformation.metadata_columns == ("Reference_1",)

    kept = AIChatWorkflow.keep_transform_columns(
        refused.session, df, ("Reference_1",),
    )
    assert mock_loop.call_count == 1
    assert kept.transformation.success is True
    assert list(kept.transformation.result_df.columns) == list(df.columns)
    assert kept.session.messages[-1].content.startswith(
        "You confirmed these are samples: `Reference_1`."
    )


@patch("app.services.ai_chat.ai_client.AIClientService.stream_tool_loop")
def test_numbers_the_code_never_produced_are_recorded(mock_loop, source_df):
    """B2: the explanation is written before the code runs, so its numbers
    are claims. Recorded on the step result for the turn log."""
    mock_loop.side_effect = canned_stream(
        "There are 30 lipids, 3 of them in the table, with total 300.\n\n"
        "```python\nprint(len(df))\nresult_df = df.head(3)\n```"
    )
    session = AIChatWorkflow.start_data_questions_session(source_df)
    result = finish(AIChatWorkflow.stream_data_questions_message(
        "how many lipids?", session, source_df,
    ))
    # 3 is below 10; 300 is in the table (area_s1); 30 is nowhere.
    assert result.unverified_numbers == ("30",)


@patch("app.services.ai_chat.ai_client.AIClientService.stream_tool_loop")
def test_miscolored_direction_chart_is_flagged_in_the_answer(mock_loop):
    """B3: the chart is shown, with a warning the model sees next turn."""
    from app.models.experiment import ExperimentConfig
    from tests.evals import reference_analysis as ref
    from tests.unit.test_ai_output_checks import MISCOLORED_BARS
    df = ref.load_canonical()
    experiment = ExperimentConfig(conditions_list=["WT", "KO"],
                                  number_of_samples_list=[3, 3])
    mock_loop.side_effect = canned_stream(
        f"Top 10 by significance.\n\n```python\n{MISCOLORED_BARS}```"
    )
    session = AIChatWorkflow.start_data_questions_session(df)
    result = finish(AIChatWorkflow.stream_data_questions_message(
        "top 10 colored by direction", session, df, experiment=experiment,
    ))
    assert result.figure is not None
    assert "colors do not follow the direction" in result.assistant_message


@patch("app.services.ai_chat.ai_client.AIClientService.stream_tool_loop")
def test_the_model_is_told_the_confirmed_samples(mock_loop, source_df, transform_session):
    """It writes the transform knowing which columns are samples; the
    conversation keeps the user's own words."""
    mock_loop.side_effect = canned_stream("Which columns?")
    result = finish(AIChatWorkflow.stream_transform_message(
        "convert", transform_session, source_df,
        sample_columns=["area_s1", "area_s2"],
    ))
    sent = mock_loop.call_args.kwargs["messages"][-1]["content"]
    assert "Sample columns the user confirmed" in sent
    assert "`area_s1`, `area_s2`" in sent
    assert result.session.messages[-2].content == "convert"


class TestAnswerWrittenFromResults:
    """Fix 2: the explanation streams before the code runs, so its numbers
    were guesses. A second call now writes the answer from the output."""

    CODE = "print(len(df))\nresult_df = df.head(2)"

    def _turn(self, mock_loop, source_df, monkeypatch, complete):
        from app.services.ai_chat.ai_client import AIClientService
        monkeypatch.setattr(AIClientService, "complete", staticmethod(complete))
        mock_loop.side_effect = canned_stream(
            f"Counting the rows.\n\n```python\n{self.CODE}\n```"
        )
        session = AIChatWorkflow.start_data_questions_session(source_df)
        return finish(AIChatWorkflow.stream_data_questions_message(
            "how many lipids?", session, source_df,
        ))

    @patch("app.services.ai_chat.ai_client.AIClientService.stream_tool_loop")
    def test_the_answer_comes_from_the_output(self, mock_loop, source_df, monkeypatch):
        sent = {}

        def _complete(messages, system_prompt, config, on_text=None):
            sent["request"] = messages[0]["content"]
            sent["max_tokens"] = config.max_tokens
            return "There are 3 lipids; the table shows the first two."

        result = self._turn(mock_loop, source_df, monkeypatch, _complete)
        request = sent["request"]
        assert "<question>\nhow many lipids?" in request
        assert "Counting the rows." in request and self.CODE in request
        assert "<printed_output>\n3\n</printed_output>" in request
        assert "2 rows x 4 columns" in request and "PC(34:1)" in request
        assert sent["max_tokens"] == 1024
        assert result.assistant_message.startswith(
            "There are 3 lipids; the table shows the first two.")
        assert "```\n3\n```" in result.assistant_message  # output kept
        assert "Counting the rows." not in result.assistant_message

    @patch("app.services.ai_chat.ai_client.AIClientService.stream_tool_loop")
    def test_a_number_the_answer_makes_up_is_still_flagged(
        self, mock_loop, source_df, monkeypatch,
    ):
        result = self._turn(mock_loop, source_df, monkeypatch,
                            lambda **kw: "There are 3 lipids, 57 in total.")
        assert result.unverified_numbers == ("57",)

    @patch("app.services.ai_chat.ai_client.AIClientService.stream_tool_loop")
    def test_a_failed_answer_call_keeps_the_plan_and_output(self, mock_loop, source_df):
        """tests/conftest.py makes the call fail, as with no API key."""
        mock_loop.side_effect = canned_stream(
            f"Counting the rows.\n\n```python\n{self.CODE}\n```"
        )
        session = AIChatWorkflow.start_data_questions_session(source_df)
        result = finish(AIChatWorkflow.stream_data_questions_message(
            "how many lipids?", session, source_df,
        ))
        assert result.assistant_message.startswith("Counting the rows.")
        assert result.result_df is not None

    def test_the_first_call_is_told_not_to_state_results(self):
        from app.services.ai_chat.prompt_templates import data_questions_system_prompt
        prompt = data_questions_system_prompt()
        assert "say what you will compute, not what it will find" in prompt

    def test_the_answer_call_knows_the_table_is_below(self):
        """First real answers said "the table above"; it renders below."""
        from app.services.ai_chat.prompt_templates import (
            answer_from_results_system_prompt,
        )
        assert "panel below your answer" in answer_from_results_system_prompt()


class TestRepeatedLipidNames:
    """M10: a raw LipidSearch export has one row per identification, so
    counting rows disagrees with the pipeline's one row per lipid. The AI
    is told when lipid names repeat."""

    raw = pd.DataFrame({
        "LipidMolec": ["PC 34:1", "PC 34:1", "PE 36:2", "TG 52:2", "TG 52:2"],
        "ClassKey": ["PC", "PC", "PE", "TG", "TG"],
        "MainIon": ["M+H", "M+HCOO", "M-H", "M+NH4", "M+Na"],
        "intensity[s1]": [10.0, 1.0, 5.0, 7.0, 2.0],
    })

    def test_data_questions_are_told(self):
        context = AIChatWorkflow.start_data_questions_session(self.raw).schema_context
        assert "## Rows are identifications, not lipids" in context
        assert "2 lipid names appear on more than one row (4 rows; e.g. `PC 34:1`)" in context
        assert "different adducts (see MainIon)" in context
        assert "(3 distinct names in 5 rows)" in context

    def test_transforms_are_told(self):
        context = AIChatWorkflow.start_transform_session(self.raw).schema_context
        assert "## Rows are identifications, not lipids" in context

    def test_one_row_per_lipid_says_nothing(self):
        unique = self.raw.drop_duplicates("LipidMolec")
        assert "identifications" not in (
            AIChatWorkflow.start_data_questions_session(unique).schema_context)


@patch("app.services.ai_chat.ai_client.AIClientService.stream_tool_loop")
def test_data_questions_lc_knows_the_bqc_condition(mock_loop):
    """lc in the sandbox gets the Studio's BQC label, so lc.compare_classes
    leaves BQC out like the app's Bar Chart page and the answer says so."""
    from tests.evals import reference_analysis as ref
    df = ref.load_canonical()
    experiment = ExperimentConfig(
        conditions_list=["WT", "KO", "QC"], number_of_samples_list=[2, 2, 2],
    )
    mock_loop.side_effect = canned_stream(
        "Comparing classes.\n\n```python\nresult_df = lc.compare_classes()\n```"
    )
    session = AIChatWorkflow.start_data_questions_session(df)
    result = finish(AIChatWorkflow.stream_data_questions_message(
        "compare classes", session, df, experiment=experiment, bqc_label="QC",
    ))
    assert "BQC samples (QC) are left out" in result.assistant_message


class TestTheModelIsToldWhatTheValuesAre:
    """Power-user feedback 2026-10-27: the AI called protein-normalized
    values concentrations. `concentration[...]` columns come from protein
    normalization too, so the main pipeline's method is now passed in."""

    @patch("app.services.ai_chat.ai_client.AIClientService.stream_tool_loop")
    def test_data_questions_question_and_answer_get_the_units(
        self, mock_loop, source_df, monkeypatch,
    ):
        from app.services.ai_chat.ai_client import AIClientService
        sent = {}

        def _complete(messages, system_prompt, config, on_text=None):
            sent["request"] = messages[0]["content"]
            return "Done."

        monkeypatch.setattr(AIClientService, "complete", staticmethod(_complete))
        mock_loop.side_effect = canned_stream(
            "Rows.\n\n```python\nresult_df = df.head(2)\n```"
        )
        session = AIChatWorkflow.start_data_questions_session(source_df)
        finish(AIChatWorkflow.stream_data_questions_message(
            "top lipids?", session, source_df, normalization="protein",
        ))
        question = mock_loop.call_args.kwargs["messages"][-1]["content"]
        assert "intensity per µg protein (relative, not molar)" in question
        assert "intensity per µg protein (relative, not molar)" in sent["request"]

    @patch("app.services.ai_chat.ai_client.AIClientService.stream_tool_loop")
    def test_an_upload_is_said_to_have_unknown_units(self, mock_loop, source_df):
        mock_loop.side_effect = canned_stream("No code needed.")
        session = AIChatWorkflow.start_data_questions_session(source_df)
        finish(AIChatWorkflow.stream_data_questions_message(
            "describe", session, source_df,
        ))
        question = mock_loop.call_args.kwargs["messages"][-1]["content"]
        assert "units are unknown" in question
        # 2026-12 logs: told "LipidCruncher did not normalize them", the AI
        # titled an upload's figures "(raw, not normalized)".
        assert "did not normalize" not in question
        assert "never call them raw" in question



def test_data_that_needs_no_converting_is_offered_cleaning():
    """2026-12-10: the Transform tab offers to clean data LipidCruncher
    already reads, and says when the sidebar converted the upload."""
    wide = pd.DataFrame({"Molecule": ["PC 34:1", "TG 52:2"],
                         "WT_1": [1.0, 2.0], "KO_1": [3.0, 4.0]})
    diagnostic, _ = AIChatWorkflow.start_transform_chat(wide)
    assert diagnostic.is_supported
    assert "No transformation needed" in diagnostic.message
    assert "To clean it first, ask here" in diagnostic.message

    diagnostic, _ = AIChatWorkflow.start_transform_chat(wide, converted=True)
    assert diagnostic.message.startswith(
        "The sidebar has already turned your file into **Generic** format")
    assert "To clean it first, ask here" in diagnostic.message
