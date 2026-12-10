"""
Main chat panel UI for AI-powered interactions.

The ``display_*`` entry points start each tab's conversation and delegate
to the tab's UI module. The helpers below are what the three tab UIs share:
message rendering, example prompts, the usage-limit gate, the chat input,
and one code-writing turn.
"""
import streamlit as st

from app.adapters.streamlit_adapter import StreamlitAdapter
from ._interaction_log import record_turn, render_feedback
from ._safe_markdown import safe_markdown, safe_stream
from ._turn_errors import clear_failure, record_failure


def render_messages(session, outputs=None) -> None:
    """Each message, its code (if any) under "View code", and feedback.

    ``outputs(index)`` draws what that message's turn returned (a table, a
    figure) under its text."""
    for i, msg in enumerate(session.messages):
        with st.chat_message(msg.role):
            st.markdown(safe_markdown(msg.content))
            if outputs is not None:
                outputs(i)
            if msg.code:
                with st.expander("View code"):
                    st.code(msg.code, language="python")
            render_feedback(msg)


def render_example_prompts(prompts, key_prefix: str, pending_key: str) -> None:
    """One button per example prompt, two a row so their text fits; a
    click sends it as the next turn."""
    for i, prompt in enumerate(prompts):
        if i % 2 == 0:
            cols = st.columns(2)
        with cols[i % 2]:
            if st.button(
                prompt,
                key=f"{key_prefix}_example_{i}",
                width='stretch',
            ):
                st.session_state[pending_key] = prompt
                st.rerun()


def usage_refused(runs_code: bool = True) -> bool:
    """Show why no turn may start now, if so (before drawing the input)."""
    refusal = StreamlitAdapter.ai_usage_refusal(runs_code=runs_code)
    if refusal:
        st.warning(refusal)
    return bool(refusal)


def start_turn_refused(runs_code: bool = True) -> bool:
    """Count the turn about to run; show the refusal if a limit stops it."""
    refusal = StreamlitAdapter.start_ai_turn(runs_code=runs_code)
    if refusal:
        st.warning(refusal)
    return bool(refusal)


def next_user_input(pending_key: str, placeholder: str, key: str):
    """A clicked example (or Retry) prompt if there is one, else the chat
    input's value."""
    user_input = st.session_state.pop(pending_key, None)
    if user_input is None:
        user_input = st.chat_input(placeholder, key=key)
    return user_input


def run_code_turn(
    tab: str,
    log_tab: str,
    user_input: str,
    history,
    stream,
    on_result,
    spinner: str = "Thinking...",
    answer_streams: bool = False,
    **log_context,
) -> None:
    """Run one turn of a code-writing tab, then rerun.

    Shows the question, streams the explanation from ``stream()``'s
    generator, then calls its ``finalize()``. ``on_result(result,
    streamed_text)`` stores the tab's result and returns the tab's own
    ``record_turn`` fields (code, produced_table, ...). A failure is kept
    for the tab's Retry. Either way the turn is logged, with
    ``log_context`` (df, experiment). With ``answer_streams``, ``finalize``
    takes ``on_answer`` and the answer it writes shows as it streams.
    """
    with st.chat_message("user"):
        st.markdown(user_input)

    # The explanation streams here; code, tables and figures render
    # canonically after the rerun below.
    with st.chat_message("assistant"):
        try:
            with st.spinner(spinner):
                generator, finalize = stream()
                streamed = st.write_stream(safe_stream(generator))
            if answer_streams:
                # Ask Your Data writes the answer from the code's output
                # (about 3 s after the code's own few): show it as it is
                # written, above the spinner.
                answer = st.empty()
                written = []

                def on_answer(text):
                    written.append(text)
                    answer.markdown(safe_markdown("".join(written)))

                with st.spinner("Running the code, then writing the answer..."):
                    result = finalize(on_answer=on_answer)
            else:
                with st.spinner("Running the code..."):
                    result = finalize()
            clear_failure(tab)
            fields = on_result(result, streamed or "")
            record_turn(
                log_tab, user_input, result.assistant_message,
                assistant_msg=result.session.messages[-1],
                history=history, **fields, **log_context,
            )
        except Exception as e:
            record_failure(tab, user_input, str(e))
            record_turn(
                log_tab, user_input, "", error=str(e),
                history=history, **log_context,
            )

    st.rerun()


def display_transform_chat(source_df, converted: bool = False) -> None:
    """Display the Transform to Generic tab's chat.

    Creates a new transform session if one doesn't exist, then delegates
    to the transform-specific UI.

    Args:
        source_df: The user's uploaded DataFrame (pre-standardization).
        converted: ``source_df`` is the sidebar's conversion of a file with
            one row per lipid and sample, not the file as uploaded.
    """
    from app.workflows.ai_chat import AIChatWorkflow
    from app.workflows.ai_studio import AIStudioWorkflow
    from ._data_transform_ui import render_transform_chat

    # The opening message follows the sidebar's reading of the columns;
    # until the user writes, a changed reading (an overruled long layout)
    # rebuilds it.
    roles, long_overruled = (
        (None, False) if converted
        else StreamlitAdapter.studio_transform_reading(source_df)
    )
    basis = (roles, long_overruled, converted)
    session = st.session_state.get('chat_transform_session')
    if session is None or (
        not session.messages
        and st.session_state.get('chat_transform_basis') != basis
    ):
        diagnostic, session = AIChatWorkflow.start_transform_chat(
            source_df,
            # Raw data the pipeline standardized; raw data it never did is
            # read like an upload.
            raw_pipeline_import=(
                st.session_state.get('chat_studio_pipeline_source') == 'raw'
                and bool(AIStudioWorkflow.detected_sample_columns(source_df)[1])
            ),
            roles=roles,
            long_overruled=long_overruled,
            converted=converted,
        )
        st.session_state.chat_transform_diagnostic = diagnostic
        st.session_state.chat_transform_session = session
        st.session_state.chat_transform_basis = basis

    render_transform_chat(source_df)


def display_data_questions_chat(source_df) -> None:
    """Display the Ask Your Data chat panel.

    Creates a new data questions session if one doesn't exist,
    then delegates to the questions-specific UI.

    Args:
        source_df: The user's uploaded DataFrame.
    """
    from app.workflows.ai_chat import AIChatWorkflow
    from ._data_questions_ui import render_data_questions_chat

    # Initialize session if needed
    if st.session_state.get('chat_data_questions_session') is None:
        # Pipeline imports replace the data with the standardized /
        # normalized version, which matches Generic by structure even when
        # the user originally uploaded LipidSearch / MS-DIAL. Carry the
        # main app's format choice through so the AI doesn't tell the user
        # their LipidSearch dataset is "Generic Format".
        format_label_override = None
        if st.session_state.get('chat_studio_pipeline_source') is not None:
            format_label_override = st.session_state.get('format_type')
        st.session_state.chat_data_questions_session = (
            AIChatWorkflow.start_data_questions_session(
                source_df, format_label_override=format_label_override,
            )
        )

    render_data_questions_chat(source_df)


def display_lipidcruncher_questions_chat() -> None:
    """Display the LipidCruncher Questions chat panel.

    Answers questions about LipidCruncher features, methods,
    analysis options, and terminology. No data access needed.
    """
    from app.workflows.ai_chat import AIChatWorkflow
    from ._lipidcruncher_questions_ui import render_lc_questions_chat

    # Initialize session if needed
    if st.session_state.get('chat_lc_questions_session') is None:
        st.session_state.chat_lc_questions_session = (
            AIChatWorkflow.start_lc_questions_session()
        )

    render_lc_questions_chat()

