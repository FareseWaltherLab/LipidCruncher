"""
The AI Studio's part of the adapter: its session state, its reset stage, the
sidebar snapshots kept across a visit to another page, the Studio's data (an
upload or pipeline import, the applied experiment, its reset, leaving the
page), and the AI chat, answer cache, usage limit and logging calls. StreamlitAdapter inherits
AIStudioAdapter; SessionState inherits AIStudioState.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st

from ..constants import PAGE_APP, PAGE_LANDING
from ..models.experiment import ExperimentConfig
from ..workflows.ai_studio import AIStudioWorkflow


@dataclass
class AIStudioState:
    """The AI Studio's session state fields (see SessionState)."""

    # --- AI Chat (owner: ai_chat/chat_panel.py) ---
    chat_transform_session: Optional[Any] = None
    chat_data_questions_session: Optional[Any] = None
    # About the app rather than the data, so no reset clears it (see
    # _ROUTING_FIELDS); the AI Studio's Back to Home does.
    chat_lc_questions_session: Optional[Any] = None
    chat_mode: Optional[str] = None
    chat_transform_result: Optional[pd.DataFrame] = None
    chat_transform_report: Optional[Any] = None
    # Sample columns with metadata-like names: refused by the last transform
    # turn / confirmed by the user as samples for this conversation.
    chat_transform_refused_metadata: Tuple[str, ...] = ()
    chat_transform_kept_columns: Tuple[str, ...] = ()
    # Ask Your Data: message index -> (table, figure) that turn returned,
    # either None, replayed under that message on every rerun.
    chat_questions_outputs: Dict[int, Any] = field(default_factory=dict)

    # --- AI Studio (owner: ui/ai_studio/; written by AIStudioAdapter) ---
    # `chat_studio_df_original` holds the dataframe with the user's
    # original sample column names (what they uploaded / imported). It is
    # what the data preview and Transform tab read. `chat_studio_df` holds
    # a reordered/renamed copy with sample columns normalized to
    # `intensity[s1..sN]` per condition — what Ask Your Data reads, because
    # ExperimentConfig (and so `lc`) generates its sample labels as s1..sN.
    chat_studio_df: Optional[pd.DataFrame] = None
    chat_studio_df_original: Optional[pd.DataFrame] = None
    # The sidebar's conversion of a file with one row per lipid and sample
    # to one column per sample, or None: what the Transform tab reads then.
    chat_studio_df_converted: Optional[pd.DataFrame] = None
    chat_studio_experiment: Optional[Any] = None
    # Tracks where the AI Studio data came from. None for direct upload,
    # 'qc_filtered', 'normalized' or 'raw' for the pipeline imports. Ask
    # Your Data tells the AI when the data are 'raw', so its answers and
    # figures say so; Transform is pointless for the processed imports.
    chat_studio_pipeline_source: Optional[str] = None
    # For a QC-filtered import: what the Quality Check left out, which the
    # page shows and Ask Your Data tells the AI.
    chat_studio_qc_note: Optional[str] = None
    # Detected format string (DataFormat.value) for the uploaded file.
    # Used to block the AI Studio flow when a known standard format
    # (LipidSearch, MS-DIAL) is uploaded directly — those should be
    # processed through the main pipeline first.
    chat_studio_detected_format: Optional[str] = None
    # Names of the columns in `chat_studio_df_original` that the user
    # (or pipeline import) marked as sample-intensity columns. Used by
    # the sandbox to pre-coerce these to numeric before exposing the
    # DataFrame to AI-generated code, preventing TypeError on
    # arithmetic when the raw CSV inferred string dtypes.
    chat_studio_sample_columns_original: Optional[List[str]] = None
    # Names of the same columns AFTER the apply-step rename to
    # `{intensity|concentration}[s1..sN]`. Used when Ask Your Data
    # pre-coerces `chat_studio_df` (the renamed copy).
    chat_studio_sample_columns_renamed: Optional[List[str]] = None


# The 'ai_studio' stage of _STAGES (see _Stage).
AI_STUDIO_KEYS = dict(
    fields=frozenset({
        'chat_transform_session',
        'chat_data_questions_session', 'chat_mode', 'chat_transform_result',
        'chat_transform_report', 'chat_transform_refused_metadata',
        'chat_transform_kept_columns',
        'chat_questions_outputs',
        'chat_studio_df', 'chat_studio_df_original', 'chat_studio_experiment',
        'chat_studio_df_converted',
        'chat_studio_pipeline_source', 'chat_studio_qc_note',
        'chat_studio_detected_format',
        'chat_studio_sample_columns_original',
        'chat_studio_sample_columns_renamed',
    }),
    widgets=frozenset({
        'chat_input', 'chat_apply_transform', 'chat_download_transform',
        'chat_download_removed_lipids', 'chat_keep_metadata_columns',
        'chat_input_questions', 'chat_input_transform',
        'chat_input_lc_questions', 'chat_retry_lc',
        'ai_studio_file_uploader', 'ai_studio_import_pipeline',
        'ai_studio_pipeline_choice', 'studio_sample_family',
        'studio_sample_cols_select', 'studio_conditions_editor',
        'studio_exclude_samples', 'studio_sample_cols_radio',
        'studio_long_layout_radio', 'studio_download_converted',
        'studio_bqc_radio', 'studio_bqc_label_radio',
        'studio_confirm_checkbox',
        'chat_retry_dq', 'chat_retry_transform',
    }),
    # The data the tabs work on and what they derived from it, cleared
    # with it (AQ13: these used to survive a reset that cleared
    # chat_studio_df).
    plain=frozenset({
        'studio_conditions', 'studio_applied_snapshot',
        # (file id, the AI's ColumnRoles or None), asked once per upload.
        'studio_ai_columns',
        'chat_studio_file_id', 'chat_studio_upload_kept',
        'chat_studio_normalization',
        'chat_studio_bqc_label',
        'chat_transform_diagnostic', 'chat_turn_ids',
        # The sidebar reading the diagnostic was built from (see
        # display_transform_chat).
        'chat_transform_basis',
        'chat_pending_prompt_dq', 'chat_pending_prompt_transform',
        'chat_pending_prompt_lc',
        'chat_lc_retry_input',
        'chat_dq_last_error', 'chat_dq_failed_input', 'chat_dq_notice',
        'chat_transform_last_error', 'chat_transform_failed_input',
        'chat_transform_notice',
    }),
    # Per-turn feedback widgets (_interaction_log.py).
    prefixes=('fb_', 'note_', 'send_note_'),
)


# Sidebar widget keys that need a snapshot when the user navigates to a
# different page (main app ↔ AI Studio). Without this, Streamlit garbage-
# collects keys whose widgets did not render in the current run, and the
# user loses their experiment configuration on every round-trip.
_MAIN_APP_NAV_WIDGET_KEYS = (
    'data_format_select', 'n_conditions',
    'bqc_radio', 'bqc_label_radio', 'confirm_checkbox',
    'grouping_radio', 'manual_sample_override',
)
_MAIN_APP_NAV_WIDGET_PREFIXES = (
    'cond_name_', 'n_samples_', 'select_',
)
# The Assign Conditions table is not listed: Streamlit refuses to restore a
# data_editor through session state, so its values are kept in the plain
# 'studio_conditions' key instead, which navigation does not drop.
_AI_STUDIO_NAV_WIDGET_KEYS = (
    'studio_sample_cols_radio', 'studio_sample_family',
    'studio_long_layout_radio',
    'studio_sample_cols_select',
    'studio_bqc_radio', 'studio_bqc_label_radio',
    'studio_exclude_samples', 'studio_confirm_checkbox',
)
_AI_STUDIO_NAV_WIDGET_PREFIXES = ()
_NAV_PRESERVE_PREFIX = '_nav_preserved_'


class AIStudioAdapter:
    """The AI Studio's data and navigation state; StreamlitAdapter inherits
    it. The tabs' AI calls, usage limits and logging are AIChatCalls
    (ai_chat_calls.py)."""

    @staticmethod
    def _snapshot_widgets(static_keys, prefixes) -> None:
        """Copy each named/prefixed widget key into a parallel
        ``_nav_preserved_*`` key. Shared by the per-page preserve helpers
        below. Streamlit garbage-collects widget keys whose widgets don't
        render in the current run, so without this snapshot the user
        would lose their sidebar configuration on every cross-page hop.
        """
        keys = list(static_keys)
        keys += [
            k for k in list(st.session_state.keys())
            if isinstance(k, str) and k.startswith(prefixes)
        ]
        for key in keys:
            if key in st.session_state:
                st.session_state[f'{_NAV_PRESERVE_PREFIX}{key}'] = (
                    st.session_state[key]
                )

    @classmethod
    def preserve_main_app_widgets(cls) -> None:
        """Snapshot main-app sidebar widget keys before the user navigates
        to a different page. Restored on re-entry by
        ``restore_navigation_widgets()``."""
        cls._snapshot_widgets(
            _MAIN_APP_NAV_WIDGET_KEYS, _MAIN_APP_NAV_WIDGET_PREFIXES,
        )
        # The file uploader cannot be snapshotted; it comes back empty.
        if st.session_state.get('raw_df') is not None:
            st.session_state['upload_kept_across_pages'] = True

    @classmethod
    def preserve_ai_studio_widgets(cls) -> None:
        """Snapshot AI Studio sidebar widget keys before the user
        navigates to a different page. Restored on re-entry by
        ``restore_navigation_widgets()``."""
        cls._snapshot_widgets(
            _AI_STUDIO_NAV_WIDGET_KEYS, _AI_STUDIO_NAV_WIDGET_PREFIXES,
        )

    @staticmethod
    def restore_navigation_widgets() -> None:
        """Restore any widget key that was preserved by either
        ``preserve_main_app_widgets()`` or ``preserve_ai_studio_widgets()``
        and is currently absent from session_state. Generic over both
        pages because each page's widget keys have unique prefixes — keys
        not matching any rendered widget on the current page are simply
        unused. If Streamlit kept the widget alive, the live value wins.
        """
        prefix_len = len(_NAV_PRESERVE_PREFIX)
        for key in list(st.session_state.keys()):
            if not isinstance(key, str):
                continue
            if not key.startswith(_NAV_PRESERVE_PREFIX):
                continue
            target = key[prefix_len:]
            if target not in st.session_state:
                st.session_state[target] = st.session_state[key]

    # ------------------------------------------------------------------
    # AI Studio data: the upload or pipeline import, the applied experiment
    # ------------------------------------------------------------------

    @staticmethod
    def clear_studio_data() -> None:
        """Reset all data-dependent chat sessions and sidebar widget keys when
        the underlying data changes (new upload, pipeline import, navigation).
        Widget keys must be popped (not assigned None) — Streamlit refuses
        direct assignment to a widget's key after the widget has rendered.
        """
        st.session_state.chat_studio_df = None
        st.session_state.chat_studio_df_original = None
        st.session_state.chat_studio_df_converted = None
        st.session_state.chat_studio_file_id = None
        st.session_state.chat_studio_upload_kept = False
        st.session_state.chat_studio_experiment = None
        st.session_state.chat_studio_pipeline_source = None
        st.session_state.chat_studio_qc_note = None
        st.session_state.chat_studio_normalization = None
        st.session_state.chat_studio_bqc_label = None
        st.session_state.chat_studio_detected_format = None
        st.session_state.chat_studio_sample_columns_original = None
        st.session_state.chat_studio_sample_columns_renamed = None
        st.session_state.studio_applied_snapshot = None
        # The AI's reading of the old data: every import shares one file id.
        st.session_state.pop('studio_ai_columns', None)
        # Sidebar widget keys, and the Assign Conditions table's values.
        # Pre-populated values from a pipeline import would otherwise leak into
        # a subsequent fresh upload or different import.
        static_widget_keys = (
            'studio_sample_cols_radio', 'studio_sample_family',
            'studio_long_layout_radio',
            'studio_sample_cols_select', 'studio_conditions',
            'studio_conditions_editor',
            'studio_bqc_radio', 'studio_bqc_label_radio',
            'studio_exclude_samples', 'studio_confirm_checkbox',
        )
        for key in static_widget_keys:
            st.session_state.pop(key, None)
        # Cross-page snapshots written by preserve_ai_studio_widgets() would
        # otherwise re-populate the sidebar on the next rerun via
        # restore_navigation_widgets(), defeating the clear.
        nav_snapshot_keys = [
            key for key in list(st.session_state.keys())
            if isinstance(key, str)
            and key.startswith('_nav_preserved_studio_')
        ]
        for key in nav_snapshot_keys:
            st.session_state.pop(key, None)
        # Per-tab sessions
        st.session_state.chat_data_questions_session = None
        st.session_state.chat_transform_session = None
        st.session_state.chat_transform_diagnostic = None
        st.session_state.chat_questions_outputs = {}
        st.session_state.chat_transform_result = None
        st.session_state.chat_transform_report = None
        st.session_state.chat_transform_refused_metadata = ()
        st.session_state.chat_transform_kept_columns = ()
        # Each data tab's last failed turn, shown with a Retry, and any
        # pending notice were about the old data (the keys of
        # ui/ai_chat/_turn_errors.py).
        for tab in ('dq', 'transform'):
            st.session_state.pop(f'chat_{tab}_last_error', None)
            st.session_state.pop(f'chat_{tab}_failed_input', None)
            st.session_state.pop(f'chat_{tab}_notice', None)

    @classmethod
    def store_studio_upload(
        cls, df: pd.DataFrame, file_id: str, detected_format: Optional[str],
    ) -> None:
        """A new upload replaces the Studio's data and everything built on it."""
        cls.clear_studio_data()
        st.session_state.chat_studio_df = df
        st.session_state.chat_studio_df_original = df
        st.session_state.chat_studio_file_id = file_id
        st.session_state.chat_studio_detected_format = detected_format

    @staticmethod
    def set_studio_upload_kept(kept: bool) -> None:
        """Whether the stored upload stands in for the uploader, which lost
        its file while the page was unmounted."""
        st.session_state.chat_studio_upload_kept = kept

    @staticmethod
    def studio_pipeline_frames() -> Dict[str, Optional[pd.DataFrame]]:
        """The main pipeline's frames the Studio can import, by source
        ('qc_filtered', 'normalized', 'raw'); None where there is none yet."""
        processing = st.session_state.get("processing_frame")
        return {
            # The Quality Check module's output: normalized data without the
            # lipids its CoV filter and retention time check removed and the
            # samples removed after PCA. Only present
            # once the user has visited Module 2. It carries its own experiment
            # because sample removal renumbers the survivors (see
            # SessionState.qc_experiment).
            'qc_filtered': st.session_state.get("qc_continuation_df"),
            'normalized': st.session_state.get("normalized_df"),
            'raw': AIStudioWorkflow.raw_import_frame(
                processing.df if processing is not None else None,
                st.session_state.get("standardized_df"),
                st.session_state.get("raw_df"),
            ),
        }

    @classmethod
    def import_studio_pipeline_data(cls, source_key: str) -> None:
        """Bring one of the main pipeline's frames into the Studio, with its
        experiment and BQC label, and pre-fill the sidebar to match."""
        imported = cls.studio_pipeline_frames()[source_key]
        # Read pipeline state BEFORE clearing — clear_studio_data() only
        # touches AI Studio state, but reading first keeps the intent clear.
        handoff = st.session_state.get('qc_input_frame')
        pipeline_experiment, pipeline_bqc_label = AIStudioWorkflow.import_setup(
            source_key,
            st.session_state.get('experiment'),
            st.session_state.get('bqc_label'),
            handoff.experiment if handoff is not None else None,
            st.session_state.get('qc_input_bqc_label'),
            st.session_state.get('qc_experiment'),
        )
        normalization = AIStudioWorkflow.imported_normalization(
            source_key, st.session_state.get('normalization_result'),
        )

        # Reset all studio state + sidebar widgets so the import starts
        # clean (no stale conditions, sample counts, or BQC selections
        # leaking from a previous import or upload).
        cls.clear_studio_data()

        # Set the new data + provenance.
        st.session_state.chat_studio_df = imported
        st.session_state.chat_studio_df_original = imported
        st.session_state.chat_studio_file_id = "_pipeline_import"
        st.session_state.chat_studio_pipeline_source = source_key
        if source_key == 'qc_filtered':
            state = st.session_state
            cov_applied = (
                state.get('qc_input_bqc_label') is not None
                and state.get('_preserved_bqc_filter_choice') == "Yes"
            )
            state.chat_studio_qc_note = AIStudioWorkflow.qc_import_note(
                cov_threshold=state.get('qc_cov_threshold') if cov_applied else None,
                cov_kept=len(state.get('bqc_lipids_to_keep') or []) if cov_applied else 0,
                rt_removed=len(state.get('qc_rt_check_removed') or []),
                rt_kept=len(state.get('qc_rt_check_kept') or []),
                samples_removed=len(state.get('qc_samples_removed') or []),
            )
        st.session_state.chat_studio_normalization = normalization
        if pipeline_experiment is not None:
            st.session_state.chat_studio_experiment = pipeline_experiment
        if pipeline_bqc_label is not None:
            st.session_state.chat_studio_bqc_label = pipeline_bqc_label

        # Pre-populate every studio_* sidebar widget so the user doesn't
        # have to re-walk the flow — the next rerun renders the sidebar
        # with these values, the apply step runs, studio_applied_snapshot
        # is set, and the data tabs unlock immediately. Works for every
        # branch because:
        #   • Normalized imports already have intensity[*]/concentration[*]
        #     columns matching the experiment.
        #   • QC-filtered imports are the normalized frame minus the lipids
        #     and samples Quality Check removed, and pipeline_experiment is the
        #     QC-updated config, so the columns still match.
        #   • Raw imports use `standardized_df`, which has the same column
        #     rename applied, so auto-detection finds intensity[*] too.
        # For 'raw' (not cleaned, zero-filtered or normalized), Ask Your
        # Data tells the AI so, and its answers and figures say so.
        if pipeline_experiment is not None:
            st.session_state.studio_sample_cols_radio = "Yes"
            # The pipeline's columns are {prefix}[s1..sN], so the Assign
            # Conditions table's samples are the experiment's s-labels.
            st.session_state.studio_conditions = dict(zip(
                pipeline_experiment.full_samples_list,
                pipeline_experiment.extensive_conditions_list,
            ))
            st.session_state.studio_bqc_radio = (
                "Yes" if pipeline_bqc_label else "No"
            )
            if pipeline_bqc_label:
                st.session_state.studio_bqc_label_radio = pipeline_bqc_label
            st.session_state.studio_confirm_checkbox = True

    @staticmethod
    def store_studio_experiment(
        df: pd.DataFrame,
        experiment: ExperimentConfig,
        bqc_label: Optional[str],
        output_prefix: str,
        sample_columns: List[str],
        snapshot: tuple,
    ) -> None:
        """The apply step's result: the renamed frame and its experiment,
        which the Ask Your Data tab works on."""
        st.session_state.chat_studio_df = df
        st.session_state.chat_studio_experiment = experiment
        st.session_state.chat_studio_bqc_label = bqc_label
        # Persist the sample-column names so the sandbox can pre-coerce
        # them to numeric before exposing `df` to AI code. Two lists — one
        # for the original df (used by Transform) and one for the renamed df
        # (used by Ask Your Data). The renamed names are
        # always `{output_prefix}[s1..sN]` derived from the experiment.
        st.session_state.chat_studio_sample_columns_original = list(sample_columns)
        st.session_state.chat_studio_sample_columns_renamed = [
            f'{output_prefix}[{s}]' for s in experiment.full_samples_list
        ]
        # Ask Your Data reads the renamed df, whose columns change on
        # apply, so its session starts over. Transform reads the original
        # (which doesn't change on apply); it is still cleared on a fresh
        # upload via clear_studio_data().
        st.session_state.chat_data_questions_session = None
        st.session_state.chat_questions_outputs = {}
        st.session_state.studio_applied_snapshot = snapshot

    @staticmethod
    def unconfirm_studio_experiment() -> None:
        """Unchecking Confirm re-locks the data tabs, which gate on
        `studio_applied_snapshot`; re-checking re-applies because the stored
        snapshot is then None."""
        st.session_state.studio_applied_snapshot = None

    @staticmethod
    def studio_experiment() -> Optional[ExperimentConfig]:
        """The experiment applied in the sidebar (None before Confirm)."""
        return st.session_state.get("chat_studio_experiment")

    @classmethod
    def leave_studio_for_main_pipeline(cls) -> None:
        """Back to Main Pipeline.

        When the current Studio data came from a pipeline import, clear it
        on exit so the next re-entry shows a fresh import-choice sidebar (the
        user can pull raw or normalized data again). Direct uploads have no
        pipeline source and are preserved across the round-trip via the
        widget snapshot — Streamlit GCs studio_* keys while the AI Studio
        page isn't rendering, and restore_navigation_widgets() re-hydrates
        them on the way back. The uploader itself comes back empty.
        """
        if st.session_state.get('chat_studio_pipeline_source') is not None:
            cls.clear_studio_data()
        else:
            cls.preserve_ai_studio_widgets()
            if st.session_state.get('chat_studio_df_original') is not None:
                st.session_state.chat_studio_upload_kept = True
        st.session_state.page = PAGE_APP

    @classmethod
    def send_studio_upload_to_main_pipeline(cls) -> None:
        """Go to Main Pipeline from the standard-format advisory. Clear AI
        Studio state — the user has chosen to take the data through the
        main pipeline instead. They'll re-import via the 'Import from main
        pipeline' control after Module 1 finishes."""
        cls.clear_studio_data()
        st.session_state.page = PAGE_APP

    @classmethod
    def leave_studio_for_home(cls) -> None:
        """Back to Home: clear all studio-specific state, the LipidCruncher
        Questions chat included."""
        cls.clear_studio_data()
        st.session_state.chat_lc_questions_session = None
        st.session_state.page = PAGE_LANDING
