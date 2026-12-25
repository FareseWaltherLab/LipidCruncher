"""
Retention time plotting service.

Creates scatter plots of retention time vs. calculated mass
for lipid class identification quality checks, and of observed vs.
predicted retention time for the retention time consistency check.

Pure logic — no Streamlit dependencies.
"""

import itertools
from typing import Dict, List, Optional, Tuple

import pandas as pd
import plotly.graph_objects as go

from app.services.plotting._shared import (
    BASE_LAYOUT,
    CLASS_COLORS,
    MARKER_LINE,
    frame_axes,
)


MARKER_SIZE = 7


class RetentionTimePlotterService:
    """Creates retention time plots for lipid identification quality checks."""

    @staticmethod
    def plot_single_retention(
        df: pd.DataFrame,
        flagged: Optional[Dict[str, float]] = None,
    ) -> List[Tuple[go.Figure, pd.DataFrame]]:
        """Generate individual retention time plots for each lipid class.

        Args:
            df: DataFrame with ClassKey, BaseRt, CalcMass, LipidMolec columns.
            flagged: Species flagged by the retention time consistency check,
                each with its deviation from its class's trend (minutes).
                Given, they are drawn in red and retention_df gets a Flagged
                column.

        Returns:
            List of (figure, retention_df) tuples, one per lipid class,
            ordered by class frequency (most frequent first).

        Raises:
            ValueError: If df is empty or missing required columns.
        """
        if df is None or df.empty:
            raise ValueError("Input DataFrame is empty")
        for col in ('ClassKey', 'BaseRt', 'CalcMass', 'LipidMolec'):
            if col not in df.columns:
                raise ValueError(f"Missing required column: {col}")
        plots = []
        for lipid_class in df['ClassKey'].value_counts().index:
            class_df = df[df['ClassKey'] == lipid_class]
            retention_df = pd.DataFrame({
                'Mass': class_df['CalcMass'].values,
                'Retention': class_df['BaseRt'].values,
                'Species': class_df['LipidMolec'].values,
            })
            if flagged is not None:
                retention_df['Flagged'] = retention_df['Species'].isin(flagged)
            fig = _render_single_plot(retention_df, lipid_class, flagged or {})
            plots.append((fig, retention_df))
        return plots

    @staticmethod
    def plot_multi_retention(
        df: pd.DataFrame,
        selected_classes_list: List[str],
    ) -> Tuple[go.Figure, pd.DataFrame]:
        """Generate a retention time comparison plot for selected classes.

        Args:
            df: DataFrame with ClassKey, BaseRt, CalcMass, LipidMolec columns.
            selected_classes_list: Classes to include in the comparison.

        Returns:
            Tuple of (figure, retention_df).

        Raises:
            ValueError: If df is empty, missing required columns,
                or selected_classes_list is empty.
        """
        if df is None or df.empty:
            raise ValueError("Input DataFrame is empty")
        for col in ('ClassKey', 'BaseRt', 'CalcMass', 'LipidMolec'):
            if col not in df.columns:
                raise ValueError(f"Missing required column: {col}")
        if not selected_classes_list:
            raise ValueError("At least one class must be selected")

        all_classes = df['ClassKey'].value_counts().index.tolist()
        unique_colors = _get_unique_colors(len(all_classes))

        # Build combined data for selected classes
        plot_data = []
        for lipid_class in selected_classes_list:
            class_df = df[df['ClassKey'] == lipid_class]
            # Safe lookup: default to 0 if class not found in all_classes
            color_idx = all_classes.index(lipid_class) if lipid_class in all_classes else 0
            plot_data.append(pd.DataFrame({
                'Mass': class_df['CalcMass'],
                'Retention': class_df['BaseRt'],
                'LipidMolec': class_df['LipidMolec'],
                'Class': lipid_class,
                'Color': unique_colors[color_idx % len(unique_colors)],
            }))

        if not plot_data:
            retention_df = pd.DataFrame(columns=['Mass', 'Retention', 'LipidMolec', 'Class', 'Color'])
        else:
            retention_df = pd.concat(plot_data, ignore_index=True)
        fig = _render_multi_plot(retention_df)
        return fig, retention_df

    @staticmethod
    def plot_model_fit(species: pd.DataFrame, group: Optional[str] = None) -> go.Figure:
        """Observed vs. predicted retention time, flagged species in red.

        Args:
            species: RetentionTimeModelResult.species; species without a
                prediction (their class was not modelled) are left out.
            group: Plot only this group (e.g. 'PE P-'); None plots all.
        """
        shown = species[species['PredictedRt'].notna()]
        if group is not None:
            shown = shown[shown['Group'] == group]

        fig = go.Figure()
        if not shown.empty:
            low = min(shown['PredictedRt'].min(), shown['BaseRt'].min())
            high = max(shown['PredictedRt'].max(), shown['BaseRt'].max())
            fig.add_trace(go.Scatter(
                x=[low, high], y=[low, high], mode='lines',
                line=dict(color='black', dash='dash', width=1),
                hoverinfo='skip', showlegend=False,
            ))
        for flagged, name, color in ((False, 'Consistent', CLASS_COLORS[0]), (True, 'Flagged', 'red')):
            points = shown[shown['Flagged'] == flagged]
            fig.add_trace(go.Scatter(
                x=points['PredictedRt'], y=points['BaseRt'],
                mode='markers', name=name,
                marker=dict(size=MARKER_SIZE, color=color, line=MARKER_LINE),
                customdata=points[['Group', 'Deviation', 'Score']].to_numpy(),
                text=points['LipidMolec'],
                hovertemplate=(
                    '<b>Species</b>: %{text} (%{customdata[0]})<br>'
                    '<b>Observed</b>: %{y:.2f} min<br>'
                    '<b>Predicted</b>: %{x:.2f} min<br>'
                    '<b>Deviation</b>: %{customdata[1]:+.2f} min '
                    '(%{customdata[2]:+.1f} SD)<extra></extra>'
                ),
            ))

        fig.update_layout(
            title=dict(text=group or 'All classes', font=dict(size=24, color='black')),
            xaxis_title=dict(text='Predicted Retention Time (mins)', font=dict(size=18, color='black')),
            yaxis_title=dict(text='Observed Retention Time (mins)', font=dict(size=18, color='black')),
            xaxis=dict(tickfont=dict(size=14, color='black')),
            yaxis=dict(tickfont=dict(size=14, color='black')),
            **BASE_LAYOUT,
            legend=dict(font=dict(size=12, color='black')),
            margin=dict(t=50, r=50, b=50, l=50),
        )
        frame_axes(fig)
        return fig


def _render_single_plot(
    retention_df: pd.DataFrame, lipid_class: str, flagged: Dict[str, float],
) -> go.Figure:
    """Create a single retention time scatter plot, flagged species in red."""
    fig = go.Figure()

    is_flagged = retention_df['Species'].isin(flagged)
    consistent = retention_df[~is_flagged]
    fig.add_trace(go.Scatter(
        x=consistent['Mass'], y=consistent['Retention'],
        mode='markers', name='Consistent',
        marker=dict(size=MARKER_SIZE, color=CLASS_COLORS[0], line=MARKER_LINE),
        text=consistent['Species'],
        hovertemplate=(
            '<b>Mass</b>: %{x:.4f}<br>'
            '<b>Retention time</b>: %{y:.2f}<br>'
            '<b>Species</b>: %{text}<extra></extra>'
        ),
    ))
    off = retention_df[is_flagged]
    if not off.empty:
        fig.add_trace(go.Scatter(
            x=off['Mass'], y=off['Retention'],
            mode='markers', name='Flagged',
            marker=dict(size=MARKER_SIZE, color='red', line=MARKER_LINE),
            text=off['Species'],
            customdata=off['Species'].map(flagged).to_numpy(),
            hovertemplate=(
                '<b>Mass</b>: %{x:.4f}<br>'
                '<b>Retention time</b>: %{y:.2f}<br>'
                '<b>Species</b>: %{text}<br>'
                '<b>Off its class trend by</b>: %{customdata:+.2f} min<extra></extra>'
            ),
        ))

    fig.update_layout(
        title=dict(text=lipid_class, font=dict(size=24, color='black')),
        xaxis_title=dict(text='Calculated Mass', font=dict(size=18, color='black')),
        yaxis_title=dict(text='Retention Time (mins)', font=dict(size=18, color='black')),
        xaxis=dict(tickfont=dict(size=14, color='black')),
        yaxis=dict(tickfont=dict(size=14, color='black')),
        **BASE_LAYOUT,
        margin=dict(t=50, r=50, b=50, l=50),
    )

    frame_axes(fig)

    return fig


def _render_multi_plot(retention_df: pd.DataFrame) -> go.Figure:
    """Create a multi-class retention time comparison plot."""
    fig = go.Figure()

    for lipid_class in retention_df['Class'].unique():
        class_df = retention_df[retention_df['Class'] == lipid_class]
        fig.add_trace(go.Scatter(
            x=class_df['Mass'], y=class_df['Retention'],
            mode='markers',
            marker=dict(
                size=MARKER_SIZE,
                color=class_df['Color'].iloc[0],
                line=MARKER_LINE,
            ),
            name=lipid_class,
            text=class_df['LipidMolec'],
            hovertemplate=(
                '<b>Mass</b>: %{x:.4f}<br>'
                '<b>Retention time</b>: %{y:.2f}<br>'
                '<b>Lipid Molecule</b>: %{text}<extra></extra>'
            ),
        ))

    fig.update_layout(
        title=dict(
            text='Retention Time vs. Mass - Comparison Mode',
            font=dict(size=24, color='black'),
        ),
        xaxis_title=dict(text='Calculated Mass', font=dict(size=18, color='black')),
        yaxis_title=dict(text='Retention Time (mins)', font=dict(size=18, color='black')),
        xaxis=dict(tickfont=dict(size=14, color='black')),
        yaxis=dict(tickfont=dict(size=14, color='black')),
        **BASE_LAYOUT,
        legend=dict(font=dict(size=12, color='black')),
        margin=dict(t=50, r=50, b=50, l=50),
    )

    frame_axes(fig)

    return fig


def _get_unique_colors(n_classes: int) -> List[str]:
    """Generate unique color hex codes from Plotly Express palette (cycles if needed)."""
    colors = itertools.cycle(CLASS_COLORS)
    return [next(colors) for _ in range(n_classes)]
