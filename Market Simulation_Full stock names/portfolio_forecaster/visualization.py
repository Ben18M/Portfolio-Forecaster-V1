"""Plotly visualization helpers for simulation results."""

from __future__ import annotations

import numpy as np
import pandas as pd

from portfolio_forecaster.simulation import max_drawdown_distribution


def simulated_paths_figure(paths: np.ndarray, max_paths: int = 100):
    """Create a line chart of simulated portfolio paths."""

    go = _go()
    fig = go.Figure()
    months = np.arange(paths.shape[1])
    sample_count = min(max_paths, paths.shape[0])
    for index in range(sample_count):
        fig.add_trace(
            go.Scatter(
                x=months,
                y=paths[index],
                mode="lines",
                line={"width": 1, "color": "rgba(53, 91, 125, 0.18)"},
                showlegend=False,
                hoverinfo="skip",
            )
        )
    fig.update_layout(
        title="Simulated Portfolio Paths",
        xaxis_title="Month",
        yaxis_title="Portfolio value",
    )
    return fig


def percentile_bands_figure(paths: np.ndarray):
    """Create a median path chart with percentile bands."""

    go = _go()
    months = np.arange(paths.shape[1])
    p5, p25, p50, p75, p95 = np.percentile(paths, [5, 25, 50, 75, 95], axis=0)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=months, y=p95, mode="lines", line={"width": 0}, showlegend=False))
    fig.add_trace(
        go.Scatter(
            x=months,
            y=p5,
            mode="lines",
            fill="tonexty",
            fillcolor="rgba(80, 145, 180, 0.18)",
            line={"width": 0},
            name="5th-95th percentile",
        )
    )
    fig.add_trace(go.Scatter(x=months, y=p75, mode="lines", line={"width": 0}, showlegend=False))
    fig.add_trace(
        go.Scatter(
            x=months,
            y=p25,
            mode="lines",
            fill="tonexty",
            fillcolor="rgba(80, 145, 180, 0.32)",
            line={"width": 0},
            name="25th-75th percentile",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=months,
            y=p50,
            mode="lines",
            line={"color": "#1f2937", "width": 3},
            name="Median",
        )
    )
    fig.update_layout(
        title="Median Path with Percentile Bands",
        xaxis_title="Month",
        yaxis_title="Portfolio value",
    )
    return fig


def final_value_histogram(final_values: np.ndarray):
    """Create a histogram of simulated final values."""

    go = _go()
    fig = go.Figure(
        data=[
            go.Histogram(
                x=final_values,
                nbinsx=50,
                marker={"color": "#2f6690"},
            )
        ]
    )
    fig.update_layout(title="Final Value Distribution", xaxis_title="Final value", yaxis_title="Count")
    return fig


def drawdown_chart(paths: np.ndarray, path_index: int | None = None):
    """Create a drawdown chart for the median or selected simulated path."""

    go = _go()
    if path_index is None:
        path_index = int(np.argsort(max_drawdown_distribution(paths))[len(paths) // 2])
    path = paths[path_index]
    drawdown = path / np.maximum.accumulate(path) - 1
    fig = go.Figure(
        data=[
            go.Scatter(
                x=np.arange(len(path)),
                y=drawdown,
                mode="lines",
                fill="tozeroy",
                line={"color": "#a23e48"},
                name="Drawdown",
            )
        ]
    )
    fig.update_layout(title="Drawdown", xaxis_title="Month", yaxis_title="Drawdown")
    return fig


def correlation_heatmap(correlation_matrix: pd.DataFrame):
    """Create an asset correlation heatmap."""

    go = _go()
    fig = go.Figure(
        data=[
            go.Heatmap(
                z=correlation_matrix.values,
                x=correlation_matrix.columns,
                y=correlation_matrix.index,
                zmin=-1,
                zmax=1,
                colorscale="RdBu",
            )
        ]
    )
    fig.update_layout(title="Asset Correlation Matrix")
    return fig


def nominal_vs_real_figure(nominal_paths: np.ndarray, real_paths: np.ndarray):
    """Create a chart comparing median nominal and real portfolio value."""

    go = _go()
    months = np.arange(nominal_paths.shape[1])
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=months,
            y=np.median(nominal_paths, axis=0),
            mode="lines",
            line={"color": "#1f2937", "width": 3},
            name="Nominal median",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=months,
            y=np.median(real_paths, axis=0),
            mode="lines",
            line={"color": "#b08968", "width": 3},
            name="Real median",
        )
    )
    fig.update_layout(
        title="Nominal vs Real Portfolio Value",
        xaxis_title="Month",
        yaxis_title="Portfolio value",
    )
    return fig


def _go():
    try:
        import plotly.graph_objects as go
    except ImportError as exc:
        raise RuntimeError(
            "plotly is required for visualizations. Install dependencies with "
            "`python -m pip install -r requirements.txt`."
        ) from exc
    return go
