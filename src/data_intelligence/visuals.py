"""Plotly figures used by the dashboard."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def missing_bar(missing: pd.DataFrame) -> go.Figure:
    fig = px.bar(missing, x="column", y="missing_pct", title="Missing values (%) by column",
                 labels={"missing_pct": "Missing %"})
    fig.update_layout(yaxis_range=[0, 100])
    return fig


def correlation_heatmap(corr: pd.DataFrame) -> go.Figure:
    fig = px.imshow(corr, text_auto=".2f", zmin=-1, zmax=1, color_continuous_scale="RdBu_r",
                    title="Correlation matrix (association, not causation)", aspect="auto")
    return fig


def histogram(df: pd.DataFrame, column: str) -> go.Figure:
    return px.histogram(df, x=column, nbins=40, marginal="box", title=f"Distribution of {column}")


def category_bar(df: pd.DataFrame, column: str, top: int = 20) -> go.Figure:
    counts = df[column].astype("string").fillna("<missing>").value_counts().head(top).reset_index()
    counts.columns = [column, "count"]
    return px.bar(counts, x=column, y="count", title=f"Top {top} values of {column}")


def outlier_box(df: pd.DataFrame, column: str) -> go.Figure:
    return px.box(df, y=column, points="outliers", title=f"Box plot of {column}")
