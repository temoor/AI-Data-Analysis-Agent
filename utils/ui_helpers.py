"""Small helpers shared by the Streamlit result pages."""

import hashlib
import json

import numpy as np
import pandas as pd


def model_signature(*parts) -> str:
    """Stable fingerprint of a model specification + dataset."""
    def default(obj):
        if isinstance(obj, pd.DataFrame):
            return hashlib.sha256(
                pd.util.hash_pandas_object(obj, index=True).values.tobytes()
            ).hexdigest()
        if isinstance(obj, (set, tuple)):
            return list(obj)
        return str(obj)

    text = json.dumps(parts, default=default, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()


def r2_label(value) -> str:
    if pd.isna(value):
        return "Not available"
    if value >= 0.75:
        return "Substantial"
    if value >= 0.50:
        return "Moderate"
    if value >= 0.25:
        return "Weak"
    return "Very weak"


def f2_label(value) -> str:
    if pd.isna(value):
        return "Not available"
    if value >= 0.35:
        return "Large"
    if value >= 0.15:
        return "Medium"
    if value >= 0.02:
        return "Small"
    return "No effect"


def q2_label(value) -> str:
    if pd.isna(value):
        return "Not available"
    if value > 0.50:
        return "Large predictive relevance"
    if value > 0.25:
        return "Medium predictive relevance"
    if value > 0:
        return "Small predictive relevance"
    return "No predictive relevance"


def decision(p_value, alpha: float = 0.05) -> str:
    if pd.isna(p_value):
        return "Not available"
    return "Supported" if p_value < alpha else "Not supported"


def round_frame(df: pd.DataFrame, digits: int = 4) -> pd.DataFrame:
    out = df.copy()
    for column in out.columns:
        if pd.api.types.is_float_dtype(out[column]):
            out[column] = out[column].round(digits)
    return out


def mediation_type(indirect_p, direct_p, indirect, direct, alpha: float = 0.05) -> str:
    """Zhao, Lynch & Chen (2010) / Hair et al. (2022) typology."""
    indirect_sig = not pd.isna(indirect_p) and indirect_p < alpha
    direct_sig = not pd.isna(direct_p) and direct_p < alpha
    if indirect_sig and direct_sig:
        if np.sign(indirect) == np.sign(direct):
            return "Complementary partial mediation"
        return "Competitive partial mediation"
    if indirect_sig:
        return "Indirect-only (full) mediation"
    if direct_sig:
        return "Direct-only (no mediation)"
    return "No effect (no mediation)"


def structural_figure(pairs, betas: dict, r2: dict, p_values: dict | None = None,
                      hoc_names=(), title: str = "Structural Model Results"):
    """
    Layered path diagram: constructs are placed in columns by causal
    order so arrows never pass through other constructs' columns.
    """
    import plotly.graph_objects as go

    nodes = list(dict.fromkeys(c for pair in pairs for c in pair))
    level = {n: 0 for n in nodes}
    for _ in range(len(nodes)):
        changed = False
        for a, b in pairs:
            if level[b] < level[a] + 1:
                level[b] = level[a] + 1
                changed = True
        if not changed:
            break
    columns: dict = {}
    for n in nodes:
        columns.setdefault(level[n], []).append(n)
    n_levels = max(columns) + 1 if columns else 1
    pos = {}
    for lv, members in columns.items():
        x = 0.1 + 0.8 * (lv / (n_levels - 1) if n_levels > 1 else 0.5)
        for i, n in enumerate(members):
            y = 0.5 if len(members) == 1 else 0.9 - 0.8 * i / (len(members) - 1)
            pos[n] = (x, y)

    fig = go.Figure()
    for a, b in pairs:
        beta = betas.get((a, b), np.nan)
        label = "β = NA" if pd.isna(beta) else f"β = {beta:.3f}"
        if p_values is not None:
            p = p_values.get((a, b), np.nan)
            if not pd.isna(p):
                stars = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else " (ns)"
                label += stars
        (x1, y1), (x2, y2) = pos[a], pos[b]
        fig.add_annotation(x=x2, y=y2, ax=x1, ay=y1, xref="x", yref="y", axref="x", ayref="y",
                           showarrow=True, arrowhead=2, arrowwidth=2, standoff=38, startstandoff=38,
                           arrowcolor="#555")
        fig.add_annotation(x=(x1 + x2) / 2, y=(y1 + y2) / 2, text=label, showarrow=False,
                           bgcolor="white", font=dict(size=12))
    text = []
    for n in nodes:
        extra = "<br>Higher-Order" if n in hoc_names else ""
        if n in r2:
            extra += f"<br>R² = {r2[n]:.3f}"
        text.append(f"<b>{n}</b>{extra}")
    fig.add_trace(go.Scatter(
        x=[pos[n][0] for n in nodes], y=[pos[n][1] for n in nodes], mode="markers+text",
        marker=dict(size=[95 if n in hoc_names else 80 for n in nodes], color="#dbe9f6",
                    line=dict(width=2, color="#2b6cb0")),
        text=text, textposition="middle center", hoverinfo="text", showlegend=False))
    fig.update_layout(title={"text": title, "x": 0.5}, height=600, margin=dict(l=30, r=30, t=70, b=30),
                      xaxis=dict(visible=False, range=[0, 1]), yaxis=dict(visible=False, range=[0, 1]),
                      plot_bgcolor="white", paper_bgcolor="white")
    if p_values is not None:
        fig.add_annotation(x=0.5, y=0.0, showarrow=False, font=dict(size=11),
                           text="* p < .05  ** p < .01  *** p < .001  (bootstrap)")
    return fig
