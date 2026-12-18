"""
plots.py  --  Visualization (Plotly figures used by the Streamlit app)
Clean, light styling; every method keeps the same colour in every chart.
Charts have zoom/pan switched off so that on a phone the page still scrolls
when you swipe over a graph.
"""
import numpy as np
import plotly.graph_objects as go

from interpolation import lagrange, cubic_spline

TEXT = "#14233A"
GRID = "#E7EEF6"
FONT = "-apple-system, 'Segoe UI', Roboto, 'Source Sans Pro', sans-serif"

METHOD_COLORS = {
    "Lagrange": "#1D6FD8",
    "Newton": "#F08A24",
    "Linear Piecewise": "#1FA67A",
    "Cubic Spline": "#8E4FD0",
}
# Lagrange and Newton give the exact same polynomial, so Newton is dashed to stay visible.
METHOD_DASH = {"Newton": "dash"}

CHART_CONFIG = {"displayModeBar": False, "responsive": True}


def _style(fig, title, height, x_title, y_title):
    fig.update_layout(
        template="plotly_white",
        title=dict(text=title, font=dict(size=15), x=0, xanchor="left"),
        height=height,
        margin=dict(l=8, r=8, t=48, b=8),
        font=dict(family=FONT, size=13, color=TEXT),
        legend=dict(orientation="h", y=-0.25, x=0, font=dict(size=12)),
        hovermode="x unified",
        dragmode=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    fig.update_xaxes(title_text=x_title, gridcolor=GRID, zeroline=False, fixedrange=True, automargin=True)
    fig.update_yaxes(title_text=y_title, gridcolor=GRID, zeroline=False, fixedrange=True, automargin=True)
    return fig


def _line(name):
    return dict(color=METHOD_COLORS.get(name, "#888"), width=2.2, dash=METHOD_DASH.get(name, "solid"))


def curves_figure(x, y, methods, x_label="Reference value", y_label="Sensor reading", n_grid=400):
    """Calibration points + the curve of every selected method (overlay)."""
    grid = np.linspace(x[0], x[-1], n_grid)
    fig = go.Figure()
    for name, fn in methods.items():
        try:
            fig.add_trace(go.Scatter(x=grid, y=fn(x, y, grid), mode="lines", name=name, line=_line(name)))
        except Exception:
            pass
    fig.add_trace(go.Scatter(x=x, y=y, mode="markers", name="Calibration points",
                             marker=dict(size=9, color=TEXT, line=dict(width=1.5, color="white"))))
    return _style(fig, "Calibration data and fitted curves", 420, x_label, y_label)


def error_figure(cv_tables):
    """Leave-one-out absolute error at each left-out point, per method."""
    fig = go.Figure()
    for name, cv in cv_tables.items():
        fig.add_trace(go.Scatter(x=cv["x"], y=cv["abs_error"], mode="lines+markers",
                                 name=name, line=_line(name), marker=dict(size=7)))
    return _style(fig, "Leave-one-out absolute error", 360, "Left-out x value", "Absolute error")


def residual_figure(cv_tables):
    """Signed residuals (actual - predicted) from leave-one-out."""
    fig = go.Figure()
    for name, cv in cv_tables.items():
        fig.add_trace(go.Bar(x=cv["x"], y=cv["actual"] - cv["predicted"], name=name,
                             marker_color=METHOD_COLORS.get(name, "#888")))
    fig.add_hline(y=0, line_color="#9AA5B1", line_width=1)
    fig.update_layout(barmode="group")
    return _style(fig, "Residuals (actual - predicted)", 360, "Left-out x value", "Residual")


def runge_figure(n_nodes):
    """Runge phenomenon on f(x) = 1/(1+25x^2) with equally spaced nodes."""
    f = lambda t: 1.0 / (1.0 + 25.0 * t ** 2)
    xn = np.linspace(-1, 1, n_nodes)
    yn = f(xn)
    grid = np.linspace(-1, 1, 500)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=grid, y=f(grid), name="True function",
                             line=dict(color="#6B7785", width=1.8, dash="dot")))
    fig.add_trace(go.Scatter(x=grid, y=lagrange(xn, yn, grid), name=f"Lagrange (degree {n_nodes - 1})",
                             line=_line("Lagrange")))
    fig.add_trace(go.Scatter(x=grid, y=cubic_spline(xn, yn, grid), name="Cubic Spline",
                             line=_line("Cubic Spline")))
    fig.add_trace(go.Scatter(x=xn, y=yn, mode="markers", name="Nodes",
                             marker=dict(size=8, color=TEXT, line=dict(width=1.5, color="white"))))
    _style(fig, "f(x) = 1 / (1 + 25x²)", 420, "x", "f(x)")
    fig.update_yaxes(range=[-1, 2])
    return fig