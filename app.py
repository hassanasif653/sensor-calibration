"""
app.py  --  M4/M5: Streamlit UI + integration
Run with:   streamlit run app.py
"""
import numpy as np
import pandas as pd
import streamlit as st

import data_input
import database
import errors
import plots
from interpolation import METHODS, newton_table

st.set_page_config(page_title="Sensor Calibration", layout="wide", initial_sidebar_state="collapsed")
database.init_db()

# ------------------------------------------------------------------- styling
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap');

    h1, h2, h3, h4, p, label, li, button, input, textarea {
        font-family: 'Manrope', -apple-system, 'Segoe UI', Roboto, sans-serif;
    }
    .block-container { max-width: 980px; padding-top: 1.6rem; padding-bottom: 4rem; }
    [data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] { display: none; }
    h3 { color: #14325C; font-weight: 700; letter-spacing: -0.01em; }
    [data-testid="stCaptionContainer"] { color: #5B6B7A; }

    /* header band */
    .hero {
        background: linear-gradient(120deg, #14325C 0%, #0E7C86 100%);
        color: #fff; border-radius: 18px; padding: 1.7rem 1.8rem 1.5rem 1.8rem;
        margin-bottom: 1.1rem; box-shadow: 0 8px 24px rgba(20, 50, 92, 0.18);
    }
    .hero-title { font-size: 2rem; font-weight: 800; letter-spacing: -0.02em; line-height: 1.15; }
    .hero-sub { margin-top: .4rem; font-size: 1rem; opacity: .9; max-width: 38rem; }
    .chips { margin-top: 1rem; display: flex; flex-wrap: wrap; gap: .45rem; }
    .chip {
        background: rgba(255,255,255,.14); border: 1px solid rgba(255,255,255,.28);
        border-radius: 999px; padding: .22rem .8rem; font-size: .82rem; font-weight: 600;
        display: inline-flex; align-items: center; gap: .45rem;
    }
    .dot { width: .6rem; height: .6rem; border-radius: 50%; display: inline-block; }

    /* white cards (containers created with a key starting "card") */
    [class*="st-key-card"] {
        background: #fff; border: 1px solid #DCE6F0; border-radius: 14px;
        padding: 1rem 1.1rem; box-shadow: 0 2px 8px rgba(20, 50, 92, 0.05);
    }
    [data-testid="stExpander"] { background: #fff; border-radius: 12px; border: 1px solid #DCE6F0; }

    /* pill tabs */
    [data-baseweb="tab-highlight"], [data-baseweb="tab-border"] { display: none; }
    div[role="tablist"] { gap: .4rem; flex-wrap: wrap; }
    button[role="tab"] {
        background: #fff; border: 1px solid #D3E0EC; border-radius: 999px;
        padding: .4rem 1.05rem; font-weight: 600; color: #35506F;
    }
    button[role="tab"][aria-selected="true"] { background: #0E7C86; border-color: #0E7C86; }
    button[role="tab"][aria-selected="true"] * { color: #fff !important; }

    /* buttons */
    .stButton > button, [data-testid="stDownloadButton"] > button { border-radius: 10px; font-weight: 700; }
    [data-testid="stDownloadButton"] > button { border: 1.5px solid #0E7C86; color: #0E7C86; background: #fff; }
    .stButton > button[kind="primary"] { background: linear-gradient(120deg, #14325C, #0E7C86); border: 0; color: #fff; }

    /* result cards */
    .cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: .8rem; margin: .4rem 0 .6rem 0; }
    .rcard {
        background: #fff; border: 1px solid #DCE6F0; border-radius: 14px;
        padding: .9rem 1rem; box-shadow: 0 2px 8px rgba(20, 50, 92, 0.05);
    }
    .rname { display: flex; align-items: center; gap: .5rem; font-weight: 700; color: #35506F; font-size: .92rem; }
    .rval { font-size: 1.85rem; font-weight: 800; color: #14233A; margin-top: .3rem; font-variant-numeric: tabular-nums; }
    .rsub { font-size: .85rem; color: #5B6B7A; margin-top: .15rem; }

    /* best-method banner */
    .best {
        background: #E5F6EF; border: 1px solid #B7E4D1; border-left: 6px solid #1FA67A;
        border-radius: 12px; padding: .8rem 1rem; margin: .6rem 0; color: #0E4D38;
    }
    .best b { font-size: 1.1rem; }
    .badge { background: #1FA67A; color: #fff; border-radius: 999px; padding: .12rem .65rem;
             font-size: .78rem; font-weight: 700; margin-right: .5rem; }

    @media (max-width: 640px) {
        .block-container { padding: 1rem .8rem 3rem .8rem; }
        .hero { padding: 1.2rem 1.1rem 1.1rem 1.1rem; border-radius: 14px; }
        .hero-title { font-size: 1.45rem; }
        .hero-sub { font-size: .92rem; }
        button[role="tab"] { padding: .35rem .8rem; font-size: .9rem; }
        .rval { font-size: 1.6rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

DEFAULT_DATA = pd.DataFrame({
    data_input.REF_COL: [0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
    data_input.READ_COL: [0.4, 10.9, 20.1, 31.2, 39.5, 51.3, 60.2],
})

NUM = st.column_config.NumberColumn

# ------------------------------------------------------------ session state
ss = st.session_state
ss.setdefault("df", DEFAULT_DATA.copy())
ss.setdefault("dataset_id", None)
ss.setdefault("name", "My sensor")
ss.setdefault("sensor_type", "Temperature")
_chart_counter = [0]


def show_chart(fig):
    _chart_counter[0] += 1
    with st.container(key=f"card_chart_{_chart_counter[0]}"):
        st.plotly_chart(fig, width="stretch", theme=None, config=plots.CHART_CONFIG)


def result_cards(items):
    """items: list of (method name, value, extra text). Rendered as coloured cards."""
    html = '<div class="cards">'
    for name, value, extra in items:
        color = plots.METHOD_COLORS.get(name, "#0E7C86")
        sub = f'<div class="rsub">{extra}</div>' if extra else ""
        html += (f'<div class="rcard" style="border-top:5px solid {color}">'
                 f'<div class="rname"><span class="dot" style="background:{color}"></span>{name}</div>'
                 f'<div class="rval">{value:.4f}</div>{sub}</div>')
    st.markdown(html + "</div>", unsafe_allow_html=True)


# -------------------------------------------------------------------- header
chips = "".join(
    f'<span class="chip"><span class="dot" style="background:{c}"></span>{m}</span>'
    for m, c in plots.METHOD_COLORS.items()
)
st.markdown(
    '<div class="hero"><div class="hero-title">Sensor Calibration</div>'
    '<div class="hero-sub">Turn calibration measurements into an interpolation model, '
    'estimate unknown readings and see which method is most accurate.</div>'
    f'<div class="chips">{chips}</div></div>',
    unsafe_allow_html=True,
)

with st.container(key="card_settings"):
    s1, s2 = st.columns(2)
    direction = s1.radio(
        "Estimate",
        ["Sensor reading from a reference value", "Corrected value from a raw reading"],
    )
    inverse = direction.startswith("Corrected")
    chosen = s2.multiselect("Methods", list(METHODS), default=list(METHODS))
    methods = {m: METHODS[m] for m in chosen}

x_label = "Raw sensor reading" if inverse else "Reference value"
y_label = "Reference (true) value" if inverse else "Sensor reading"


def get_xy():
    """Cleaned, sorted arrays for the current settings, or None."""
    try:
        x, y, warns = data_input.prepare(ss.df, inverse=inverse)
        return x, y, warns
    except ValueError as exc:
        st.error(f"{exc} Add more points in the Data tab.")
        return None


st.write("")
tabs = st.tabs(["Data", "Estimate", "Errors", "Graphs", "Runge", "Saved"])

# ------------------------------------------------------------------ Data
with tabs[0]:
    st.subheader("Calibration data")
    with st.container(key="card_data"):
        c1, c2 = st.columns(2)
        ss.name = c1.text_input("Dataset name", ss.name)
        ss.sensor_type = c2.text_input("Sensor type", ss.sensor_type)

        mode = st.radio("Input method", ["Manual entry", "CSV upload"], horizontal=True)
        if mode == "CSV upload":
            up = st.file_uploader("CSV file: first column reference value, second column sensor reading",
                                  type="csv")
            if up is not None:
                try:
                    ss.df = data_input.load_csv(up)
                    ss.dataset_id = None
                    st.success(f"Loaded {len(ss.df)} rows.")
                except Exception as exc:
                    st.error(f"Could not read the CSV: {exc}")
        st.caption("Tap a cell to edit it. Use the empty last row to add a point.")
        edited = st.data_editor(ss.df, num_rows="dynamic", width="stretch", key="editor")
        if not edited.equals(ss.df):
            ss.df = edited
            ss.dataset_id = None

        res = get_xy()
        if res:
            x, y, warns = res
            for w in warns:
                st.warning(w)
            st.success(f"{len(x)} valid points ready (range {x[0]:g} to {x[-1]:g}).")

# -------------------------------------------------------------- Estimate
with tabs[1]:
    st.subheader("Estimate a value")
    res = get_xy()
    if res and methods:
        x, y, _ = res
        with st.container(key="card_query"):
            q = st.number_input(f"{x_label} to estimate for", value=float((x[0] + x[-1]) / 2),
                                min_value=float(x[0]), max_value=float(x[-1]), format="%.4f")
            known = st.checkbox("I know the true value (show the error)")
            true_val = st.number_input("True value", value=0.0, format="%.4f") if known else None

        items, estimates = [], {}
        for name, fn in methods.items():
            est = float(fn(x, y, q))
            estimates[name] = est
            extra = ""
            if known:
                ae = float(errors.absolute_error(true_val, est))
                re_ = errors.relative_error_percent(np.array([true_val]), np.array([est]))[0]
                extra = f"Error {ae:.4f}" + ("" if np.isnan(re_) else f" ({re_:.3f}%)")
            items.append((name, est, extra))
        result_cards(items)

        if "Newton" in methods:
            with st.expander("Newton divided-difference table"):
                tbl = newton_table(x, y)
                cols = ["f[x]"] + [f"order {k}" for k in range(1, len(x))]
                df_t = pd.DataFrame(tbl, columns=cols)
                df_t.insert(0, "x", x)
                for k in range(1, len(x)):  # hide the unused lower triangle
                    df_t.loc[len(x) - k:, cols[k]] = np.nan
                st.dataframe(df_t, width="stretch", hide_index=True,
                             column_config={c: NUM(format="%.6g") for c in df_t.columns})

        if st.button("Save this session", type="primary"):
            if ss.dataset_id is None:
                pts = list(zip(*(data_input.prepare(ss.df, inverse=False)[:2])))
                ss.dataset_id = database.save_dataset(ss.name, ss.sensor_type, pts)
            for name, fn in methods.items():
                try:
                    m, _ = errors.method_metrics(fn, x, y)
                except Exception:
                    m = {"rmse": None, "mae": None, "max_error": None}
                database.save_model_run(ss.dataset_id, name, m["rmse"], m["mae"],
                                        m["max_error"], [(q, estimates[name])])
            st.success(f"Saved as dataset {ss.dataset_id}. Open the Saved tab to review it.")
    elif not methods:
        st.info("Select at least one method above.")

# ---------------------------------------------------------------- Errors
with tabs[2]:
    st.subheader("Error analysis")
    st.caption("Leave-one-out cross-validation: each inner point is removed and predicted from the others. "
               "Lower RMSE means a more trustworthy method for this sensor.")
    res = get_xy()
    if res and methods:
        x, y, _ = res
        ranking, cv_tables = errors.compare_methods(methods, x, y)
        if not ranking.empty and not np.isnan(ranking.loc[0, "RMSE"]):
            st.markdown(
                f'<div class="best"><span class="badge">Best</span><b>{ranking.loc[0, "Method"]}</b>'
                f' &nbsp;lowest RMSE: {ranking.loc[0, "RMSE"]:.5f}</div>',
                unsafe_allow_html=True,
            )
        with st.container(key="card_ranking"):
            st.dataframe(
                ranking, width="stretch", hide_index=True,
                column_config={"RMSE": NUM(format="%.5f"), "MAE": NUM(format="%.5f"),
                               "Max Error": NUM(format="%.5f")},
            )
            st.download_button("Download ranking (CSV)", ranking.to_csv(index=False),
                               "method_ranking.csv", "text/csv")
        if cv_tables:
            show_chart(plots.error_figure(cv_tables))
            show_chart(plots.residual_figure(cv_tables))
        for name, cv in cv_tables.items():
            with st.expander(f"{name}: errors per point"):
                st.dataframe(cv, width="stretch", hide_index=True)

# ---------------------------------------------------------------- Graphs
with tabs[3]:
    st.subheader("Graphs and export")
    res = get_xy()
    if res and methods:
        x, y, _ = res
        show_chart(plots.curves_figure(x, y, methods, x_label=x_label, y_label=y_label))
        st.caption("Lagrange and Newton build the same polynomial, so Newton is drawn dashed on top of it.")
        with st.container(key="card_table"):
            n = st.slider("Rows in the calibrated table", 5, 200, 21)
            grid = np.linspace(x[0], x[-1], n)
            table = pd.DataFrame({x_label: grid})
            for name, fn in methods.items():
                table[name] = fn(x, y, grid)
            st.dataframe(table, width="stretch", hide_index=True,
                         column_config={c: NUM(format="%.4f") for c in table.columns})
            st.download_button("Download calibrated table (CSV)", table.to_csv(index=False),
                               "calibrated_table.csv", "text/csv")

# ----------------------------------------------------------------- Runge
with tabs[4]:
    st.subheader("Runge phenomenon")
    st.write("With equally spaced nodes, a high-degree polynomial (Lagrange or Newton) swings wildly "
             "near the ends of the interval. A cubic spline stays smooth, which is why it is often "
             "the safer choice for calibration.")
    with st.container(key="card_runge"):
        n_nodes = st.slider("Number of equally spaced nodes", 5, 25, 11)
    show_chart(plots.runge_figure(n_nodes))

# ----------------------------------------------------------------- Saved
with tabs[5]:
    st.subheader("Saved sessions")
    datasets = database.list_datasets()
    if not datasets:
        st.info("Nothing saved yet. Use Save this session in the Estimate tab.")
    else:
        with st.container(key="card_saved"):
            st.dataframe(pd.DataFrame(datasets), width="stretch", hide_index=True)
            ids = [d["dataset_id"] for d in datasets]
            sel = st.selectbox("Open dataset", ids)
            pts = pd.DataFrame(database.get_points(sel))
            st.markdown("**Calibration points**")
            st.dataframe(pts, width="stretch", hide_index=True)
            runs = database.get_runs(sel)
            if runs:
                st.markdown("**Model runs**")
                st.dataframe(pd.DataFrame(runs), width="stretch", hide_index=True)
                run_id = st.selectbox("Show estimations of run", [r["run_id"] for r in runs])
                st.dataframe(pd.DataFrame(database.get_estimations(run_id)),
                             width="stretch", hide_index=True)
            b1, b2 = st.columns(2)
            if b1.button("Load into editor", width="stretch"):
                ss.df = pts.rename(columns={"reference_value": data_input.REF_COL,
                                            "sensor_reading": data_input.READ_COL})
                ss.dataset_id = sel
                st.rerun()
            if b2.button("Delete dataset", width="stretch"):
                database.delete_dataset(sel)
                st.rerun()