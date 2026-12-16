"""SteamHorizon — Streamlit dashboard (Chapter 3 implementation)."""
import hashlib
import re
import warnings

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import core
import forecast
import panel
import sustain
import clusters
import validate
import lifttest
import windows
from glossary import render_glossary

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
st.set_page_config(page_title="SteamHorizon", page_icon="🎮", layout="wide")

PALETTE = ["#2f6fdb", "#e8833a", "#2a9d8f", "#8e5bd9", "#d1495b", "#6b7280"]
HORIZON_LABELS = {"H1": "H1 (Month 1)", "H2": "H2 (Months 1-2)", "H3": "H3 (Months 1-3)"}


# ------------------------------------------------------------------ helpers
def df_key(df: pd.DataFrame) -> str:
    """Stable cache key that changes when any cell or column changes."""
    hashed = pd.util.hash_pandas_object(df, index=True).to_numpy().tobytes()
    schema = "|".join(map(str, df.columns)).encode("utf-8")
    return hashlib.sha256(schema + hashed).hexdigest()


@st.cache_data(max_entries=2, show_spinner="Reading each game's full monthly history...")
def get_panel(upload_id: str, _raw: pd.DataFrame):
    return panel.build_panel(_raw)


@st.cache_data(
    max_entries=3,
    show_spinner="Fitting the patch and sale event models (about 30 seconds)...",
)
def get_panel_results(upload_id: str, min_prev: float, lags: int, _raw: pd.DataFrame):
    pn = get_panel(upload_id, _raw)
    return panel.run_all(_raw, min_prev_ccu=float(min_prev), lags=int(lags), panel=pn)


@st.cache_resource(max_entries=2, show_spinner="Training the 3-month forecaster (about 20 seconds)...")
def get_forecaster(upload_id: str, _raw: pd.DataFrame):
    return forecast.Forecaster.fit(get_panel(upload_id, _raw))


@st.cache_resource(max_entries=2, show_spinner="Fitting the long-term model and backtesting on real multi-year histories (about 30 seconds)...")
def get_sustain(upload_id: str, _raw: pd.DataFrame):
    return sustain.Sustain.fit(_raw, get_panel(upload_id, _raw))


@st.cache_data(max_entries=2, show_spinner="Grouping games into clusters...")
def get_clusters(upload_id: str, _raw: pd.DataFrame):
    return clusters.build(get_panel(upload_id, _raw), _raw)


@st.cache_data(max_entries=2, show_spinner="Running reliability checks (about 1 minute)...")
def get_validation(upload_id: str, _raw: pd.DataFrame):
    return validate.run(get_panel(upload_id, _raw))


@st.cache_data(max_entries=2, show_spinner="Testing patching over 3, 6 and 12-month windows against similar games (about 30 seconds)...")
def get_windows(upload_id: str, _raw: pd.DataFrame):
    return windows.run(get_panel(upload_id, _raw))


@st.cache_data(max_entries=2, show_spinner="Testing sales against similar real games (about 20 seconds)...")
def get_sale(upload_id: str, _raw: pd.DataFrame):
    return lifttest.run_sale(get_panel(upload_id, _raw), _raw)


def esc(text: str) -> str:
    """Stop Streamlit from reading pairs of $ signs as math or breaking HTML blocks."""
    cleaned = re.sub(r"\n{2,}", "\n", str(text))
    return cleaned.replace("$", "&#36;")


def card(c: dict):
    col = c["color"]
    steps = "".join(
        f"<li style='margin-bottom:4px'><b>{esc(w)}:</b> {esc(t)}</li>"
        for w, t in c.get("steps", [])
    )
    track = "".join(
        f"<li style='margin-bottom:2px'>{esc(t)}</li>"
        for t in c.get("track", [])
    )
    label = "font-weight:700;margin-top:12px;font-size:0.9rem;text-transform:uppercase;letter-spacing:0.03em"
    html = (
        f"<div style='border-left:6px solid {col};background:{col}14;padding:16px 20px;border-radius:6px;"
        f"margin-bottom:12px'>"
        f"<div style='display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap'>"
        f"<div style='font-weight:700;color:{col};font-size:1.15rem'>{esc(c['title'])}</div>"
        f"<div style='background:{col};color:white;padding:2px 10px;border-radius:12px;font-size:0.8rem'>"
        f"Priority: {esc(c['priority'])}</div></div>"
        f"<div style='margin-top:8px;font-weight:600'>{esc(c['headline'])}</div>"
        f"<div style='margin-top:6px;opacity:0.85'>{esc(c['why'])}</div>"
        f"<div style='{label}'>What to do</div><ol style='margin:4px 0 0 0;padding-left:22px'>{steps}</ol>"
        f"<div style='{label}'>What to track</div><ul style='margin:4px 0 0 0;padding-left:22px'>{track}</ul>"
        f"<div style='{label}'>Goal</div><div>{esc(c['goal'])}</div></div>"
    )
    st.markdown(html, unsafe_allow_html=True)


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.title("🎮 SteamHorizon")
    st.caption("Steam indie games: baseline decay by game type, patch and sale lifts over time, and a sustain planner.")
    seed = st.number_input(
        "Random seed", 0, 9999, 42, 1,
        help="Keeps the randomness fixed so you get the same results every run.",
    )
    st.divider()
    st.caption("Data scraping is out of scope: upload your pre-cleaned `steam_indie_dataset.csv` with `ccu_history`, `patch_dates`, and `price_history`.")

# ------------------------------------------------------------------ state
st.session_state.setdefault("df", None)
st.session_state.setdefault("source", None)
st.session_state.setdefault("upload_id", None)
st.session_state.setdefault("raw", None)
st.session_state.setdefault("messages", [])

(tab1, tabC, tab5, tabV, tab7, tab6) = st.tabs([
    "1 · Data",
    "2 · Launch & Baseline Clusters",
    "3 · Patch & Sale Impact",
    "4 · How accurate are the effects?",
    "5 · Long-term Sustain Planner",
    "6 · 3-Month Scenario Planner",
])

# ================================================================== TAB 1
with tab1:
    st.subheader("Data Ingestion & Stratification Explorer")
    c1, c2 = st.columns([2, 1], vertical_alignment="center")
    with c1:
        up = st.file_uploader("Upload pre-cleaned `steam_indie_dataset.csv`", type=["csv"])
        if up is not None:
            upload_signature = hashlib.sha256(up.getvalue()).hexdigest()
            if st.session_state.upload_id != upload_signature:
                try:
                    raw = pd.read_csv(up)
                    clean, msgs = core.validate_dataset(raw)
                    st.session_state.df = clean
                    st.session_state.raw = raw
                    st.session_state.source = f"Uploaded: {up.name}"
                    st.session_state.upload_id = upload_signature
                    st.session_state.messages = msgs
                except Exception as e:
                    st.error(f"Could not load the CSV: {e}")
                    st.session_state.df = None
                    st.session_state.raw = None
                    st.session_state.source = None
                    st.session_state.upload_id = None
                    st.session_state.messages = []
    with c2:
        if st.button("Generate 1,000-Game Synthetic Dataset", type="primary", width="stretch"):
            st.session_state.df = core.generate_synthetic(1000, int(seed))
            st.session_state.raw = None
            st.session_state.source = "Synthetic dummy data"
            st.session_state.upload_id = None
            st.session_state.messages = []
        with st.expander("Expected CSV columns"):
            st.code(", ".join(core.REQUIRED_COLS), language=None)
            st.caption(
                "`ccu_history`: e.g. `500;320;240;190;160;145` (Months 1–6 CCU)  \n"
                "`price_history`: e.g. `2024-01-12:14.99;2024-03-14:11.99;2024-03-21:14.99`  \n"
                "`patch_dates`: e.g. `2024-01-18;2024-02-04;2024-03-01` (leave blank if 0 patches)"
            )

    df = st.session_state.df
    for m in st.session_state.messages:
        (st.warning if m.startswith("Warning") else st.info)(m)

    if df is None:
        st.info("Upload your CSV or generate the synthetic dataset to begin.")
        render_glossary("data")
        for _tab, _key in ((tab5, "panel"), (tab6, "planner"), (tab7, "sustain")):
            with _tab:
                st.info("Load a dataset in Tab 1 first.")
                render_glossary(_key)
        st.stop()

    ref = core.Reference.fit(df)
    ccu_mat = core._extract_ccu_matrix(df, min_months=6)
    m1_vals = ccu_mat[:, 0]
    m6_vals = ccu_mat[:, 5]

    view = df.copy()
    view["tier"] = core.assign_tier(df, ref)
    view["tier_label"] = view["tier"].map({1: "High volume", 0: "Low volume"})
    st.caption(f"Source: **{st.session_state.source}**")

    k = st.columns(5)
    k[0].metric("Total games", f"{len(df):,}")
    k[1].metric("Genres", df["genre"].nunique())
    k[2].metric("High / Low volume", f"{int(view.tier.sum()):,} / {int((1 - view.tier).sum()):,}")
    k[3].metric("Median M1 CCU", f"{np.median(m1_vals):,.0f}")
    k[4].metric("Median M6 CCU", f"{np.median(m6_vals):,.0f}")

    left, right = st.columns([1, 1.4])
    with left:
        st.markdown("**10 stratified subsets (genre × tier)**")
        sub = (
            view.groupby(["genre", "tier_label"]).size().unstack(fill_value=0)
            .reindex(columns=["High volume", "Low volume"], fill_value=0)
        )
        sub["Genre median M1"] = [ref.m1_median.get(g, np.nan) for g in sub.index]
        st.dataframe(sub, width="stretch")
    with right:
        fig = px.histogram(
            view, x=np.log10(m1_vals + 1), color="genre", nbins=40,
            color_discrete_sequence=PALETTE, barmode="overlay", opacity=0.6,
            labels={"x": "log10(M1 CCU + 1)"}, title="Launch-month CCU is heavily right-skewed",
        )
        fig.update_layout(height=320, margin=dict(t=50, b=10))
        st.plotly_chart(fig, width="stretch")

    st.markdown("**Stratified data preview (single `ccu_history` column + derived patch & price features)**")
    prev = view.drop(columns=["tier_label"]).copy()
    prev["stagnancy_t*"] = core.stagnancy_horizon(df)
    tgt = core.survival_targets(df)
    if tgt is not None:
        prev["surv_T"], prev["surv_event"] = tgt["T"], tgt["event"]
    st.dataframe(prev.head(200), width="stretch", height=300)
    if st.session_state.source == "Synthetic dummy data":
        export_cols = [c for c in core.REQUIRED_COLS if c in df.columns]
        st.download_button(
            "Download synthetic CSV",
            df[export_cols].to_csv(index=False).encode(),
            "steam_indie_dataset_synthetic.csv",
            "text/csv",
        )
    render_glossary("data")


# ================================================================== TAB 5
HLAB = {0: "Same month", 1: "+1 month", 2: "+2 months", 3: "+3 months"}


def _effect_chart(eff: pd.DataFrame, event: str, color: str, title: str):
    e = eff[(eff.event == event) & (eff.group == "All games")].sort_values("horizon")
    x = [HLAB[h] for h in e.horizon]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=e.ci_high, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(
        x=x, y=e.ci_low, mode="lines", line=dict(width=0), fill="tonexty",
        fillcolor="rgba(47,111,219,0.18)" if color == PALETTE[0] else "rgba(232,131,58,0.18)",
        showlegend=False, hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=x, y=e.effect_pct, mode="lines+markers+text", line=dict(color=color, width=3),
        text=[f"{v:+.0f}%" for v in e.effect_pct], textposition="top center", showlegend=False,
    ))
    fig.add_hline(y=0, line_dash="dot", line_color="#9ca3af")
    fig.update_layout(title=title, height=330, margin=dict(t=50, b=10), yaxis_title="Change in players vs no event (%)")
    return fig


with tab5:
    st.subheader("Event Impact: what happens to players after a patch or a sale?")
    st.caption(
        "Short-term events are estimated on a game × month panel (every month of every game), "
        "so genre, price and other launch decisions are kept separate in the long-term section."
    )
    raw_up = st.session_state.raw
    if not panel.supports_panel(raw_up):
        st.info(
            "This tab needs the **raw scrape** with each game's full monthly history "
            "(`ccu_history` as the JSON list, plus dated `patch_dates` and `price_history`). "
            "Synthetic data and CSVs that only hold months 1-6 cannot be used here."
        )
    else:
        p1, p2 = st.columns(2)
        min_prev = p1.slider(
            "Ignore game-months where last month's players were below", 0, 500, 50, 10,
            help="Very small player counts are mostly noise. Raising this makes estimates more stable but covers fewer small games.",
        )
        lags = p2.slider("Months after the event to follow", 2, 4, 3, 1)
        try:
            R = get_panel_results(st.session_state.upload_id or "raw", float(min_prev), int(lags), raw_up)
        except Exception as e:
            st.error(f"Could not build the event model: {e}")
            R = None
        if R is not None and not R["main"].empty:
            pn, main = R["panel"], R["main"]
            HLAB = {h: ("Same month" if h == 0 else f"+{h} month" + ("s" if h > 1 else "")) for h in range(5)}
            k = st.columns(4)
            k[0].metric("Games in the model", f"{int(main.n_games.max()):,}")
            k[1].metric("Game-months used", f"{int(main.n_obs.max()):,}")
            k[2].metric("Months with a patch", f"{100 * pn['patch'].mean():.0f}%")
            k[3].metric("Months on sale (any day)", f"{100 * (pn['sale'] > 0).sum() / pn['sale'].notna().sum():.0f}%")

            # ---- 1. headline
            st.markdown("### 1 · Headline: the typical effect")
            a, b = st.columns(2)
            a.plotly_chart(_effect_chart(main, "patch", PALETTE[0], "After a patch / update"), width="stretch")
            b.plotly_chart(_effect_chart(main, "sale", PALETTE[1], "After a sale (full month on discount)"), width="stretch")
            tbl = main.copy()
            tbl["Event"] = tbl.event.map(panel.EVENT_LABELS)
            tbl["When"] = tbl.horizon.map(HLAB)
            tbl["Effect"] = tbl.effect_pct.map("{:+.1f}%".format)
            tbl["95% range"] = [f"{lo:+.1f}% to {hi:+.1f}%" for lo, hi in zip(tbl.ci_low, tbl.ci_high)]
            st.dataframe(tbl[["Event", "When", "Effect", "95% range", "n_games"]].rename(columns={"n_games": "Games"}),
                         hide_index=True, width="stretch")
            st.caption(
                "Read it as: players in that month compared with the same game if the event had not happened "
                "(normal ageing and Steam-wide seasonality are removed). A range that includes 0% means the "
                "effect cannot be told apart from noise."
            )

            # ---- 1b. patching habit over a window
            st.markdown("### 1b · Patching habit over a quarter or longer")
            try:
                WR_ = get_windows(st.session_state.upload_id or "raw", raw_up)
                WM_ = WR_["matched"]
                W100 = WM_[WM_["Compared with the closest"] == 100][["Window (months)", "Cases", "Predicted lift %", "Actual lift % (average)",
                                                                     "Actual lift % (typical, median)", "Actual 10th pct %", "Actual 90th pct %"]]
                st.dataframe(W100.round(1).rename(columns={"Actual lift % (average)": "Actual lift % (similar games, average)",
                                                           "Actual lift % (typical, median)": "Typical lift % (median)",
                                                           "Actual 10th pct %": "Low (10th pct) %", "Actual 90th pct %": "High (90th pct) %"}),
                             width="stretch", hide_index=True)
                st.caption(
                    "Games patching 2 or more times a month, over a 3, 6 or 12-month window, compared with the closest look-alike games that barely patched. "
                    "A single patch is mostly a bug fix, and nobody can react to one, so the habit over a window is what is measured. "
                    "Quote the typical (median) lift and the range; the average is pulled up by a few big windows. The full test is in Tab 4."
                )
            except Exception as e_:
                st.caption(f"Window breakdown unavailable: {e_}")

            st.markdown("### 2 · Does the effect differ?")
            s1, s2, s3 = st.columns(3)
            split = s1.selectbox("Split by", ["Genre", "Game size", "Life stage"])
            ev_sel = s2.selectbox("Event", ["patch", "sale"], format_func=lambda x: "Patch / update" if x == "patch" else "Sale")
            h_sel = s3.selectbox("When", list(range(0, lags + 1)), index=1, format_func=lambda h: HLAB[h])
            src = {"Genre": R["by_genre"], "Game size": R["by_size"], "Life stage": R["by_stage"]}[split]
            sel = src[(src.event == ev_sel) & (src.horizon == h_sel)].copy()
            if sel.empty:
                st.info("Not enough data to split this way.")
            else:
                fig = go.Figure(go.Bar(
                    x=sel.group, y=sel.effect_pct, marker_color=PALETTE[2],
                    error_y=dict(type="data", symmetric=False,
                                 array=sel.ci_high - sel.effect_pct, arrayminus=sel.effect_pct - sel.ci_low),
                    text=[f"{v:+.0f}%" for v in sel.effect_pct], textposition="outside",
                ))
                fig.update_layout(height=340, margin=dict(t=30, b=10), yaxis_title="Change in players (%)")
                st.plotly_chart(fig, width="stretch")
                st.caption("Bars with overlapping whiskers are not meaningfully different from each other.")

            # ---- 3. sale depth
            st.markdown("### 3 · Does a deeper discount work better?")
            dep = R["depth"]
            dsel = dep[dep.event.isin(panel.SALE_BINS) & dep.horizon.isin([0, 1, 2])].copy()
            if not dsel.empty:
                dsel["Discount"] = dsel.event.map(
                    {"sale_lt25": "Under 25%", "sale_25_49": "25-49%", "sale_50p": "50% or more"})
                dsel["When"] = dsel.horizon.map(HLAB)
                fig = px.bar(dsel, x="Discount", y="effect_pct", color="When", barmode="group",
                             color_discrete_sequence=PALETTE, text=dsel.effect_pct.map("{:+.0f}%".format),
                             category_orders={"Discount": ["Under 25%", "25-49%", "50% or more"]},
                             labels={"effect_pct": "Change in players (%)"})
                fig.update_layout(height=340, margin=dict(t=30, b=10))
                st.plotly_chart(fig, width="stretch")

            # ---- 4. what-if
            st.markdown("### 4 · What-if: plan an event")
            allfx = pd.concat([main, R["by_genre"], R["by_size"], R["by_stage"]], ignore_index=True)
            w1, w2, w3, w4 = st.columns(4)
            w_ev = w1.selectbox("Event", ["patch", "sale"], key="wi_ev",
                                format_func=lambda x: "Patch / update" if x == "patch" else "Sale")
            groups = sorted(allfx[allfx.event == w_ev].group.unique(), key=lambda g: (g != "All games", g))
            w_grp = w2.selectbox("Game type", groups, key="wi_grp")
            w_base = w3.number_input("Players you expect without it (monthly average)", 10, 5_000_000, 1000, 50)
            w_days = w4.slider("Days on sale", 1, 30, 14, 1, key="wi_days", disabled=(w_ev == "patch"))
            inten = 1.0 if w_ev == "patch" else w_days / 30.0
            try:
                pr = panel.project(allfx, w_ev, w_grp, float(w_base), inten)
                pr["When"] = pr.horizon.map(HLAB)
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=pr.When, y=pr.high, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
                fig.add_trace(go.Scatter(x=pr.When, y=pr.low, mode="lines", line=dict(width=0), fill="tonexty",
                                         fillcolor="rgba(47,111,219,0.18)", name="95% range"))
                fig.add_trace(go.Scatter(x=pr.When, y=pr.expected_ccu, mode="lines+markers", name="With the event",
                                         line=dict(color=PALETTE[0], width=3)))
                fig.add_hline(y=w_base, line_dash="dot", line_color="#9ca3af", annotation_text="Without the event")
                fig.update_layout(height=330, margin=dict(t=30, b=10), yaxis_title="Average players")
                m1c, m2c = st.columns([1, 2])
                with m1c:
                    for _, row in pr.iterrows():
                        st.metric(row.When, f"{row.expected_ccu:,.0f}", f"{row.effect_pct:+.1f}%")
                m2c.plotly_chart(fig, width="stretch")
                st.caption(
                    "Sale impact is scaled by days on sale (a straight-line approximation of the full-month estimate). "
                    "The band is statistical uncertainty only, not the uncertainty of the 'without the event' number you entered."
                )
            except Exception as e:
                st.info(f"No estimate for this selection: {e}")

            # ---- 5. long-term
            st.markdown("### 5 · Long-term: launch decisions (genre, price, DLC)")
            lt = R["longterm"]
            if lt.empty:
                st.info("Not enough games with price, release date and 7+ months of history for this part.")
            else:
                oc = st.radio("Outcome", ["size", "retention"], horizontal=True,
                              format_func=lambda x: "Typical player count in months 2-7" if x == "size" else "How well players are kept (month 7 vs month 2)")
                L = lt[lt.outcome == oc].copy()
                fig = go.Figure(go.Bar(
                    y=L.factor, x=L.effect_pct, orientation="h", marker_color=PALETTE[3],
                    error_x=dict(type="data", symmetric=False, array=L.ci_high - L.effect_pct, arrayminus=L.effect_pct - L.ci_low),
                ))
                fig.add_vline(x=0, line_dash="dot", line_color="#9ca3af")
                fig.update_layout(height=380, margin=dict(t=30, b=10), xaxis_title="Difference in outcome (%)")
                st.plotly_chart(fig, width="stretch")
                L["Effect"] = L.effect_pct.map("{:+.1f}%".format)
                L["95% range"] = [f"{lo:+.0f}% to {hi:+.0f}%" for lo, hi in zip(L.ci_low, L.ci_high)]
                L["p-value"] = L.p_value.map("{:.3f}".format)
                st.dataframe(L[["factor", "Effect", "95% range", "p-value"]].rename(columns={"factor": "Factor"}),
                             hide_index=True, width="stretch")
                st.caption(f"Genres are compared with **{L.reference_genre.iloc[0]}**. {int(L.n_games.iloc[0])} games. "
                           "Free-to-play, price and DLC are partly consequences of the game's size and scope, so treat them as links, not levers.")

            # ---- 6. reliability
            st.markdown("### 6 · How far to trust this")
            pt = R["pretrend"]
            if not pt.empty:
                t = pt.copy()
                t["Event"] = t.event.map({"patch": "Patch / update", "sale": "Sale"})
                t["Next month's event vs this month's growth"] = t.lead_effect_pct.map("{:+.1f}%".format)
                t["95% range"] = [f"{lo:+.1f}% to {hi:+.1f}%" for lo, hi in zip(t.ci_low, t.ci_high)]
                st.dataframe(t[["Event", "Next month's event vs this month's growth", "95% range"]], hide_index=True, width="stretch")
                bad = t[(t.ci_low > 0) | (t.ci_high < 0)].Event.tolist()
                if bad:
                    st.warning(
                        "Pre-trend check failed for: **" + ", ".join(bad) + "**. Players were already moving before these "
                        "events (developers time them to what is happening), so those effect sizes are likely biased. "
                        "For sales, part of the jump is recovery from a dip, so treat the numbers as an upper estimate."
                    )
                else:
                    st.success("Pre-trend check passed: events do not 'predict' growth in the months before them.")
            st.info(
                "These are **associations** from observational data, not experiments. Monthly data cannot see weeks, "
                "and the patch list does not say what a patch contained (a big content update and a hotfix count the same)."
            )
    render_glossary("panel")


# ================================================================== TAB 6
with tab6:
    st.subheader("Forecast & Scenario Planner: the next 3 months, for a game of any age")
    st.caption(
        "Trained on every month of every game (not only the first six). Pick a game, plan patches and sales for the "
        "next three months, and compare with doing nothing."
    )
    raw6 = st.session_state.raw
    if not panel.supports_panel(raw6):
        st.info(
            "This tab needs the **raw scrape** with each game's full monthly history "
            "(`ccu_history` as the JSON list, plus dated `patch_dates` and `price_history`). "
            "Synthetic data and CSVs that only hold months 1-6 cannot be used here."
        )
    else:
        uid = st.session_state.upload_id or "raw"
        try:
            fc = get_forecaster(uid, raw6)
        except Exception as e:
            fc = None
            st.error(f"Could not train the forecaster: {e}")
        if fc is not None:
            # ---- accuracy first
            with st.expander("How accurate is it? (tested on games the model never saw)", expanded=False):
                mt = fc.metrics.copy()
                mt["Months ahead"] = mt["Months ahead"].map(lambda h: f"+{h}")
                st.dataframe(
                    mt.style.format({
                        "Game-months tested": "{:,.0f}",
                        "Typical error if players stay flat": "{:.1f}%",
                        "Typical error of this model": "{:.1f}%",
                        "Within 25% of actual": "{:.0f}%",
                        "Change explained (R2)": "{:.2f}",
                    }),
                    hide_index=True, width="stretch",
                )
                st.caption(
                    "Typical error = the median game's miss. Each game is held out entirely while it is scored. "
                    "The range shown below is the 10th-90th percentile of those misses (an 80% range)."
                )

            # ---- 1. the game
            mode = st.radio("Start from", ["A game in my data", "My own numbers"], horizontal=True, key="t6_mode")
            state, info = None, None
            if mode == "A game in my data":
                gl = fc.games()
                if gl.empty:
                    st.info("No game in the file has recent data (latest month) to forecast from.")
                else:
                    label = st.selectbox("Game", gl.label.tolist(), key="t6_game", help="Only games that still have data for the latest month are listed.")
                    gsel = gl[gl.label == label].iloc[0]["g"]
                    state, info = fc.state_for_game(gsel)
                    c = st.columns(4)
                    c[0].metric("Latest month", info["month"])
                    c[1].metric("Players now", f"{state['ccu'][3]:,.0f}")
                    c[2].metric("Game age", f"{state['age']} months")
                    c[3].metric("Genre", state["genre"].replace("_", " "))
                    if info["unknown_events"]:
                        st.caption("Some recent patch/sale records are missing for this game; they were treated as 'none'.")
            else:
                i1, i2, i3, i4 = st.columns(4)
                v = [
                    i1.number_input("Players 3 months ago", 0, 5_000_000, 1000, 10, key="t6_ccu0"),
                    i2.number_input("Players 2 months ago", 0, 5_000_000, 950, 10, key="t6_ccu1"),
                    i3.number_input("Players last month", 0, 5_000_000, 900, 10, key="t6_ccu2"),
                    i4.number_input("Players this month", 0, 5_000_000, 860, 10, key="t6_ccu3"),
                ]
                j1, j2 = st.columns(2)
                age = j1.number_input("Game age (months since release)", 3, 240, 24, 1, key="t6_age")
                genre = j2.selectbox("Genre", core.GENRES, key="t6_genre")
                with st.expander("Recent patches and sales (optional)"):
                    pp = [st.checkbox(f"Patched {lab}", key=f"pp{k}") for k, lab in enumerate(["this month", "last month", "2 months ago"])]
                    ps = [st.slider(f"Days on sale {lab}", 0, 30, 0, key=f"ps{k}") / 30.0 for k, lab in enumerate(["this month", "last month", "2 months ago"])]
                state = {"ccu": v, "age": int(age), "genre": genre,
                         "past_patch": [float(x) for x in pp], "past_sale": ps}
                info = {"name": "Your game", "history": None}
            if state is not None and state["ccu"][3] < forecast.MIN_CCU:
                st.warning(f"Under {int(forecast.MIN_CCU)} players: the model was trained on larger games, so treat this as rough.")

            # ---- 2. the plan
            if state is not None:
                st.markdown("**Your plan for the next 3 months**")
                cols = st.columns(3)
                plan = {"patch": [], "sale": []}
                for k in range(3):
                    with cols[k]:
                        st.markdown(f"Month +{k + 1}")
                        plan["patch"].append(float(st.checkbox("Release a patch / update", key=f"plan_p{k}")))
                        plan["sale"].append(st.slider("Days on sale", 0, 30, 0, key=f"plan_s{k}") / 30.0)
                nothing = {"patch": [0, 0, 0], "sale": [0, 0, 0]}
                yours = fc.predict(state, plan)
                base = fc.predict(state, nothing)

                # ---- 3. result
                m0 = state["ccu"][3]
                fig = go.Figure()
                if info.get("history") is not None:
                    hist = info["history"]
                    fig.add_trace(go.Scatter(x=hist.month, y=hist.ccu, name="History", mode="lines+markers",
                                             line=dict(color="#6b7280", width=2)))
                    last_x = hist.month.iloc[-1]
                    nxt = [str((pd.Period(last_x, "M") + h)) for h in (1, 2, 3)]
                else:
                    last_x = "Now"
                    nxt = ["+1 month", "+2 months", "+3 months"]
                    fig.add_trace(go.Scatter(x=["-3", "-2", "-1", "Now"], y=state["ccu"], name="History", mode="lines+markers",
                                             line=dict(color="#6b7280", width=2)))
                xs = [last_x] + nxt
                fig.add_trace(go.Scatter(x=xs[1:], y=yours.high, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
                fig.add_trace(go.Scatter(x=xs[1:], y=yours.low, mode="lines", line=dict(width=0), fill="tonexty",
                                         fillcolor="rgba(47,111,219,0.18)", name="80% range (your plan)"))
                fig.add_trace(go.Scatter(x=xs, y=[m0] + yours.expected.tolist(), name="Your plan", mode="lines+markers",
                                         line=dict(color=PALETTE[0], width=3)))
                fig.add_trace(go.Scatter(x=xs, y=[m0] + base.expected.tolist(), name="Do nothing", mode="lines+markers",
                                         line=dict(color=PALETTE[1], width=2, dash="dash")))
                fig.update_layout(height=380, margin=dict(t=30, b=10), yaxis_title="Average players per month")
                st.plotly_chart(fig, width="stretch")

                tbl = pd.DataFrame({
                    "When": [f"+{h} month" + ("s" if h > 1 else "") for h in (1, 2, 3)],
                    "Do nothing": base.expected.round(0),
                    "Your plan": yours.expected.round(0),
                    "Range (your plan)": [f"{lo:,.0f} to {hi:,.0f}" for lo, hi in zip(yours.low, yours.high)],
                    "Plan vs nothing": [f"{100 * (a / b - 1):+.1f}%" for a, b in zip(yours.expected, base.expected)],
                })
                st.dataframe(tbl.style.format({"Do nothing": "{:,.0f}", "Your plan": "{:,.0f}"}), hide_index=True, width="stretch")
                tot = 100 * (yours.expected.sum() / base.expected.sum() - 1)
                if not any(plan["patch"]) and not any(plan["sale"]):
                    st.caption("Tick a patch or set days on sale above to see what changes.")
                else:
                    st.markdown(f"Over 3 months your plan gives about **{tot:+.1f}%** more player-months than doing nothing.")

                # ---- 4. scenario ranking
                st.markdown("### Compare standard plans")
                sd = st.slider("Sale length to test (days)", 3, 30, 14, 1, key="sc_days")
                sc = fc.scenarios(state, sd)
                st.dataframe(
                    sc.style.format({
                        "Average players, next 3 months": "{:,.0f}",
                        "Players in 3 months": "{:,.0f}",
                        "vs doing nothing": "{:+.1f}%",
                    }).background_gradient(subset=["vs doing nothing"], cmap="Greens"),
                    hide_index=True, width="stretch",
                )
                st.caption(
                    "Differences of a few percent are inside the model's noise, so read the ranking as 'bigger levers vs "
                    "smaller levers', not an exact order."
                )
                st.info(
                    "These are model-based **associations**, not experiments: the model learned from how developers "
                    "actually timed patches and sales (sales in particular tend to follow a dip, so their lift is probably "
                    "overstated). Monthly data cannot see weeks, and a patch is counted the same whether it is a big "
                    "content update or a hotfix. Survivorship: only games still listed are in the data."
                )
    render_glossary("planner")


# ================================================================== TAB 7
with tab7:
    st.subheader("Long-term Sustain Planner: how long can a game last, and what routine keeps it alive?")
    st.caption(
        "A baseline decay curve for the game (by genre and age), plus the short 'bumps' that patches and sales give. "
        "Compare routines (patches and sales per year) by what they buy per week of work."
    )
    raw7 = st.session_state.raw
    if not panel.supports_panel(raw7):
        st.info(
            "This tab needs the **raw scrape** with each game's full monthly history "
            "(`ccu_history` as the JSON list, plus dated `patch_dates` and `price_history`). "
            "Synthetic data and CSVs that only hold months 1-6 cannot be used here."
        )
    else:
        uid7 = st.session_state.upload_id or "raw"
        try:
            sus = get_sustain(uid7, raw7)
        except Exception as e:
            sus = None
            st.error(f"Could not fit the long-term model: {e}")
        if sus is not None:
            # ---- honesty first
            st.warning(
                "**Read the ranges, not just the lines.** Tested on real multi-year histories, the planner's typical miss is "
                "about 25% at 1 year and about 45% at 3 years, only slightly better than assuming players stay flat. Use this tab "
                "to compare routines and see the decay baseline, not to promise an exact player count."
            )
            with st.expander("Backtest: how wrong is it at 1, 3, 5 years?"):
                bt = sus.backtest.copy()
                bt["Months ahead"] = bt["Months ahead"].astype(int)
                st.dataframe(
                    bt.style.format({
                        "Forecasts tested": "{:,.0f}", "Typical error if players stay flat": "{:.1f}%",
                        "Typical error of the planner": "{:.1f}%", "Within 30% of actual": "{:.0f}%",
                        "80% range, low": "{:+.0f}%", "80% range, high": "{:+.0f}%",
                    }), hide_index=True, width="stretch",
                )
                st.caption(
                    "Each game is held out while the baseline is fitted, then its real events are replayed. "
                    "The 80% range is the 10th-90th percentile of those real misses, so it is wide on purpose: a few games "
                    "take off for reasons no patch schedule explains."
                )

            # ---- what the levers are worth
            st.markdown("### 1 · What is one patch or sale worth?")
            area_p = float(np.sum(np.expm1(sus.r_patch)))
            def _sale_area(days):
                return float(np.sum(np.expm1(sus.r_sale * min(days, 30) / 30.0)))
            c = st.columns(3)
            c[0].metric("One patch (cautious to model)",
                        f"+{100 * area_p * sustain.CAUTIOUS_PATCH:.0f}% to +{100 * area_p:.0f}%",
                        help="Share of a month's players, added up over the ~3 months it lasts. The model's estimate is the upper end; "
                             "when compared with similar real games at the single-month level the lift came out about 3/4 as large, which is the lower end; the typical lift over a window is in 3b below and in Tab 4. "
                             "Months with several patches are worth more than a single bug-fix patch.")
            c[1].metric("A 14-day sale", f"+{100 * _sale_area(14):.0f}% of a month's players")
            c[2].metric("A 30-day sale", f"+{100 * _sale_area(30):.0f}% of a month's players")
            bp = sus.bumps[sus.bumps.months_after <= 5]
            fig = go.Figure()
            for ev, col, nm in (("patch", PALETTE[0], "Patch"), ("sale", PALETTE[1], "Sale (full month)")):
                e = bp[bp.event == ev]
                fig.add_trace(go.Scatter(x=e.months_after, y=e.effect_pct, mode="lines+markers", name=nm, line=dict(color=col, width=3)))
            fig.add_hline(y=0, line_dash="dot", line_color="#9ca3af")
            fig.update_layout(height=300, margin=dict(t=20, b=10), xaxis_title="Months after the event", yaxis_title="Players vs no event (%)")
            st.plotly_chart(fig, width="stretch")
            st.caption("Both are short bumps that fade back to zero (after about 3 months, which is what the planner assumes). "
                       "The sale line after month 3 is not reliable, so the model ignores it.")

            # ---- the game
            st.markdown("### 2 · Your game")
            mode7 = st.radio("Start from", ["A game in my data", "My own numbers"], horizontal=True, key="t7_mode")
            state7, info7, label7 = None, None, "manual"
            if mode7 == "A game in my data":
                gl = sus.games()
                if gl.empty:
                    st.info("No game in the file has recent data to start from.")
                else:
                    label7 = st.selectbox("Game", gl.label.tolist(), key="t7_game")
                    gsel = gl[gl.label == label7].iloc[0]["g"]
                    state7, info7 = sus.state_for_game(gsel)
                    k = st.columns(5)
                    k[0].metric("Players now", f"{state7['ccu']:,.0f}")
                    k[1].metric("Age", f"{state7['age']} months")
                    k[2].metric("Genre", state7["genre"].replace("_", " "))
                    k[3].metric("Patch months, last 12", f"{info7['patch_months_12']}")
                    k[4].metric("Sale days, last 12", f"{info7['sale_days_12']:.0f}")
            else:
                a1, a2, a3 = st.columns(3)
                ccu7 = a1.number_input("Players now (monthly average)", 10, 5_000_000, 1000, 50, key="t7_ccu")
                age7 = a2.number_input("Game age (months)", 3, 240, 24, 1, key="t7_age")
                gen7 = a3.selectbox("Genre", core.GENRES, key="t7_genre")
                b1, b2 = st.columns(2)
                p12 = b1.slider("Patch months in the last 12", 0, 12, 4, key="t7_p12")
                s12 = b2.slider("Days on sale in the last 12 months", 0, 120, 14, key="t7_s12")
                state7 = sus.state_manual(ccu7, age7, gen7, p12, s12)
                info7 = {"history": None}

            if state7 is not None:
                q1, q2, q3, q4 = st.columns(4)
                years7 = q1.slider("Years to look ahead", 1, 5, 3, key="t7_years")
                thr_default = int(max(50, round(0.2 * state7["ccu"], -1)))
                thr7 = q2.number_input("Minimum players you need", 10, 5_000_000, thr_default, 10, key=f"t7_thr_{label7}",
                                       help="Below this the game stops being worth running. Default: 20% of today's players.")
                wkp = q3.number_input("Dev weeks per patch", 0.1, 52.0, 2.0, 0.5, key="t7_wkp")
                wks = q4.number_input("Dev weeks per sale", 0.1, 52.0, 0.5, 0.1, key="t7_wks")
                sd7 = st.slider("Sale length (days)", 3, 30, 14, 1, key="t7_sd")
                use_cad = st.checkbox(
                    "Also count the 'regular patching slows decay' link (optional, fragile)", value=False, key="t7_cad",
                    help="Games with steady patching decay more slowly, but this link flips sign once you control for how far a game "
                         "is below its own peak. Off = only the short bumps are counted (conservative).")
                if use_cad:
                    cr = sus.cad_robust
                    st.caption("Fragile: the link is +%.1f pp/month in a plain comparison but %+.1f pp/month after controlling for "
                               "distance below peak. Treat the extra benefit as a best case, not a forecast." % (100 * sus.cad_coef, cr[0] if cr else float("nan")))

                # ---- 3. your routine vs stopping
                st.markdown("### 3 · Your routine vs. stopping all updates")
                r1, r2 = st.columns(2)
                ppy = r1.slider("Patches per year", 0, 12, 4, key="t7_ppy")
                spy = r2.slider("Sales per year", 0, 6, 2, key="t7_spy")
                zp, zs = np.zeros(12 * years7), np.zeros(12 * years7)
                pt, sl = sus.plan(years7, ppy, spy, sd7)
                base7 = sus.simulate(state7, zp, zs, use_cad)
                plan7 = sus.simulate(state7, pt, sl, use_cad)
                plan7c = sus.simulate(state7, pt, sl, use_cad, sustain.CAUTIOUS_PATCH, True)
                base7c = sus.simulate(state7, zp, zs, use_cad, sustain.CAUTIOUS_PATCH, True)
                hx = list(range(0, 12 * years7 + 1))
                fig = go.Figure()
                if info7.get("history") is not None:
                    hh = info7["history"].tail(36)
                    fig.add_trace(go.Scatter(x=list(range(-len(hh) + 1, 1)), y=hh.ccu, name="History", mode="lines",
                                             line=dict(color="#6b7280", width=2)))
                fig.add_trace(go.Scatter(x=plan7.month, y=plan7.high, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
                fig.add_trace(go.Scatter(x=plan7.month, y=plan7.low, mode="lines", line=dict(width=0), fill="tonexty",
                                         fillcolor="rgba(47,111,219,0.15)", name="80% range (your routine)"))
                fig.add_trace(go.Scatter(x=plan7.month, y=plan7.expected, name="Your routine", mode="lines",
                                         line=dict(color=PALETTE[0], width=3)))
                fig.add_trace(go.Scatter(x=plan7c.month, y=plan7c.expected, name="Your routine (cautious patch effect)", mode="lines",
                                         line=dict(color=PALETTE[0], width=2, dash="dot")))
                fig.add_trace(go.Scatter(x=base7.month, y=base7.expected, name="Stop updating", mode="lines",
                                         line=dict(color=PALETTE[1], width=2, dash="dash")))
                fig.add_hline(y=thr7, line_dash="dot", line_color=PALETTE[4], annotation_text="Your minimum")
                fig.update_layout(height=400, margin=dict(t=20, b=10), xaxis_title="Months from now", yaxis_title="Average players per month")
                fig.update_yaxes(type="log")
                st.plotly_chart(fig, width="stretch")
                def _life(df):
                    below = np.where(df.expected.to_numpy() < thr7)[0]
                    return f"{below[0]} months" if len(below) else f"over {12 * years7} months"
                ln_b, ln_p = base7.ln.to_numpy(), plan7.ln.to_numpy()
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Typical life above your minimum: stop updating", _life(base7))
                m2.metric("Typical life above your minimum: your routine", _life(plan7))
                m3.metric(f"Chance above minimum in {years7} yr: stop", f"{100 * sus.prob_above(ln_b, 12 * years7, thr7, bool(use_cad)):.0f}%")
                m4.metric(f"Chance above minimum in {years7} yr: routine", f"{100 * sus.prob_above(ln_p, 12 * years7, thr7, bool(use_cad)):.0f}%")
                ln_pc = plan7c.ln.to_numpy(); ln_bc = base7c.ln.to_numpy()
                n1, n2, n3, n4 = st.columns(4)
                n1.metric("Cautious patch effect: life, stop updating", _life(base7c))
                n2.metric("Cautious patch effect: life, your routine", _life(plan7c))
                n3.metric(f"Cautious: chance above minimum in {years7} yr, stop", f"{100 * sus.prob_above(ln_bc, 12 * years7, thr7, bool(use_cad)):.0f}%")
                n4.metric(f"Cautious: chance above minimum in {years7} yr, routine", f"{100 * sus.prob_above(ln_pc, 12 * years7, thr7, bool(use_cad)):.0f}%")
                st.caption("The solid line is the typical case with the model's patch effect (log scale); the dotted line uses a cautious patch effect "
                           "(patches at 3/4 of the model's, long sales at about 3/4 and little carry-over into the next month, which is what similar real games showed). The truth is probably between the two lines. "
                           "The band is where 8 of 10 similar games ended up in the backtest. "
                           "'Typical life' is when the typical-case line first crosses your minimum.")

                # ---- 3b. window view
                try:
                    WR7 = get_windows(st.session_state.upload_id or "raw", st.session_state.raw)
                except Exception:
                    WR7 = None
                if WR7 is not None and WR7["coef"]:
                    st.markdown("#### 3b · What a patching rate is worth over a window")
                    st.caption("You cannot react to a single patch, so judge a patching habit over a quarter or longer. "
                               "Typical = the median gap to similar games; the range is where 8 in 10 similar windows ended up (tested in Tab 4).")
                    wc1, wc2, wc3 = st.columns(3)
                    Wsel = wc1.selectbox("Window (months)", sorted(WR7["coef"]), index=min(1, len(WR7["coef"]) - 1), key="t7_win")
                    r_from = wc2.slider("Patches per month now", 0.0, 6.0, 0.5, 0.25, key="t7_rf")
                    r_to = wc3.slider("Patches per month planned", 0.0, 6.0, 2.0, 0.25, key="t7_rt")
                    lf = windows.lift_for_rate(WR7, Wsel, r_from, r_to)
                    if lf:
                        k1, k2, k3 = st.columns(3)
                        k1.metric("Typical lift in average players", f"{lf['typical']:+.0f}%")
                        k2.metric("Average lift (upper case)", f"{lf['average']:+.0f}%")
                        k3.metric("8 in 10 similar windows", f"{min(lf['low'], lf['typical']):+.0f}% to {max(lf['high'], lf['typical']):+.0f}%")

                # ---- 4. strategy table
                st.markdown("### 4 · Which routine is worth the work?")
                cautious = st.checkbox("Use the cautious patch effect for the recommendation", value=True, key="t7_caut",
                                       help="On: patches count for 3/4 of the model's estimate, sales of half a month or more for about 3/4, and sale carry-over into the next month is cut. The cheapest-routine answer then does not lean on the optimistic end.")
                grid_m = sus.strategy_grid(state7, years7, float(thr7), float(wkp), float(wks), int(sd7), bool(use_cad))
                grid_c = sus.strategy_grid(state7, years7, float(thr7), float(wkp), float(wks), int(sd7), bool(use_cad), sustain.CAUTIOUS_PATCH, True)
                grid = (grid_c if cautious else grid_m).copy()
                grid["Chance at end (model estimate)"] = grid_m["Chance above threshold at end"].values
                grid["Chance at end (cautious)"] = grid_c["Chance above threshold at end"].values
                tgt = st.slider("Target: chance of staying above your minimum at the end (%)", 10, 95, 60, 5, key="t7_tgt")
                ok = grid[grid["Chance above threshold at end"] >= tgt]
                if ok.empty:
                    st.info(f"No routine in the grid reaches a {tgt}% chance. The decay is steeper than the levers can offset, "
                            "so lower the minimum or the target.")
                else:
                    best = ok.sort_values(["Dev effort (weeks)", "Chance above threshold at end"], ascending=[True, False]).iloc[0]
                    if best["Dev effort (weeks)"] == 0:
                        st.info(f"Even with no updates the chance is already {best['Chance above threshold at end']:.0f}%, above your "
                                f"{tgt}% target. Raise the target or your minimum to see what each routine buys.")
                    else:
                        st.success(
                            f"Cheapest routine that reaches {tgt}%: **{int(best['Patches per year'])} patches and {int(best['Sales per year'])} "
                            f"sales per year** (about {best['Dev effort (weeks)']:.0f} dev-weeks over {years7} years, "
                            f"{best['Chance above threshold at end']:.0f}% chance)."
                        )
                show = grid.rename(columns={
                    "Chance above threshold at end": "Chance above minimum at end",
                    "Extra player-months vs stopping": "Extra player-months vs stopping",
                })[["Patches per year", "Sales per year", "Dev effort (weeks)", "Chance above minimum at end",
                    "Chance at end (cautious)", "Chance at end (model estimate)",
                    "Months above threshold", "Extra player-months vs stopping", "Extra player-months per dev-week"]]
                st.dataframe(
                    show.style.format({
                        "Dev effort (weeks)": "{:.0f}", "Chance above minimum at end": "{:.0f}%",
                        "Chance at end (cautious)": "{:.0f}%", "Chance at end (model estimate)": "{:.0f}%",
                        "Extra player-months vs stopping": "{:,.0f}", "Extra player-months per dev-week": "{:,.0f}",
                    }).background_gradient(subset=["Chance above minimum at end"], cmap="Greens"),
                    hide_index=True, width="stretch", height=360,
                )
                fig = px.scatter(grid, x="Dev effort (weeks)", y="Chance above threshold at end", color=grid["Sales per year"].astype(str),
                                 size=(grid["Patches per year"] + 1), color_discrete_sequence=PALETTE,
                                 labels={"color": "Sales per year", "Chance above threshold at end": "Chance above minimum at end (%)"},
                                 hover_data=["Patches per year", "Sales per year"])
                fig.update_layout(height=340, margin=dict(t=20, b=10))
                st.plotly_chart(fig, width="stretch")
                st.caption(
                    "Players, not revenue: the table says nothing about whether a sale's lost margin pays for itself, "
                    "and 'dev weeks' are your own estimates. Where the dots flatten out, more work buys little extra."
                )

            # ---- 5. baseline & static
            st.markdown("### 5 · The baseline: what a game does with no updates")
            dt = sus.drift_table.copy()
            piv = dt.pivot(index="genre", columns="Life stage", values="monthly_change_pct")[sustain.STAGES]
            st.dataframe(piv.style.format("{:+.1f}%").background_gradient(cmap="RdYlGn", axis=None, vmin=-6, vmax=0), width="stretch")
            st.caption("Average month-to-month change in players by genre and life stage, after removing the patch and sale bumps "
                       "and Steam-wide seasonality. The first six months are a steep launch drop; after that, a steady slide.")
            if not sus.drivers.empty:
                dr = sus.drivers.copy()
                dr["Effect on monthly growth"] = dr.monthly_growth_pp.map("{:+.2f} pp".format)
                dr["95% range"] = [f"{lo:+.2f} to {hi:+.2f}" for lo, hi in zip(dr.ci_low, dr.ci_high)]
                dr["p-value"] = dr.p_value.map("{:.3f}".format)
                st.dataframe(dr[["factor", "Effect on monthly growth", "95% range", "p-value"]].rename(columns={"factor": "Does it change the decay rate?"}),
                             hide_index=True, width="stretch")
                st.caption("Free-to-play and having DLC do not change how fast players decay (their ranges include 0). "
                           "They shape the size of the player base, shown in tab 5, not the decay. The patching row is the fragile one.")
            st.info(
                "These are **associations** from observational data, on games still listed on Steam. Monthly data cannot see weeks, "
                "and a patch is counted the same whether it is a big update or a hotfix."
            )
    render_glossary("sustain")

# ================================================================== CLUSTERS TAB
with tabC:
    st.subheader("Launch benchmark and baseline curve by game type")
    st.caption(
        "Static choices (genre, multiplayer, free or paid) are used only to group similar games. "
        "This gives each game an honest peer group: what peers launch at, how much they keep, and how fast they settle. "
        "Strategy lives in the other tabs; here you only get the benchmark."
    )
    raw_c = st.session_state.raw
    if not panel.supports_panel(raw_c):
        st.info("This tab needs the raw scrape with full monthly history (see Tab 1).")
    else:
        CL = get_clusters(st.session_state.upload_id or "raw", raw_c)
        sm_ = CL["summary"]
        st.markdown("### 1 · Peer groups")
        show = sm_.reset_index().rename(columns={
            "cluster": "Peer group (genre | mode | price)", "games": "Games",
            "median_launch_ccu": "Typical launch players", "p25": "Launch 25th pct", "p75": "Launch 75th pct",
            "kept_m6": "Kept at month 6", "kept_m12": "Kept at month 12", "kept_m24": "Kept at month 24",
            "kept_m36": "Kept at month 36", "settled_monthly_pct": "Settled change / month % (month 13+)",
            "settled_games": "Games in settled estimate"})
        for c_ in ("Kept at month 6", "Kept at month 12", "Kept at month 24", "Kept at month 36"):
            show[c_] = (100 * show[c_]).round(0)
        st.dataframe(show.round(1), width="stretch", hide_index=True)
        st.caption(
            "Launch players = best of months 1-3. 'Kept at month N' = median CCU at month N as a % of launch "
            "(shown only where 8+ games have data; later months are survivors, so they look rosier than reality). "
            "Settled change = typical month-to-month change after the first year, pooled over all game-months, seasonality removed."
        )
        st.markdown("### 2 · Where does my game sit?")
        opts = sm_.index.tolist()
        pick = st.selectbox("Peer group", opts, key="tc_cluster")
        mine = st.number_input("My launch players (best of months 1-3)", 0, 1_000_000, 300, 10, key="tc_launch",
                               help="Leave at the peer median to just see the benchmark curve.")
        row = sm_.loc[pick]
        pc = CL["paths"][CL["paths"]["cluster"] == pick]
        pc = pc[pc["n"] >= 8]
        if len(pc):
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=pc.age, y=pc.q75 * mine, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=pc.age, y=pc.q25 * mine, mode="lines", line=dict(width=0), fill="tonexty",
                                     fillcolor="rgba(47,111,219,0.18)", name="Middle half of peers"))
            fig.add_trace(go.Scatter(x=pc.age, y=pc.median_rel * mine, mode="lines", line=dict(color=PALETTE[0], width=3),
                                     name="Typical peer"))
            fig.update_layout(height=380, margin=dict(t=30, b=10), xaxis_title="Months since release",
                              yaxis_title="Players (CCU)", yaxis_type="log")
            st.plotly_chart(fig, width="stretch")
            lo = row["p25"]; hi = row["p75"]
            pos = "inside the typical range" if lo <= mine <= hi else ("above the typical range" if mine > hi else "below the typical range")
            st.info(
                f"{int(row['games'])} peers launched at a median of {row['median_launch_ccu']:,.0f} players "
                f"(middle half {lo:,.0f}-{hi:,.0f}). Your {mine:,.0f} is {pos}. "
                "The first-month level reflects marketing and scope, which this data cannot see, so treat it as an input, not a forecast."
            )
        else:
            st.warning("Too few peers with early history to draw this curve.")
        st.markdown("### 3 · Which static variables actually separate the settled decay?")
        st.markdown(
            "Tested on 600+ games older than a year: genre explains about 5% of game-to-game differences in decay, "
            "multiplayer about 2%, price tier about 1%, review score and DLC about 0%. "
            "Most of why one game decays faster than another is not in these columns, which is exactly why "
            "the dynamic variables and your own game's history matter. Use clusters as a rough peer benchmark, not a precise forecast."
        )

# ================================================================== ACCURACY TAB
with tabV:
    st.subheader("Accuracy: how reliable are the patch and sale effect numbers?")
    st.caption(
        "The accuracy that matters here is not 'can we guess month 6'. It is: if the model says a patching habit (or a sale) lifts players by X%, "
        "how close is X to what really happens in similar real games the model never trained on?"
    )
    raw_v = st.session_state.raw
    if not panel.supports_panel(raw_v):
        st.info("This tab needs the raw scrape with full monthly history (see Tab 1).")
    else:
        if st.button("Run accuracy tests", key="tv_run") or st.session_state.get("tv_done"):
            st.session_state["tv_done"] = True
            uid_ = st.session_state.upload_id or "raw"
            V = get_validation(uid_, raw_v)
            ST, SB = get_sale(uid_, raw_v)
            WR = get_windows(uid_, raw_v)
            WM, WE = WR["matched"], WR["effects"]
            w100 = WM[WM["Compared with the closest"] == 100] if len(WM) else WM
            tot = SB["Cases"].sum() if len(SB) else 0
            s_p = float((SB["Predicted lift %"] * SB["Cases"]).sum() / tot) if tot else float("nan")
            s_a = float((SB["Actual lift %"] * SB["Cases"]).sum() / tot) if tot else float("nan")
            s_row = ST[(ST["Sale type"] == "Shorter sale (under half the month)") & (ST["Window"] == "same month") & (ST["Compared with the closest"] == 100)]

            st.markdown("### Accuracy at a glance")
            if len(w100):
                r6 = w100[w100["Window (months)"] == 6]
                r6 = r6.iloc[0] if len(r6) else w100.iloc[0]
                a = st.columns(4)
                a[0].metric(f"Patching habit, {int(r6['Window (months)'])}-month window: average lift accuracy", f"{r6['Size accuracy %']:.0f}%",
                            help=f"Model says {r6['Predicted lift %']:+.0f}%, similar real games show {r6['Actual lift % (average)']:+.0f}% on average. "
                                 "100% means the average prediction equals the real average gap.")
                a[1].metric("Typical lift (median) and 8-in-10 range", f"{r6['Actual lift % (typical, median)']:+.0f}%",
                            delta=f"{r6['Actual 10th pct %']:+.0f}% to {r6['Actual 90th pct %']:+.0f}%", delta_color="off")
                a[2].metric("One specific window within 20 points", f"{r6['Single windows within 20 pts %']:.0f}%",
                            help="Strict test: for each busy window, is the prediction within 20 points of what that window really did? Quarter-to-quarter noise caps this.")
                a[3].metric("Sale lift: average accuracy (month level)", f"{lifttest.size_accuracy(s_p, s_a):.0f}%" if tot else "n/a",
                            help=f"Predicted {s_p:+.0f}% vs actual {s_a:+.0f}% on average, over all sale lengths.")
            st.info(
                "**Two different accuracy numbers, both honest.** *Average accuracy* (about 85-99%) says the model's average lift matches the real average gap to similar games. "
                "That is what a developer needs to plan a habit. *One specific window* (about 45%) is how often a single quarter lands within 20 points of the prediction; "
                "that stays below 50% because player counts move about 18 points a month for reasons nothing in this data explains. "
                "So trust the pattern and the range, not one quarter."
            )

            st.markdown("### Patching over 3, 6 and 12-month windows (main test)")
            st.caption(
                "A developer cannot react to one patch, so the question is: do games that keep patching at 2 or more patches a month "
                "run higher than similar games that barely patch, over a quarter, half-year or year? Each game's history is cut into windows, and busy windows are compared "
                "with the 10, 50 or 100 closest quiet windows of other games in the same period (similar size, recent trend, age, genre). "
                "Windows with a one-off spike (growth far outside the game's own other windows) are removed first: a jump that similar months of the same game do not repeat is probably not the patches. "
                "Predictions come from models trained on other games only."
            )
            if len(WM):
                st.dataframe(WM.round(1), width="stretch", hide_index=True)
                cons_txt = "; ".join(f"{k}-month: {v[0]:.0f}% of {v[1]} games" for k, v in WR["consistency"].items())
                st.caption(
                    "The **typical (median)** is lower than the average because a few big windows pull the average up, so quote the typical value and the range to a developer. "
                    f"Consistency: games with 3 or more busy windows that beat their look-alikes in most of them: {cons_txt}."
                )
                with st.expander("Effect of patching rate, with and without one-off spikes"):
                    st.dataframe(WE.round(1), width="stretch", hide_index=True)
                    st.caption("Removing one-off spikes lowers the estimated effect by about a quarter to a third, so spikes were inflating it. "
                               "Held-out R² is the share of window-to-window growth explained on games the model never saw; it is small because most growth comes from other causes or noise.")
            else:
                st.info("Not enough multi-year history for window tests in this dataset.")

            st.markdown("### Sales: predicted lift vs real similar games (month level)")
            st.caption(
                "Each sale month (no patch that month or the month before, no sale in the month before) is compared with the 10, 100 and 200 closest real games without a sale or patch. "
                "The prediction is the model's sale effect scaled by how much of the month was discounted."
            )
            st.dataframe(SB.round(2), width="stretch", hide_index=True)
            with st.expander("All sale comparisons (by sale type and window)"):
                st.dataframe(ST.rename(columns={
                    "cases": "Cases", "games": "Games", "pred": "Predicted lift %", "act": "Actual lift %",
                    "act_lo": "Actual: low (95%) %", "act_hi": "Actual: high (95%) %",
                    "within20": "Within 20 pts %", "within50": "Within 50 pts %", "rose": "Rose %"}).round(1), width="stretch", hide_index=True)
            st.info(
                "Short sales are predicted well. Sales covering half the month or more are overshot (actual about 3/4 of predicted), and the next-month carry-over is close to zero in real games, "
                "which fits a sale's effect being gone by the second month. Sales for most of a month are rare, so their range is wide."
            )

            with st.expander("Do the effect sizes hold up? (random halves, before/after 2022, placebo)"):
                kk = st.columns(3)
                kk[0].metric("Games", f"{V['n_games']:,}")
                kk[1].metric("Game-months", f"{V['n_obs']:,}")
                kk[2].metric("Calibration slope (held-out games)", f"{V['slope']:.2f}",
                             help=f"1.00 is perfect. 95% range {V['slope_ci'][0]:.2f} to {V['slope_ci'][1]:.2f}.")
                st.dataframe(V["table"].round(1), width="stretch", hide_index=True)
                st.markdown(
                    f"""
- **Random halves**: re-estimating on random halves of the games. A narrow band means the number does not depend on which games you have.
- **Before 2022 vs 2022 and later** ({V['n_early']} and {V['n_late']} games): does the effect hold across time?
- **Placebo**: patch and sale dates shuffled inside each game. A true method finds about 0.
- **Calibration slope** {V['slope']:.2f}: effects learned on 80% of the games, tested on the other 20%.
"""
                )
                st.warning(
                    "A tight range only measures sampling noise, not hidden causes. Games may patch or discount exactly when something else is happening (a trend, a streamer), "
                    "and only games still listed are in the data. Read these as reliable associations, not guaranteed causes. Patch size and type are not in the data."
                )
        else:
            st.info("This fits the effect models and compares events with similar real games, so it runs on request (about 1.5 minutes).")
