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


@st.cache_resource(
    max_entries=5,
    show_spinner="Training 4 models x 3 horizons and fitting survival models...",
)
def get_models(key: str, test_size: float, seed: int, _df: pd.DataFrame):
    _ = key
    rb = core.train_regressors(_df, test_size=test_size, seed=seed)
    sb = core.fit_survival(_df, rb.ref, test_size=test_size, seed=seed)
    return rb, sb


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
    st.caption("Steam indie games: Month-6 CCU regression, survival analysis, prescriptive advice.")
    test_size = st.slider(
        "Test split", 0.10, 0.40, 0.20, 0.05,
        help="Share of games hidden from the models while they learn. We score the models on these hidden games so the results are honest.",
    )
    seed = st.number_input(
        "Random seed", 0, 9999, 42, 1,
        help="Keeps the randomness fixed so you get the same results every run.",
    )
    st.divider()
    with st.expander("Pipeline overview"):
        st.graphviz_chart("""
        digraph { rankdir=TB; node [shape=box, fontsize=10];
          CSV [label="CSV upload (ccu_history, patch_dates & price_history)\\n/ synthetic data"];
          S [label="Genre-median tier stratification\\n(5 genres x 2 tiers)"];
          F [label="Features H1 -> H2 -> H3"];
          R [label="Regression: XGB, LGBM, RF, MLP"];
          V [label="Survival: KM, CoxPH, RSF"];
          P [label="Prescriptive rule engine"];
          U [label="Dashboard"];
          CSV -> S -> F; F -> R; F -> V; R -> P; V -> P; P -> U; }
        """)
    st.caption("Data scraping is out of scope: upload your pre-cleaned `steam_indie_dataset.csv` with `ccu_history`, `patch_dates`, and `price_history`.")

# ------------------------------------------------------------------ state
st.session_state.setdefault("df", None)
st.session_state.setdefault("source", None)
st.session_state.setdefault("upload_id", None)
st.session_state.setdefault("messages", [])

tab1, tab2, tab3, tab4 = st.tabs([
    "1 · Data & Stratification",
    "2 · Progressive Forecast Engine",
    "3 · Survival & Stagnancy",
    "4 · Simulator & Business Advisor",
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
                    st.session_state.source = f"Uploaded: {up.name}"
                    st.session_state.upload_id = upload_signature
                    st.session_state.messages = msgs
                except Exception as e:
                    st.error(f"Could not load the CSV: {e}")
                    st.session_state.df = None
                    st.session_state.source = None
                    st.session_state.upload_id = None
                    st.session_state.messages = []
    with c2:
        if st.button("Generate 1,000-Game Synthetic Dataset", type="primary", width="stretch"):
            st.session_state.df = core.generate_synthetic(1000, int(seed))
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
        for _tab, _key in ((tab2, "forecast"), (tab3, "survival"), (tab4, "advisor")):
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

# models are trained lazily for the remaining tabs
try:
    rb, sb = get_models(df_key(df), float(test_size), int(seed), df)
except Exception as e:
    st.error(f"Model training failed: {e}")
    st.info(
        "Check that the dataset has enough valid games in each genre and that all project "
        "dependencies are installed. See the README for the required packages."
    )
    st.stop()

res = rb.results

# ================================================================== TAB 2
with tab2:
    st.subheader("Dynamic Progressive Forecast Engine (H1 → H2 → H3)")
    st.caption(
        f"Target: ln(M6+1), inverted to raw CCU. Same {int(test_size * 100)}% hold-out for every model/horizon. "
        "Metrics are on the raw CCU scale."
    )

    best = res.sort_values("Accuracy %", ascending=False).iloc[0]
    b = st.columns(3)
    b[0].metric("Best model overall", f"{best.Model} · {best.Horizon}")
    b[1].metric("Best accuracy", f"{best['Accuracy %']:.1f}%")
    same_model = res[res.Model == best.Model].set_index("Horizon")["Accuracy %"]
    b[2].metric("H1 → H3 gain (best model)", f"{same_model['H3'] - same_model['H1']:+.1f} pts")

    show = res.copy()
    show["Horizon"] = show["Horizon"].map(HORIZON_LABELS)
    st.markdown("**Model comparison**")
    st.dataframe(
        show.style.format(
            {"MAE": "{:,.2f}", "RMSE": "{:,.2f}", "MAPE": "{:,.2f}", "Accuracy %": "{:,.2f}", "dA %": "{:+,.2f}"},
            na_rep="-",
        ).background_gradient(subset=["Accuracy %"], cmap="Greens"),
        width="stretch",
        hide_index=True,
    )
    st.caption("dA % = accuracy gain versus the previous horizon (H2 vs H1, H3 vs H2).")

    c1, c2 = st.columns(2)
    with c1:
        fig = px.bar(
            res, x="Model", y="Accuracy %", color="Horizon", barmode="group",
            color_discrete_sequence=PALETTE, text=res["Accuracy %"].round(1),
            title="Accuracy % across horizons",
        )
        fig.update_layout(height=420, yaxis_range=[0, 100], margin=dict(t=50))
        st.plotly_chart(fig, width="stretch")
    with c2:
        s1, s2 = st.columns(2)
        sel_m = s1.selectbox("Model", core.MODELS, index=core.MODELS.index(best.Model), key="sc_m")
        sel_h = s2.selectbox("Horizon", core.HORIZONS, index=core.HORIZONS.index(best.Horizon), key="sc_h")
        p = rb.predictions.query("Model == @sel_m and Horizon == @sel_h").copy()
        p["Volume tier"] = p["tier"].map({1: "High", 0: "Low"})
        p["actual_p1"] = p["actual"].clip(lower=0) + 1
        p["pred_p1"] = p["predicted"].clip(lower=0) + 1
        fig = px.scatter(
            p, x="actual_p1", y="pred_p1", color="Volume tier", hover_data=["genre"],
            log_x=True, log_y=True, opacity=0.7, color_discrete_sequence=PALETTE,
            labels={"actual_p1": "Actual M6 CCU (+1, log)", "pred_p1": "Predicted M6 CCU (+1, log)"},
            title=f"Actual vs predicted · {sel_m} · {sel_h}",
        )
        lim = [p[["actual_p1", "pred_p1"]].min().min(), p[["actual_p1", "pred_p1"]].max().max()]
        fig.add_trace(go.Scatter(x=lim, y=lim, mode="lines", line=dict(dash="dash", color="#888"), name="Perfect fit"))
        fig.update_layout(height=380, margin=dict(t=50))
        st.plotly_chart(fig, width="stretch")
    render_glossary("forecast")

# ================================================================== TAB 3
with tab3:
    st.subheader("Survival Analysis & Stagnancy Detection")
    st.caption("Event = CCU drops below τ = max(10, 5% of M1) in any of months 1-6 (otherwise right-censored at 6).")
    km = sb.km_data
    ev = st.columns(3)
    ev[0].metric("Games hitting inactive event", f"{int(km.event.sum()):,} ({km.event.mean() * 100:.1f}%)")
    ev[1].metric("Cox PH C-index", f"{sb.cox_cindex:.3f}")
    ev[2].metric(
        "RSF C-index / IBS",
        f"{sb.rsf_cindex:.3f} / {sb.ibs:.3f}" if sb.rsf_cindex is not None and sb.ibs is not None
        else (f"{sb.rsf_cindex:.3f} / n/a" if sb.rsf_cindex is not None else "n/a"),
    )
    for n in sb.notes:
        st.warning(n)

    strat = st.radio("Kaplan-Meier stratified by", ["Volume tier", "Genre", "Genre × tier"], horizontal=True)
    if strat == "Volume tier":
        groups = {("High volume" if t == 1 else "Low volume"): km[km.tier == t] for t in (1, 0)}
    elif strat == "Genre":
        groups = {g: km[km.genre == g] for g in core.GENRES}
    else:
        groups = {
            f"{g} · {'High' if t else 'Low'}": km[(km.genre == g) & (km.tier == t)]
            for g in core.GENRES for t in (1, 0)
        }
    fig = go.Figure()
    for i, (name, sub_df) in enumerate(groups.items()):
        if len(sub_df) < 5:
            continue
        c = core.km_curve(sub_df["T"], sub_df["event"])
        fig.add_trace(
            go.Scatter(
                x=c.month, y=c.S, mode="lines+markers", name=f"{name} (n={len(sub_df)})",
                line=dict(
                    shape="hv",
                    color=PALETTE[i % len(PALETTE)],
                    dash="dot" if strat == "Genre × tier" and "Low" in name else "solid",
                ),
            )
        )
    fig.update_layout(
        height=420, xaxis_title="Month since launch", yaxis_title="Survival probability S(t)",
        yaxis_range=[0, 1.02], margin=dict(t=30),
    )
    st.plotly_chart(fig, width="stretch")

    c1, c2 = st.columns([1.2, 1])
    with c1:
        st.markdown("**Cox proportional hazards**")
        cs = sb.cox_summary.copy()
        cs["Significant (p<0.05)"] = np.where(cs["p-value"] < 0.05, "✓", "")
        st.dataframe(
            cs.style.format(
                {"Hazard Ratio": "{:.3f}", "HR lower 95%": "{:.3f}", "HR upper 95%": "{:.3f}", "p-value": "{:.4f}"}
            ),
            width="stretch",
            height=420,
        )
        ref_genre = sorted(core.GENRES)[0] if getattr(core, "GENRES", None) else "Action_Roguelike"
        st.caption(
            "HR > 1 = higher risk of going inactive. Continuous covariates (including `discount_count` and "
            "`max_discount_pct` derived from `price_history`, plus `update_count` from `patch_dates`) are z-scored "
            f"(HR per +1 SD); genre dummies are relative to {ref_genre}."
        )
    with c2:
        tstar = core.stagnancy_horizon(df)
        sd_ = pd.DataFrame({"genre": df.genre, "Stagnancy month t*": tstar})
        fig = px.box(
            sd_, x="genre", y="Stagnancy month t*", color="genre", points="all",
            color_discrete_sequence=PALETTE, title="Stagnancy horizon t* by genre",
        )
        fig.update_layout(
            height=340, showlegend=False, margin=dict(t=50), xaxis_title=None,
            yaxis=dict(dtick=1, range=[1.5, 6.5]),
        )
        st.plotly_chart(fig, width="stretch")
        med = sd_.groupby("genre")["Stagnancy month t*"].agg(["median", "mean"]).round(2)
        st.dataframe(med.rename(columns={"median": "Median t*", "mean": "Mean t*"}), width="stretch")
    render_glossary("survival")

# ================================================================== TAB 4
with tab4:
    st.subheader("Single-Game Simulator & Prescriptive Business Advisor")
    best_h3 = res[res.Horizon == "H3"].sort_values("Accuracy %", ascending=False).iloc[0].Model
    i1, i2, i3 = st.columns(3)
    with i1:
        genre = st.selectbox("Genre", core.GENRES)
        m1 = st.number_input("Month 1 CCU (M1)", 1, 10_000_000, 500, 10)
        m2 = st.number_input("Month 2 CCU (M2)", 0, 10_000_000, 320, 10)
        m3 = st.number_input("Month 3 CCU (M3)", 0, 10_000_000, 240, 10)
    with i2:
        price = st.number_input("Base Price (USD)", 0.0, 200.0, 14.99, 0.5)
        if price == 0.0:
            disc_cnt = 0
            max_disc = 0
            st.slider(
                "Discounts in first 3 months", 0, 5, 0, disabled=True,
                help="Free-to-play games ($0.00) cannot have percentage discounts.",
            )
            st.slider(
                "Max discount % offered", 0, 90, 0, 5, disabled=True,
                help="Free-to-play games ($0.00) cannot have percentage discounts.",
            )
        else:
            disc_cnt = st.slider("Discounts in first 3 months", 0, 5, 0)
            if disc_cnt == 0:
                max_disc = 0
                st.slider(
                    "Max discount % offered", 0, 90, 0, 5, disabled=True,
                    help="Set 'Discounts in first 3 months' > 0 to adjust discount percentage.",
                )
            else:
                max_disc = st.slider("Max discount % offered", 5, 90, 20, 5)
    with i3:
        dlc = st.slider("DLC count", 0, 10, 0)
        upd = st.slider("Patches in first 3 months", 0, 20, 0)
        pos = st.slider("Positive reviews %", 0, 100, 75)
        model = st.selectbox("Forecast model (H3)", core.MODELS, index=core.MODELS.index(best_h3))

    game = pd.DataFrame([{
        "app_id": 0,
        "game_name": "Simulated game",
        "genre": genre,
        "ccu_history": f"{m1};{m2};{m3}",
        "price_usd": price,
        "discount_count": disc_cnt,
        "max_discount_pct": float(max_disc),
        "dlc_count": dlc,
        "update_count": upd,
        "positive_review_pct": pos,
    }])
    m6_hat = max(0.0, float(core.predict_m6(rb, game, model, "H3")[0]))
    drop = core.drop_pct(m1, m6_hat)
    tier = int(core.assign_tier(game, rb.ref).iloc[0])
    pmed = rb.ref.price_median.get(genre, price)
    curve = core.survival_curve(sb, game)

    st.divider()
    k = st.columns(4)
    k[0].metric("Predicted Month-6 CCU", f"{m6_hat:,.0f}")
    k[1].metric("Expected drop-off (M1 → M6)", f"{drop:.1f}%")
    k[2].metric("P(still viable at M6), Cox", f"{curve['Cox PH'].iloc[-1] * 100:.1f}%")
    k[3].metric(
        "Volume tier", "High" if tier else "Low",
        help=f"Genre median M1 = {rb.ref.m1_median.get(genre, float('nan')):,.0f}; genre median price = ${pmed:.2f}",
    )

    ch1, ch2 = st.columns(2)
    with ch1:
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(x=[1, 2, 3], y=[m1, m2, m3], mode="lines+markers", name="Observed", line=dict(color=PALETTE[0]))
        )
        fig.add_trace(
            go.Scatter(
                x=[3, 6], y=[m3, m6_hat], mode="lines+markers", name="Forecast",
                line=dict(color=PALETTE[1], dash="dash"), marker=dict(symbol="diamond", size=10),
            )
        )
        fig.update_layout(
            title="CCU trajectory", height=340, xaxis=dict(title="Month", dtick=1),
            yaxis_title="CCU", margin=dict(t=50),
        )
        st.plotly_chart(fig, width="stretch")
    with ch2:
        fig = go.Figure()
        for i, col in enumerate([c for c in curve.columns if c != "month"]):
            fig.add_trace(
                go.Scatter(
                    x=curve.month, y=curve[col], mode="lines+markers", name=col,
                    line=dict(shape="hv", color=PALETTE[i]),
                )
            )
        fig.update_layout(
            title="Survival probability S(t)", height=340, xaxis=dict(title="Month", dtick=1),
            yaxis=dict(title="S(t)", range=[0, 1.02]), margin=dict(t=50),
        )
        st.plotly_chart(fig, width="stretch")

    surv6 = float(curve["Cox PH"].iloc[-1])
    adv = core.build_advice(
        {
            "genre": genre,
            "m1": m1,
            "m2": m2,
            "m3": m3,
            "price": price,
            "dlc": dlc,
            "upd": upd,
            "pos": pos,
            "disc_cnt": disc_cnt,
            "max_disc": float(max_disc),
        },
        m6_hat,
        rb.ref,
        tier,
        surv6,
    )

    if adv is not None:
        st.markdown(f"### Health check vs. a typical {genre.replace('_', ' ')} game")
        st.dataframe(pd.DataFrame(adv["snapshot"]), width="stretch", hide_index=True)

        st.markdown("### Recommended strategy")
        card(adv["primary"])

        if adv.get("signals"):
            st.markdown("#### Also worth checking")
            st.caption("Extra observations from your numbers. They add detail but do not change the strategy above.")
            icon = {"risk": "🔴", "watch": "🟡", "good": "🟢"}
            for sig in adv["signals"]:
                st.markdown(f"{icon.get(sig['level'], '•')} {esc(sig['text'])}")
    else:
        st.warning("Prescriptive advice could not be generated for these inputs.")

    st.divider()
    with st.expander("Batch scoring: upload a CSV of games with Month 1-3 data"):
        st.caption(
            "Needs: " + ", ".join(core.REQUIRED_COLS)
            + ". `ccu_history` only needs the first 3 months (e.g. `500;320;240`). `patch_dates` and `price_history` are parsed automatically."
        )
        bf = st.file_uploader("Games to score", type=["csv"], key="batch")
        if bf is not None:
            try:
                bdf, bmsgs = core.validate_dataset(pd.read_csv(bf), need_m6=False)
                for m in bmsgs:
                    st.info(m)
                scored = core.score_games(bdf, rb, sb, model)
                display_cols = [
                    "app_id", "game_name", "genre", "ccu_history", "price_usd", "discount_count",
                    "update_count", "m6_ccu_pred", "drop_pct_pred", "survival_prob_m6",
                    "strategy", "priority", "recommended_action", "first_step", "also_check",
                ]
                st.dataframe(scored[display_cols], width="stretch", height=320)
                st.download_button(
                    "Download scored CSV",
                    scored.to_csv(index=False).encode(),
                    "scored_games.csv",
                    "text/csv",
                )
            except Exception as e:
                st.error(f"Could not score this file: {e}")
    render_glossary("advisor")
