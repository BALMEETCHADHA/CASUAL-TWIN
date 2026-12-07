"""CausalTwin dashboard.   streamlit run app.py"""
import io, os, tempfile
import pandas as pd
import streamlit as st
from causaltwin import run_pipeline, what_if_table, bootstrap_effect, plant, ai4i
import ui

st.set_page_config(page_title="CausalTwin — Causal Digital Twin", page_icon="🧭", layout="wide")
st.markdown(ui.CSS, unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## 🧭 CausalTwin")
    st.caption("Causal AI for root-cause analysis")
    st.divider()
    choice = st.radio("Dataset", ["AI4I 2020 (CNC machines)", "Simulated plant (time-series, drift)"])
    up = st.file_uploader("Upload AI4I-format CSV (optional)", type="csv") if choice.startswith("AI4I") else None
    st.divider()
    ci = st.checkbox("Confidence interval (slower)", value=True)
    step = st.select_slider("Search granularity (%)", [1, 2, 5], value=2)
    st.divider()
    st.caption("Pipeline: ingest → discover → fit → simulate → recommend → explain")


@st.cache_resource(show_spinner="Discovering causal structure and fitting the twin …")
def get_pipeline(name, upload_bytes):
    if name.startswith("AI4I"):
        if upload_bytes is not None:
            f = tempfile.NamedTemporaryFile(delete=False, suffix=".csv"); f.write(upload_bytes); f.close()
            b = ai4i.load(f.name); os.unlink(f.name)
        else:
            b = ai4i.load()
    else:
        b = plant.load()
    return run_pipeline(b)


R = get_pipeline(choice, up.getvalue() if up is not None else None)
spec, twin, naive, ctx, truth = R["spec"], R["twin"], R["naive"], R["ctx"], R["truth"]
base = twin.risk(ctx)
kind = "REAL DATA" if R["real"] else ("UPLOADED DATA" if "Uploaded" in R["note"] else "SIMULATED / SYNTHETIC")

st.markdown(ui.hero([spec.name, f"{len(R['df']):,} records", kind, "PC causal discovery · do-calculus what-ifs"]),
            unsafe_allow_html=True)
st.markdown(f"<div class='sub'>ℹ️ {R['note']}</div>", unsafe_allow_html=True)

t1, t2, t3, t4 = st.tabs(["📊  Overview", "🕸️  Causal graph", "🎛️  What-if simulator", "✅  Recommendation"])

# ------------------------------------------------------------------ 1 overview
with t1:
    c = st.columns(4)
    c[0].markdown(ui.kpi("Records analysed", f"{len(R['df']):,}", "rows in dataset", ui.BLUE), unsafe_allow_html=True)
    c[1].markdown(ui.kpi("Failure rate", f"{R['df'][spec.target].mean():.2%}", "historical", ui.AMBER), unsafe_allow_html=True)
    c[2].markdown(ui.kpi("Causal links found", len(R["edges"]), "stable edges in graph", ui.TEAL), unsafe_allow_html=True)
    c[3].markdown(ui.kpi("Current failure risk", f"{base:.1%}", f"{len(ctx)} units in danger zone", ui.RED), unsafe_allow_html=True)
    left, right = st.columns([1.25, 1])
    with left:
        st.markdown("<div class='sec'>Why causal?</div>", unsafe_allow_html=True)
        st.markdown("<div class='callout'>A normal ML model says <b>“risk is 80%”</b> and ranks correlated features. "
                    "CausalTwin tells you <b>which lever to pull, by how much, and how sure it is</b> — because it models "
                    "what <i>changing</i> a variable does, not just what moves together with failure.</div>", unsafe_allow_html=True)
        st.markdown("<div class='sec'>How it works</div>", unsafe_allow_html=True)
        a, b, c3 = st.columns(3)
        a.markdown(ui.card("STEP 1", "Discover", "PC algorithm learns cause→effect links; graph updates over sliding windows."), unsafe_allow_html=True)
        b.markdown(ui.card("STEP 2", "Simulate", "do(X) counterfactuals predict the failure risk after any change."), unsafe_allow_html=True)
        c3.markdown(ui.card("STEP 3", "Recommend", "Searches for the cheapest intervention that hits your risk target."), unsafe_allow_html=True)
    with right:
        st.plotly_chart(ui.gauge(base, "Current-state failure risk"), width="stretch", config={"displayModeBar": False})
    with st.expander("Preview data"):
        st.dataframe(R["df"].head(50), width="stretch")

# ------------------------------------------------------------------ 2 graph
with t2:
    st.markdown("<div class='sec'>Discovered causal graph</div><div class='sub'>Arrow thickness = bootstrap stability. "
                "Blue nodes are controllable levers; red is the failure.</div>", unsafe_allow_html=True)
    st.plotly_chart(ui.graph_fig(twin, R["conf"]), width="stretch", config={"displayModeBar": False})
    c1, c2 = st.columns([1, 1])
    with c1:
        st.markdown("<div class='sec'>Edges & confidence</div>", unsafe_allow_html=True)
        e = pd.DataFrame([{"cause": a, "→ effect": b, "stability": float(R["conf"].get((a, b), 0))} for a, b in sorted(R["edges"])])
        st.dataframe(e, width="stretch", hide_index=True, column_config={
            "stability": st.column_config.ProgressColumn("stability", min_value=0.0, max_value=1.0, format="percent")})
    with c2:
        st.markdown("<div class='sec'>Dynamic graph: drift</div>", unsafe_allow_html=True)
        d = R["drift"]
        if d["appeared"] or d["disappeared"]:
            st.markdown("<div class='warn'><b>Structure changed over time</b><br>"
                        f"➕ Appeared: {', '.join(f'{a}→{b}' for a, b in d['appeared']) or 'none'}<br>"
                        f"➖ Disappeared: {', '.join(f'{a}→{b}' for a, b in d['disappeared']) or 'none'}</div>", unsafe_allow_html=True)
        else:
            st.markdown("<div class='callout'>No structural change detected across windows — the causal mechanism is stable.</div>", unsafe_allow_html=True)
        st.plotly_chart(ui.heat_fig(R["hist"]), width="stretch", config={"displayModeBar": False})

# ------------------------------------------------------------------ 3 what-if
with t3:
    st.markdown("<div class='sec'>What-if simulator</div><div class='sub'>Change any variable and see the predicted failure risk. "
                "The twin propagates the change through the causal graph; the naive model just edits the feature.</div>", unsafe_allow_html=True)
    cols = st.columns(3); do = {}
    vars_ = [v for v in spec.sensors if v != "type_code"]
    for i, v in enumerate(vars_):
        tag = " 🔧" if v in spec.actuators else ""
        x = cols[i % 3].slider(f"{v}{tag}  (% change)", -50, 50, 0, key=f"s_{v}")
        if x:
            do[v] = x / 100
    new, nv = twin.risk(ctx, do), naive.risk(ctx, do)
    g1, g2 = st.columns(2)
    g1.plotly_chart(ui.gauge(base, "Baseline risk"), width="stretch", config={"displayModeBar": False})
    g2.plotly_chart(ui.gauge(new, "Risk after your change (causal twin)", ref=base), width="stretch", config={"displayModeBar": False})
    m = st.columns(3 if truth else 2)
    m[0].markdown(ui.kpi("Causal twin", f"{new:.1%}", f"{(new - base) * 100:+.1f} pts vs baseline", ui.TEAL), unsafe_allow_html=True)
    m[1].markdown(ui.kpi("Naive ML says", f"{nv:.1%}", "ignores causal structure", ui.AMBER), unsafe_allow_html=True)
    if truth:
        m[2].markdown(ui.kpi("Ground truth", f"{truth(ctx, do):.1%}", "simulator / known rules", ui.BLUE), unsafe_allow_html=True)
    st.markdown("<div class='sec'>Correlation vs intervention — every variable</div>"
                "<div class='sub'>Positive bar = failure risk goes <b>down</b> (safer); negative = risk goes <b>up</b>. "
                "Temperatures are in Kelvin, so a % change is large (5% ≈ 15 K) and sits outside the observed range — "
                "read those bars as indicative.</div>", unsafe_allow_html=True)
    tab = what_if_table(twin, naive, ctx, spec.whatif_pct, truth)
    st.plotly_chart(ui.whatif_fig(tab, spec.whatif_pct), width="stretch", config={"displayModeBar": False})
    st.markdown("<div class='callout'>Where the <b>Naive ML</b> and <b>Causal twin</b> bars disagree, the naive model treated a "
                "correlation as if it were a lever. The twin propagates the change through the causal graph "
                "(e.g. changing air temperature also shifts process temperature).</div>", unsafe_allow_html=True)

# ------------------------------------------------------------------ 4 recommendation
with t4:
    st.markdown("<div class='sec'>Smallest effective intervention</div><div class='sub'>Choose the failure risk you want to reach; "
                "the engine finds the cheapest combination of actuator changes.</div>", unsafe_allow_html=True)
    target = st.slider("Target failure risk", 0.01, 0.50, float(spec.risk_target), 0.01, format="%.2f")
    if st.button("🚀  Find smallest intervention", type="primary"):
        base_, best, single = twin.recommend(ctx, target, step)
        if not best:
            with st.spinner("Target not reachable — finding the closest achievable result …"):
                cdo, ccost, crisk = twin.closest(ctx, step)
            chips = ", ".join(f"<b>{k.replace('_', ' ')} {v:+.0%}</b>" for k, v in cdo.items())
            st.markdown("<div class='warn'><b>Target of "
                        f"{target:.0%} is not reachable</b> with the available levers inside their limits.<br>"
                        f"Closest achievable: {chips} &nbsp;→&nbsp; risk {base:.1%} → <b>{crisk:.1%}</b>. "
                        f"Set the target to about {min(crisk + 0.02, 0.5):.0%} or higher, or widen the actuator limits.</div>",
                        unsafe_allow_html=True)
        else:
            cost, do = best
            after = twin.risk(ctx, do)
            chips = "".join(f"<span class='chg'>{k.replace('_', ' ')} {v:+.0%}</span>" for k, v in do.items())
            st.markdown(f"<div class='rec'><div class='big'>Recommended action</div>{chips}"
                        f"<p style='margin:12px 0 0;color:#334155'>Predicted failure risk falls from <b>{base_:.1%}</b> to "
                        f"<b>{after:.1%}</b> (intervention cost {cost:.0f}).</p></div>", unsafe_allow_html=True)
            l, r = st.columns([1, 1])
            l.plotly_chart(ui.before_after(base_, after, target), width="stretch", config={"displayModeBar": False})
            with r:
                if truth:
                    st.markdown(ui.kpi("Ground-truth check", f"{truth(ctx, do):.1%}", "validates the twin's prediction", ui.BLUE), unsafe_allow_html=True)
                if ci:
                    with st.spinner("Bootstrapping confidence interval …"):
                        lo, med, hi = bootstrap_effect(R["fit_df"], ctx, R["edges"], spec, do)
                    st.markdown(ui.kpi("90% interval of risk reduction", f"{lo*100:.0f}–{hi*100:.0f} pts", f"median {med*100:.0f} pts", ui.TEAL), unsafe_allow_html=True)
                if single:
                    st.markdown(f"<div class='callout'>Best <b>single-lever</b> alternative: "
                                f"{', '.join(f'{k} {v:+.0%}' for k, v in single[1].items())} (cost {single[0]:.0f} vs {cost:.0f}).</div>", unsafe_allow_html=True)
            st.markdown("<div class='sec'>Why this works — causal explanation</div>", unsafe_allow_html=True)
            for k in do:
                paths = twin.explain(k)
                st.markdown(f"<div class='card'><b>{k}</b> acts on failure through:<br>" +
                            "<br>".join(f"<code>{p}</code>" for p in paths or ["no causal path"]) + "</div>", unsafe_allow_html=True)
            tab = what_if_table(twin, naive, ctx, spec.whatif_pct)
            neg = tab[tab.causal_twin.abs() < 1.0]["variable"].tolist()
            if neg:
                st.markdown(f"<div class='callout'><b>Little effect when changed ({spec.whatif_pct:+.0%}):</b> {', '.join(neg)} — "
                            "not worth touching.</div>", unsafe_allow_html=True)
