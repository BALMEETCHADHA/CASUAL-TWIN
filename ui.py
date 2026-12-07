"""UI helpers: styling + Plotly figures for the CausalTwin dashboard."""
import numpy as np
import plotly.graph_objects as go

TEAL, NAVY, RED, AMBER, GREY, BLUE = "#0ea5a4", "#0b1f3a", "#ef4444", "#f59e0b", "#94a3b8", "#3b82f6"
FONT = "Inter, Segoe UI, Roboto, sans-serif"

CSS = f"""
<style>
#MainMenu, footer, header[data-testid="stHeader"] {{visibility:hidden; height:0;}}
.block-container {{padding-top:1.2rem; max-width:1250px;}}
html, body, [class*="css"] {{font-family:{FONT};}}
.hero {{background:linear-gradient(120deg,#0b1f3a 0%,#123a63 55%,#0ea5a4 130%); color:#fff;
  padding:30px 34px; border-radius:18px; margin-bottom:18px; box-shadow:0 10px 30px rgba(11,31,58,.25);}}
.hero h1 {{margin:0; font-size:2.1rem; font-weight:800; letter-spacing:-.5px; color:#fff;}}
.hero p {{margin:8px 0 0; color:#cfe3f3; font-size:1.02rem; max-width:820px;}}
.pill {{display:inline-block; padding:4px 12px; border-radius:999px; font-size:.78rem; font-weight:600;
  margin:12px 8px 0 0; background:rgba(255,255,255,.14); border:1px solid rgba(255,255,255,.25); color:#fff;}}
.kpi {{background:#fff; border-radius:14px; padding:16px 18px; border:1px solid #e5eaf1;
  box-shadow:0 2px 10px rgba(15,23,42,.05); border-left:5px solid var(--c);}}
.kpi .l {{font-size:.78rem; text-transform:uppercase; letter-spacing:.06em; color:#64748b; font-weight:600;}}
.kpi .v {{font-size:2rem; font-weight:800; color:#0f172a; line-height:1.15;}}
.kpi .s {{font-size:.8rem; color:#64748b;}}
.card {{background:#fff; border-radius:14px; padding:18px 20px; border:1px solid #e5eaf1;
  box-shadow:0 2px 10px rgba(15,23,42,.05); height:100%;}}
.step {{font-size:.72rem; font-weight:800; color:{TEAL}; letter-spacing:.08em;}}
.card h4 {{margin:2px 0 6px; font-size:1.02rem; color:#0f172a;}}
.card p {{margin:0; font-size:.88rem; color:#475569;}}
.sec {{font-size:1.25rem; font-weight:800; color:#0b1f3a; margin:18px 0 4px;}}
.sub {{color:#64748b; font-size:.9rem; margin-bottom:10px;}}
.callout {{background:#ecfeff; border:1px solid #a5f3fc; border-left:5px solid {TEAL}; border-radius:12px;
  padding:14px 18px; color:#0f172a; margin:10px 0;}}
.warn {{background:#fff7ed; border:1px solid #fed7aa; border-left:5px solid {AMBER}; border-radius:12px;
  padding:14px 18px; color:#0f172a; margin:10px 0;}}
.rec {{background:linear-gradient(120deg,#ecfdf5,#f0fdfa); border:1px solid #99f6e4; border-radius:16px; padding:22px 26px;}}
.rec .big {{font-size:1.6rem; font-weight:800; color:#0b1f3a;}}
.rec .chg {{display:inline-block; background:{NAVY}; color:#fff; padding:6px 14px; border-radius:10px;
  font-weight:700; margin:6px 8px 0 0;}}
.badge {{display:inline-block; padding:3px 10px; border-radius:8px; font-size:.78rem; font-weight:700;}}
.b-real {{background:#dcfce7; color:#166534;}} .b-syn {{background:#fef3c7; color:#92400e;}}
[data-testid="stSidebar"] {{background:#0b1f3a;}}
[data-testid="stSidebar"] * {{color:#e2ecf6 !important;}}
[data-testid="stSidebar"] .stRadio label p {{color:#e2ecf6 !important;}}
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] * {{color:#0f172a !important;}}
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {{background:#e8f0f8;}}
button[data-baseweb="tab"] {{font-weight:700; font-size:.95rem;}}
</style>
"""


def hero(subtitle_pills):
    pills = "".join(f'<span class="pill">{p}</span>' for p in subtitle_pills)
    return f"""<div class="hero"><h1>🧭 CausalTwin</h1>
<p>A causal digital twin that finds <b>why</b> a system fails — then simulates fixes and recommends the
smallest intervention that prevents it.</p>{pills}</div>"""


def kpi(label, value, sub="", color=TEAL):
    return f'<div class="kpi" style="--c:{color}"><div class="l">{label}</div><div class="v">{value}</div><div class="s">{sub}</div></div>'


def card(step, title, text):
    return f'<div class="card"><div class="step">{step}</div><h4>{title}</h4><p>{text}</p></div>'


def _base(fig, h=360):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=40, b=10), font=dict(family=FONT, size=13, color="#0f172a"),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    return fig


def gauge(value, title, ref=None):
    color = RED if value > .5 else AMBER if value > .15 else TEAL
    fig = go.Figure(go.Indicator(
        mode="gauge+number" + ("+delta" if ref is not None else ""), value=value * 100,
        number={"suffix": "%", "font": {"size": 40}},
        delta={"reference": ref * 100, "suffix": " pts", "increasing": {"color": RED}, "decreasing": {"color": TEAL}} if ref is not None else None,
        title={"text": title, "font": {"size": 15}},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": color, "thickness": .3},
               "steps": [{"range": [0, 15], "color": "#dcfce7"}, {"range": [15, 50], "color": "#fef3c7"},
                         {"range": [50, 100], "color": "#fee2e2"}], "borderwidth": 0}))
    return _base(fig, 250)


def graph_fig(twin, conf):
    spec, G = twin.spec, twin.g
    tiers = {}
    for n in G:
        tiers.setdefault(spec.tiers[n], []).append(n)
    pos = {}
    for t, ns in tiers.items():
        for i, n in enumerate(ns):
            stagger = 0.55 if t % 2 else -0.35          # stagger tiers so edges avoid nodes
            pos[n] = (t * 2.6, -(i - (len(ns) - 1) / 2) * 1.9 + stagger)
    fig = go.Figure()
    for a, b in G.edges:                                 # edges first -> drawn UNDER the nodes
        s = conf.get((a, b), .5)
        (x0, y0), (x1, y1) = pos[a], pos[b]
        xm, ym = x0 + .66 * (x1 - x0), y0 + .66 * (y1 - y0)
        c = f"rgba(11,31,58,{.30 + .55 * s})"
        fig.add_trace(go.Scatter(x=[x0, xm, x1], y=[y0, ym, y1], mode="lines+markers", showlegend=False,
                                 line=dict(width=1 + 3 * s, color=c), hoverinfo="skip",
                                 marker=dict(symbol="arrow", size=[0, 15, 0], angleref="previous", color=c)))
    col = lambda n: RED if n == spec.target else BLUE if n in spec.actuators else GREY
    fig.add_trace(go.Scatter(x=[pos[n][0] for n in G], y=[pos[n][1] for n in G], mode="markers+text",
                             text=[n.replace("_", "<br>") for n in G], textposition="middle center",
                             textfont=dict(color="white", size=11), showlegend=False,
                             marker=dict(size=74, color=[col(n) for n in G], line=dict(color="white", width=2)),
                             hovertext=[f"{n} (tier {spec.tiers[n]})" for n in G], hoverinfo="text"))
    for name, c in (("Failure", RED), ("Actuator (controllable)", BLUE), ("Measured variable", GREY)):
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", marker=dict(size=12, color=c), name=name))
    fig.update_xaxes(visible=False, range=[-1, max(pos[n][0] for n in pos) + 1])
    fig.update_yaxes(visible=False, range=[min(pos[n][1] for n in pos) - 1.3, max(pos[n][1] for n in pos) + 1.3])
    fig.update_layout(showlegend=True, legend=dict(orientation="h", y=-0.02, x=0.5, xanchor="center"))
    return _base(fig, 500)


def whatif_fig(tab, pct):
    fig = go.Figure()
    for col, name, c in (("causal_twin", "Causal twin", TEAL), ("naive_ml", "Naive ML (correlation)", AMBER),
                         ("ground_truth", "Ground truth", NAVY)):
        if col in tab:
            fig.add_trace(go.Bar(x=tab["variable"], y=tab[col], name=name, marker_color=c))
    fig.update_layout(barmode="group", yaxis_title="failure-risk reduction (pts)",
                      title=f"Effect of changing each variable by {pct:+.0%}",
                      legend=dict(orientation="h", y=-0.25, x=0))
    fig.update_yaxes(gridcolor="#e5eaf1")
    fig = _base(fig, 440)
    fig.update_layout(margin=dict(l=10, r=10, t=50, b=90))
    return fig


def heat_fig(hist):
    allE = sorted(set().union(*[E for _, E in hist]))
    M = np.array([[1.0 if e in E else 0.0 for _, E in hist] for e in allE])
    fig = go.Figure(go.Heatmap(z=M, x=[f"W{i+1}" for i in range(len(hist))], y=[f"{a} → {b}" for a, b in allE],
                               colorscale=[[0, "#eef2f7"], [1, TEAL]], showscale=False, xgap=2, ygap=2))
    fig.update_layout(title="When each causal link exists (sliding windows)")
    return _base(fig, max(260, 26 * len(allE) + 90))


def before_after(base, after, target):
    fig = go.Figure(go.Bar(x=["Current risk", "After intervention"], y=[base * 100, after * 100],
                           marker_color=[RED, TEAL], text=[f"{base:.1%}", f"{after:.1%}"], textposition="outside"))
    fig.add_hline(y=target * 100, line_dash="dash", line_color=NAVY, annotation_text=f"target {target:.0%}")
    fig.update_yaxes(range=[0, max(base * 100 * 1.2, 10)], title="failure probability (%)", gridcolor="#e5eaf1")
    return _base(fig, 330)
