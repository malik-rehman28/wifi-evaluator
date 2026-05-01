import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from data_pipeline import load_and_clean_data, train_rf_model, train_arima_model, run_anova_test

# ──────────────────────────────────────────────────────────────────────
#  PAGE CONFIG
# ──────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Campus Wi-Fi Intelligence",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

TASK_REQUIREMENTS = {
    "Basic Browsing / Email":          5,
    "Online Exam (Canvas / Zoom)":    15,
    "Video Call / Teams Meeting":     10,
    "Download Large Dataset / File":  40,
    "Upload Assignment":               8,
}

DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

# ──────────────────────────────────────────────────────────────────────
#  GLOBAL CSS
# ──────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Mono:wght@400;500&family=DM+Sans:wght@400;500;600&display=swap');

html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background: #060b14; color: #dce8f5; }
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 0 2.2rem 3rem; max-width: 1300px; }

[data-testid="stSidebar"] { background: #090f1c !important; border-right: 1px solid #13233d; }
[data-testid="stSidebar"] * { color: #94a3b8 !important; }

.hero {
    background: linear-gradient(160deg, #081428 0%, #0a1e3d 50%, #060f22 100%);
    border-bottom: 1px solid #13233d;
    padding: 2.5rem 2.2rem 1.8rem;
    margin: 0 -2.2rem 2rem;
}
.hero-title {
    font-family:'Syne',sans-serif;font-size:2.4rem;font-weight:800;
    background:linear-gradient(100deg,#7dd3fc 0%,#a5b4fc 60%,#38bdf8 100%);
    -webkit-background-clip:text;-webkit-text-fill-color:transparent;
    margin:0 0 .3rem;letter-spacing:-.02em;
}
.hero-tag { color:#4d7fa8;font-size:.85rem;font-family:'DM Mono',monospace; }

.stTabs [data-baseweb="tab-list"] { gap:4px;background:transparent;border-bottom:1px solid #13233d; }
.stTabs [data-baseweb="tab"] { background:transparent;border:none;color:#4d7fa8;font-weight:500;font-size:13.5px;padding:8px 18px;border-radius:8px 8px 0 0; }
.stTabs [aria-selected="true"] { background:#0d1f3c !important;color:#7dd3fc !important;border-bottom:2px solid #38bdf8 !important; }

.kpi-row { display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-bottom:1.6rem; }
.kpi { background:#0b1a30;border:1px solid #13233d;border-radius:12px;padding:1.1rem 1.2rem;text-align:center; }
.kpi-val { font-family:'Syne',sans-serif;font-size:1.9rem;font-weight:700;color:#38bdf8; }
.kpi-lbl { font-size:.72rem;color:#4d7fa8;text-transform:uppercase;letter-spacing:.08em;margin-top:3px; }

.cmp-card { background:#0b1a30;border:1px solid #13233d;border-radius:12px;padding:1rem 1.2rem;text-align:center; }

.pill { display:inline-block;padding:3px 11px;border-radius:99px;font-size:.75rem;font-weight:600; }
.p-blue  { background:rgba(56,189,248,.1);color:#38bdf8;border:1px solid rgba(56,189,248,.25); }
.p-green { background:rgba(74,222,128,.1);color:#4ade80;border:1px solid rgba(74,222,128,.25); }
.p-red   { background:rgba(248,113,113,.1);color:#f87171;border:1px solid rgba(248,113,113,.25); }
.p-amber { background:rgba(250,204,21,.1); color:#facc15;border:1px solid rgba(250,204,21,.25); }

.sh { font-family:'Syne',sans-serif;font-size:1.05rem;font-weight:700;color:#dce8f5;
      border-left:3px solid #38bdf8;padding-left:12px;margin:1.6rem 0 .8rem; }
</style>
""", unsafe_allow_html=True)

plt.rcParams.update({
    "figure.facecolor": "#060b14", "axes.facecolor": "#0b1a30",
    "axes.edgecolor": "#13233d",   "axes.labelcolor": "#94a3b8",
    "text.color": "#dce8f5",       "xtick.color": "#4d7fa8",
    "ytick.color": "#4d7fa8",      "grid.color": "#13233d",
    "grid.linewidth": 0.5,         "axes.titlesize": 11,
    "axes.titleweight": "600",     "axes.titlecolor": "#dce8f5",
})

# ──────────────────────────────────────────────────────────────────────
#  CACHED LOADERS
# ──────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Loading data…")
def get_data():
    return load_and_clean_data()

@st.cache_resource(show_spinner="Training Random Forest…")
def get_rf(_df):
    return train_rf_model(_df)

@st.cache_resource(show_spinner="Fitting ARIMA…")
def get_arima(_df):
    return train_arima_model(_df)

@st.cache_data(show_spinner=False)
def get_anova(_df):
    return run_anova_test(_df)

# ──────────────────────────────────────────────────────────────────────
#  LOAD
# ──────────────────────────────────────────────────────────────────────
try:
    df = get_data()
except FileNotFoundError:
    st.error("**wifi_data.csv not found.** Place it in the same folder and restart.")
    st.stop()
except Exception as e:
    st.error(f"**Data error:** {e}")
    st.stop()

rf_model, rf_columns = get_rf(df)
arima_model          = get_arima(df)
f_stat, p_value      = get_anova(df)
locations_list       = sorted(df["Location"].unique().tolist())

# ──────────────────────────────────────────────────────────────────────
#  HELPERS
# ──────────────────────────────────────────────────────────────────────
def predict_speed(location, hour, day):
    is_peak = 1 if 8 <= hour <= 16 else 0
    row = pd.DataFrame({
        "Hour_of_Day": [hour], "Day_of_Week": [day],
        "Is_Peak_Hour": [is_peak], "Location": [location]
    })
    row_enc = pd.get_dummies(row).reindex(columns=rf_columns, fill_value=0)
    return float(rf_model.predict(row_enc)[0])

def predict_all(hour, day):
    return {loc: predict_speed(loc, hour, day) for loc in locations_list}

def draw_gauge(speed, max_speed=100):
    fig, ax = plt.subplots(figsize=(3.5, 2.2), subplot_kw=dict(aspect="equal"))
    fig.patch.set_facecolor("#0b1a30")
    ax.set_facecolor("#0b1a30")
    for lo, hi, col in [(0,33,"#f87171"),(33,66,"#facc15"),(66,100,"#4ade80")]:
        t0 = np.pi + (0 - np.pi) * lo  / 100
        t1 = np.pi + (0 - np.pi) * hi  / 100
        theta = np.linspace(t0, t1, 50)
        ax.plot(np.cos(theta), np.sin(theta), lw=14, color=col, solid_capstyle="butt", alpha=0.25)
    pct   = min(speed, max_speed) / max_speed
    angle = np.pi + (0 - np.pi) * pct
    ax.plot([0, 0.72 * np.cos(angle)], [0, 0.72 * np.sin(angle)],
            color="#38bdf8", lw=3, solid_capstyle="round")
    ax.add_patch(plt.Circle((0,0), 0.07, color="#060b14", zorder=5))
    ax.add_patch(plt.Circle((0,0), 0.05, color="#38bdf8", zorder=6))
    col = "#4ade80" if speed >= 33 else ("#facc15" if speed >= 15 else "#f87171")
    ax.text(0, -0.28, f"{speed:.1f}", ha="center", va="center",
            fontsize=20, fontweight="700", color=col)
    ax.text(0, -0.52, "Mbps", ha="center", va="center", fontsize=9, color="#4d7fa8")
    ax.set_xlim(-1.1,1.1); ax.set_ylim(-0.65,1.1); ax.axis("off")
    plt.tight_layout(pad=0)
    return fig

def cmp_color(s):
    return "#4ade80" if s >= 15 else ("#facc15" if s >= 5 else "#f87171")

# ──────────────────────────────────────────────────────────────────────
#  SIDEBAR
# ──────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🎛️ Live Controls")
    st.caption("Every chart updates instantly as you change these.")
    st.markdown("---")
    sb_task = st.selectbox("Task", list(TASK_REQUIREMENTS.keys()))
    sb_day  = st.selectbox("Day of week", range(7), format_func=lambda x: DAYS[x])
    sb_hour = st.slider("Hour of day", 0, 23, 14, format="%02d:00")
    sb_loc  = st.selectbox("Focus location (gauge)", locations_list)
    st.markdown("---")
    st.markdown("### ⚖️ Compare Two Zones")
    cmp_a = st.selectbox("Location A", locations_list, index=0)
    cmp_b = st.selectbox("Location B", locations_list, index=min(1, len(locations_list)-1))
    st.markdown("---")
    st.markdown("### 📅 Week Planner Task")
    planner_task = st.selectbox("Task for planner", list(TASK_REQUIREMENTS.keys()), key="pt")

# ──────────────────────────────────────────────────────────────────────
#  LIVE PREDICTIONS
# ──────────────────────────────────────────────────────────────────────
live_scores  = predict_all(sb_hour, sb_day)
live_best    = max(live_scores, key=live_scores.get)
live_focused = live_scores[sb_loc]
avg_speed    = df["Download_Mbps"].mean()

# ──────────────────────────────────────────────────────────────────────
#  HERO
# ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <div class="hero-title">📡 Campus Wi-Fi Intelligence</div>
  <div class="hero-tag">Malik Abdul Rehman &amp; Muhammad Abdullah &nbsp;·&nbsp; DS-211 &nbsp;·&nbsp; Random Forest · ARIMA · ANOVA</div>
</div>
""", unsafe_allow_html=True)

# KPI row
st.markdown(f"""
<div class="kpi-row">
  <div class="kpi"><div class="kpi-val">{len(df):,}</div><div class="kpi-lbl">Total readings</div></div>
  <div class="kpi"><div class="kpi-val">{len(locations_list)}</div><div class="kpi-lbl">Campus zones</div></div>
  <div class="kpi"><div class="kpi-val">{avg_speed:.1f}</div><div class="kpi-lbl">Avg Mbps (all time)</div></div>
  <div class="kpi"><div class="kpi-val" style="font-size:1.2rem">{live_best}</div><div class="kpi-lbl">Best now · {DAYS[sb_day]} {sb_hour:02d}:00</div></div>
</div>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────────────────────────────
#  TABS
# ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🤖 Live Predictor", "📅 Week Planner",
    "⚖️ Compare Zones",  "📊 Analytics", "🔬 Model Info"
])

# ══ TAB 1 — LIVE PREDICTOR ══
with tab1:
    st.markdown('<div class="sh">Live Speed Prediction</div>', unsafe_allow_html=True)
    st.caption("Adjust the sidebar controls — every chart updates instantly, no button needed.")

    req_speed = TASK_REQUIREMENTS[sb_task]
    is_peak   = 1 if 8 <= sb_hour <= 16 else 0
    time_tag  = f"{'Peak' if is_peak else 'Off-peak'} · {DAYS[sb_day]} {sb_hour:02d}:00"
    st.markdown(f"""
    <span class="pill p-{'red' if is_peak else 'green'}">{time_tag}</span>&nbsp;
    <span class="pill p-blue">Need ≥ {req_speed} Mbps for {sb_task}</span>
    """, unsafe_allow_html=True)

    g_col, b_col = st.columns([1, 2])
    with g_col:
        st.markdown(f"**{sb_loc}** — speed gauge")
        st.pyplot(draw_gauge(live_focused), use_container_width=True)
        verdict  = ("✅ Good to go" if live_focused >= req_speed
                    else "⚠️ Might struggle" if live_focused >= req_speed * 0.6
                    else "❌ Too slow for this task")
        pill_cls = "p-green" if live_focused >= req_speed else ("p-amber" if live_focused >= req_speed * 0.6 else "p-red")
        st.markdown(f'<span class="pill {pill_cls}">{verdict}</span>', unsafe_allow_html=True)

    with b_col:
        st.markdown("**All zones ranked right now**")
        ranked  = sorted(live_scores.items(), key=lambda x: x[1], reverse=True)
        locs_r  = [r[0] for r in ranked]
        spds_r  = [r[1] for r in ranked]
        clrs    = ["#38bdf8" if l == sb_loc else ("#4ade80" if s >= req_speed else "#f87171")
                   for l, s in ranked]
        fig_bar, ax_bar = plt.subplots(figsize=(7, max(2.5, len(locs_r) * 0.55)))
        ax_bar.barh(locs_r, spds_r, color=clrs, edgecolor="none", height=0.6)
        ax_bar.axvline(req_speed, color="#facc15", lw=1.3, ls="--", label=f"Required ({req_speed} Mbps)")
        ax_bar.set_xlabel("Predicted Mbps")
        ax_bar.set_title(f"Predicted speeds — {DAYS[sb_day]} {sb_hour:02d}:00")
        ax_bar.legend(fontsize=9, facecolor="#0b1a30", edgecolor="#13233d")
        ax_bar.invert_yaxis(); ax_bar.grid(axis="x", alpha=0.35)
        plt.tight_layout(); st.pyplot(fig_bar, use_container_width=True)

    st.markdown('<div class="sh">Speed Throughout the Day</div>', unsafe_allow_html=True)
    h24    = list(range(24))
    spd_24 = [predict_speed(sb_loc, h, sb_day) for h in h24]
    fig_l, ax_l = plt.subplots(figsize=(11, 3))
    ax_l.fill_between(h24, spd_24, alpha=0.18, color="#38bdf8")
    ax_l.plot(h24, spd_24, color="#38bdf8", lw=2.2)
    ax_l.axvline(sb_hour, color="#facc15", lw=1.5, ls="--", label=f"Selected: {sb_hour:02d}:00")
    ax_l.axhline(req_speed, color="#f87171", lw=1.2, ls=":", label=f"Required ({req_speed} Mbps)")
    ax_l.fill_betweenx([0, req_speed], 0, 23, alpha=0.04, color="#f87171")
    ax_l.set_xlim(0,23); ax_l.set_xlabel("Hour"); ax_l.set_ylabel("Predicted Mbps")
    ax_l.set_title(f"{sb_loc} — {DAYS[sb_day]} speed profile")
    ax_l.legend(fontsize=9, facecolor="#0b1a30", edgecolor="#13233d")
    ax_l.grid(alpha=0.3); plt.tight_layout()
    st.pyplot(fig_l, use_container_width=True)

# ══ TAB 2 — WEEK PLANNER ══
with tab2:
    st.markdown('<div class="sh">Best Time & Place — Full Week</div>', unsafe_allow_html=True)
    p_req = TASK_REQUIREMENTS[planner_task]
    st.caption(f"Showing best location for **{planner_task}** (need ≥ {p_req} Mbps) across the whole week.")

    plan_rows = []
    for day_i in range(7):
        for hr in range(24):
            sc  = predict_all(hr, day_i)
            bl  = max(sc, key=sc.get)
            bs  = sc[bl]
            plan_rows.append({"Day": DAYS[day_i], "Hour": hr, "Best Location": bl,
                               "Speed": bs, "OK": bs >= p_req})
    plan_df = pd.DataFrame(plan_rows)

    heat_plan = plan_df.pivot(index="Day", columns="Hour", values="Speed").reindex(DAYS)
    fig_p, ax_p = plt.subplots(figsize=(14, 3.5))
    sns.heatmap(heat_plan, cmap="RdYlGn", ax=ax_p, linewidths=0.3, linecolor="#060b14",
                cbar_kws={"label":"Best Mbps","shrink":.7}, vmin=0, vmax=50)
    ax_p.set_xlabel("Hour of day"); ax_p.set_ylabel("")
    ax_p.set_title(f"Best achievable speed per time slot — {planner_task}")
    plt.tight_layout(); st.pyplot(fig_p, use_container_width=True)

    st.markdown('<div class="sh">✅ Slots Where Speed Is Sufficient</div>', unsafe_allow_html=True)
    good = plan_df[plan_df["OK"]].copy()
    good["Time"]        = good["Hour"].apply(lambda h: f"{h:02d}:00")
    good["Speed (Mbps)"] = good["Speed"].round(1)
    if len(good):
        st.dataframe(good[["Day","Time","Best Location","Speed (Mbps)"]].reset_index(drop=True),
                     use_container_width=True, height=280)
    else:
        st.warning(f"No slot meets {p_req} Mbps. The campus may not reliably support **{planner_task}**.")

# ══ TAB 3 — COMPARE ZONES ══
with tab3:
    st.markdown('<div class="sh">Head-to-Head Location Comparison</div>', unsafe_allow_html=True)
    st.caption(f"Comparing **{cmp_a}** vs **{cmp_b}** at {DAYS[sb_day]} {sb_hour:02d}:00 — sidebar controls apply.")

    sp_a = predict_speed(cmp_a, sb_hour, sb_day)
    sp_b = predict_speed(cmp_b, sb_hour, sb_day)

    ca, vs_col, cb = st.columns([2, .5, 2])
    with ca:
        st.markdown(f"""
        <div class="cmp-card">
          <div style="color:#7dd3fc;font-size:.72rem;text-transform:uppercase;letter-spacing:.08em;margin-bottom:.5rem">Location A</div>
          <div style="font-family:Syne;font-size:1.2rem;font-weight:700;color:#dce8f5;margin-bottom:.5rem">{cmp_a}</div>
          <div style="font-family:Syne;font-size:1.6rem;font-weight:700;color:{cmp_color(sp_a)}">{sp_a:.1f} Mbps</div>
        </div>""", unsafe_allow_html=True)
    with vs_col:
        st.markdown("<div style='text-align:center;padding-top:2.2rem;font-family:Syne;font-size:1.2rem;font-weight:700;color:#4d7fa8'>vs</div>", unsafe_allow_html=True)
    with cb:
        st.markdown(f"""
        <div class="cmp-card">
          <div style="color:#a5b4fc;font-size:.72rem;text-transform:uppercase;letter-spacing:.08em;margin-bottom:.5rem">Location B</div>
          <div style="font-family:Syne;font-size:1.2rem;font-weight:700;color:#dce8f5;margin-bottom:.5rem">{cmp_b}</div>
          <div style="font-family:Syne;font-size:1.6rem;font-weight:700;color:{cmp_color(sp_b)}">{sp_b:.1f} Mbps</div>
        </div>""", unsafe_allow_html=True)

    winner = cmp_a if sp_a >= sp_b else cmp_b
    st.markdown(f"<br><span class='pill p-green'>🏆 {winner} wins by {abs(sp_a-sp_b):.1f} Mbps right now</span>", unsafe_allow_html=True)

    st.markdown('<div class="sh">24-Hour Speed Profile</div>', unsafe_allow_html=True)
    h24    = list(range(24))
    sp_a24 = [predict_speed(cmp_a, h, sb_day) for h in h24]
    sp_b24 = [predict_speed(cmp_b, h, sb_day) for h in h24]
    fig_c, ax_c = plt.subplots(figsize=(11, 3.5))
    ax_c.plot(h24, sp_a24, color="#38bdf8", lw=2.2, label=cmp_a)
    ax_c.plot(h24, sp_b24, color="#a5b4fc", lw=2.2, ls="--", label=cmp_b)
    ax_c.fill_between(h24, sp_a24, sp_b24, alpha=0.07, color="#38bdf8")
    ax_c.axvline(sb_hour, color="#facc15", lw=1.3, ls=":", label=f"Now ({sb_hour:02d}:00)")
    ax_c.set_xlabel("Hour"); ax_c.set_ylabel("Predicted Mbps")
    ax_c.set_title(f"24-hour comparison — {DAYS[sb_day]}")
    ax_c.legend(fontsize=9, facecolor="#0b1a30", edgecolor="#13233d")
    ax_c.grid(alpha=0.3); ax_c.set_xlim(0,23); plt.tight_layout()
    st.pyplot(fig_c, use_container_width=True)

    st.markdown('<div class="sh">Task Suitability Right Now</div>', unsafe_allow_html=True)
    rows = [{"Task": t,
             f"{cmp_a}": "✅" if sp_a >= r else "❌",
             f"{cmp_b}": "✅" if sp_b >= r else "❌",
             "Need (Mbps)": r}
            for t, r in TASK_REQUIREMENTS.items()]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.markdown('<div class="sh">Historical Distribution</div>', unsafe_allow_html=True)
    fig_bx, ax_bx = plt.subplots(figsize=(7, 3.5))
    data_bx = [df[df["Location"]==cmp_a]["Download_Mbps"].dropna().values,
                df[df["Location"]==cmp_b]["Download_Mbps"].dropna().values]
    bp = ax_bx.boxplot(data_bx, patch_artist=True, widths=0.45,
                       medianprops=dict(color="#facc15", lw=2))
    bp["boxes"][0].set_facecolor("#0d2a4a"); bp["boxes"][0].set_edgecolor("#38bdf8")
    if len(bp["boxes"]) > 1:
        bp["boxes"][1].set_facecolor("#1a1040"); bp["boxes"][1].set_edgecolor("#a5b4fc")
    ax_bx.set_xticks([1,2]); ax_bx.set_xticklabels([cmp_a, cmp_b])
    ax_bx.set_ylabel("Download Speed (Mbps)")
    ax_bx.set_title("Real recorded speeds"); ax_bx.grid(axis="y", alpha=0.3)
    plt.tight_layout(); st.pyplot(fig_bx, use_container_width=True)

# ══ TAB 4 — ANALYTICS ══
with tab4:
    st.markdown('<div class="sh">🗺️ Campus Speed Heatmap</div>', unsafe_allow_html=True)
    heat = df.pivot_table("Download_Mbps", "Location", "Hour_of_Day", "mean")
    fig_h, ax_h = plt.subplots(figsize=(14, max(3, len(heat)*0.65)))
    sns.heatmap(heat, cmap="RdYlGn", annot=True, fmt=".1f", linewidths=0.35,
                linecolor="#060b14", cbar_kws={"label":"Avg Mbps","shrink":.7},
                ax=ax_h, annot_kws={"size":8})
    ax_h.set_xlabel("Hour of day"); ax_h.set_ylabel("")
    ax_h.set_title("Average download speed — Location × Hour")
    plt.tight_layout(); st.pyplot(fig_h, use_container_width=True)

    st.markdown('<div class="sh">📊 ANOVA Validation</div>', unsafe_allow_html=True)
    a1, a2, a3 = st.columns(3)
    vc = "#4ade80" if p_value < 0.05 else "#facc15"
    with a1: st.markdown(f'<div class="kpi"><div class="kpi-val">{p_value:.4f}</div><div class="kpi-lbl">P-value (α=0.05)</div></div>', unsafe_allow_html=True)
    with a2: st.markdown(f'<div class="kpi"><div class="kpi-val">{f_stat:.2f}</div><div class="kpi-lbl">F-statistic</div></div>', unsafe_allow_html=True)
    with a3: st.markdown(f'<div class="kpi"><div class="kpi-val" style="color:{vc};font-size:1.2rem">{"Significant ✅" if p_value<.05 else "Not significant ⚠️"}</div><div class="kpi-lbl">Result</div></div>', unsafe_allow_html=True)
    if p_value < 0.05:
        st.success("**H₀ rejected.** Location significantly affects Wi-Fi speed (p < 0.05).")
    else:
        st.warning("**H₀ not rejected.** Collect more data to detect a significant effect.")

    st.markdown('<div class="sh">Speed Distribution by Zone</div>', unsafe_allow_html=True)
    fig_k, ax_k = plt.subplots(figsize=(11, 3.5))
    palette = sns.color_palette("cool", len(locations_list))
    for i, loc in enumerate(locations_list):
        sub = df[df["Location"]==loc]["Download_Mbps"].dropna()
        if len(sub) > 2:
            sub.plot.kde(ax=ax_k, label=loc, color=palette[i], lw=1.8)
    ax_k.set_xlabel("Mbps"); ax_k.set_ylabel("Density")
    ax_k.set_title("Speed distributions per campus zone")
    ax_k.legend(fontsize=8, facecolor="#0b1a30", edgecolor="#13233d")
    ax_k.grid(alpha=0.3); plt.tight_layout(); st.pyplot(fig_k, use_container_width=True)

    if arima_model:
        st.markdown('<div class="sh">📈 ARIMA Latency Forecast</div>', unsafe_allow_html=True)
        ts = df.groupby("Timestamp")["Latency_ms_estimated"].mean().sort_index()
        fc = arima_model.forecast(steps=12)
        fig_ar, ax_ar = plt.subplots(figsize=(11, 3.2))
        ax_ar.plot(range(len(ts)), ts.values, color="#38bdf8", lw=1.6, label="Historical")
        fx = range(len(ts), len(ts)+12)
        ax_ar.plot(fx, fc, color="#818cf8", lw=2, ls="--", label="12-step forecast")
        ax_ar.fill_between(fx, fc*.9, fc*1.1, color="#818cf8", alpha=0.12, label="±10% band")
        ax_ar.set_xlabel("Time-step"); ax_ar.set_ylabel("Latency (ms, estimated)")
        ax_ar.set_title("ARIMA(1,1,1) latency forecast")
        ax_ar.legend(fontsize=9, facecolor="#0b1a30", edgecolor="#13233d")
        ax_ar.grid(alpha=0.3); plt.tight_layout(); st.pyplot(fig_ar, use_container_width=True)

    st.markdown('<div class="sh">🔍 Raw Data Explorer</div>', unsafe_allow_html=True)
    filter_loc = st.multiselect("Filter by location", locations_list, default=locations_list)
    hr_range   = st.slider("Hour range", 0, 23, (0, 23))
    filtered   = df[df["Location"].isin(filter_loc) & df["Hour_of_Day"].between(*hr_range)].copy()
    filtered["Download_Mbps"] = filtered["Download_Mbps"].round(2)
    st.dataframe(
        filtered[["Timestamp","Location","Download_Mbps","Hour_of_Day","Day_of_Week","Is_Peak_Hour"]].reset_index(drop=True),
        use_container_width=True, height=300
    )
    st.caption(f"{len(filtered):,} rows shown")

# ══ TAB 5 — MODEL INFO ══
with tab5:
    st.markdown('<div class="sh">🌲 Feature Importance</div>', unsafe_allow_html=True)
    imps = pd.Series(rf_model.feature_importances_, index=rf_columns).sort_values(ascending=True).tail(15)
    clrs_fi = ["#38bdf8" if v >= imps.quantile(0.75) else "#1a3a5c" for v in imps.values]
    fig_fi, ax_fi = plt.subplots(figsize=(10, max(3, len(imps)*0.5)))
    ax_fi.barh(imps.index, imps.values, color=clrs_fi, edgecolor="none", height=0.6)
    ax_fi.set_xlabel("Importance score")
    ax_fi.set_title("Top features driving speed predictions")
    ax_fi.grid(axis="x", alpha=0.3); plt.tight_layout()
    st.pyplot(fig_fi, use_container_width=True)

    st.markdown('<div class="sh">📋 Model Summary</div>', unsafe_allow_html=True)
    m1, m2 = st.columns(2)
    with m1:
        st.markdown("""
        **Random Forest Regressor**
        - 100 estimators, random_state=42
        - 80/20 train/test split
        - Features: Hour, Day, Peak flag, Location (one-hot)
        - Target: Download speed (Mbps)
        """)
    with m2:
        st.markdown("""
        **ARIMA(1,1,1)**
        - Input: Estimated latency time-series
        - Forecast: 12 steps ahead
        - Latency derived from speed (not measured)

        **One-Way ANOVA**
        - Groups: campus locations
        - Variable tested: Download speed
        - H₀: All zones have equal mean speed
        """)

# Footer
st.markdown("""
<div style="text-align:center;color:#1e3a5f;font-size:.75rem;font-family:'DM Mono',monospace;
            padding:2rem 0 1rem;border-top:1px solid #0d1f3c;margin-top:2rem">
  DS-211 · Campus Wi-Fi Intelligence · Random Forest | ARIMA | ANOVA
</div>
""", unsafe_allow_html=True)