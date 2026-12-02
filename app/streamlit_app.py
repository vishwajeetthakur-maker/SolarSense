import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import pydeck as pdk
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
PROC = ROOT / "data/processed"

st.set_page_config(page_title="Indore Solar Forecasting", page_icon="☀️", layout="wide")

# ------------------------------------------------------------------ styling
st.markdown("""
<style>
.block-container {padding-top: 1.2rem; max-width: 1250px;}
.hero {background: linear-gradient(120deg,#0f172a 0%,#1e3a8a 55%,#f59e0b 130%);
       border-radius: 18px; padding: 28px 34px; color: #fff; margin-bottom: 18px;}
.hero h1 {margin:0; font-size: 2.1rem; color:#fff;}
.hero p {margin:6px 0 0; opacity:.88; font-size:1.02rem;}
.kpi {background:#fff; border:1px solid #e2e8f0; border-radius:14px; padding:16px 18px;
      box-shadow:0 1px 3px rgba(15,23,42,.06);}
.kpi .l {font-size:.78rem; color:#64748b; text-transform:uppercase; letter-spacing:.05em;}
.kpi .v {font-size:1.7rem; font-weight:700; color:#0f172a; margin-top:2px;}
.kpi .s {font-size:.8rem; color:#16a34a;}
.badge {display:inline-block; padding:3px 10px; border-radius:99px; font-size:.78rem; font-weight:600;}
.stTabs [data-baseweb="tab"] {font-weight:600; font-size:1rem;}
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load():
    if not (PROC / "suitability_solar.parquet").exists():
        from pipeline import run
        run()
    df = pd.read_parquet(PROC / "suitability_solar.parquet")
    meta = json.loads((PROC / "meta.json").read_text())
    metrics = pd.read_csv(PROC / "model_metrics.csv")
    imp = pd.read_csv(PROC / "feature_importance.csv")
    preds = pd.read_parquet(PROC / "test_predictions.parquet")
    return df, meta, metrics, imp, preds


df, meta, metrics, imp, preds = load()
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def kpi(col, label, value, sub=""):
    col.markdown(f'<div class="kpi"><div class="l">{label}</div><div class="v">{value}</div>'
                 f'<div class="s">{sub}</div></div>', unsafe_allow_html=True)


def nearest_zone(lat, lon):
    d = (df.lat - lat) ** 2 + (df.lon - lon) ** 2
    i = d.idxmin()
    return df.loc[i], float(np.sqrt(d[i]) * 111)


# ------------------------------------------------------------------ header
st.markdown(f"""
<div class="hero"><h1>☀️ Indore Renewable Energy Forecasting System</h1>
<p>Machine-learning solar yield forecasts and suitability mapping across {len(df)} city zones
· Data: {meta['source']}</p></div>""", unsafe_allow_html=True)

c = st.columns(4)
best = df.loc[df.score.idxmax()]
kpi(c[0], "Zones analysed", f"{len(df)}", "Indore city grid")
kpi(c[1], "Best zone", best.zone_id, f"{best.annual_kwh_per_kwp:,.0f} kWh/kWp/yr")
kpi(c[2], "City average yield", f"{df.annual_kwh_per_kwp.mean():,.0f}", "kWh per kWp per year")
kpi(c[3], "Model accuracy (R²)", f"{metrics.R2.max():.3f}", "XGBoost, held-out year")
st.write("")

tab_map, tab_home, tab_model, tab_data = st.tabs(
    ["🗺️ Suitability Map", "🏠 Home Check", "📈 Model Performance", "⬇️ Data"])

# ------------------------------------------------------------------ map tab
with tab_map:
    left, right = st.columns([2.2, 1])
    with left:
        metric = st.radio("Colour zones by", ["Suitability score (0–100)", "Annual kWh per kWp"],
                          horizontal=True)
        col = "score" if metric.startswith("Suit") else "annual_kwh_per_kwp"
        v = df[col]
        norm = (v - v.min()) / (v.max() - v.min() + 1e-9)
        stops = np.array([[254, 240, 138], [245, 158, 11], [220, 38, 38]])  # yellow -> amber -> red
        idx = norm.values * 2
        lo, hi = np.floor(idx).astype(int).clip(0, 1), np.ceil(idx).astype(int).clip(0, 2)
        frac = (idx - lo)[:, None]
        rgb = (stops[lo] * (1 - frac) + stops[hi] * frac).astype(int)
        map_df = df.copy()
        map_df["polygon"] = map_df.polygon.apply(json.loads)
        map_df["fill"] = [[int(r), int(g), int(b), 175] for r, g, b in rgb]
        map_df["kwh"] = map_df.annual_kwh_per_kwp.round(0).astype(int)
        layer = pdk.Layer("PolygonLayer", map_df, get_polygon="polygon", get_fill_color="fill",
                          get_line_color=[255, 255, 255, 120], line_width_min_pixels=1,
                          pickable=True, auto_highlight=True)
        deck = pdk.Deck(layers=[layer], map_style="light",
                        initial_view_state=pdk.ViewState(latitude=22.7196, longitude=75.8577, zoom=10.6, pitch=0),
                        tooltip={"html": "<b>{zone_id}</b><br/>Score: {score}<br/>{kwh} kWh/kWp/yr<br/>Rank #{rank}"})
        st.pydeck_chart(deck, width="stretch")
        st.caption("Yellow = lower yield · Red = highest yield. Hover a zone for details.")
    with right:
        st.subheader("Top 10 zones")
        top = df.sort_values(col, ascending=False).head(10)
        fig = px.bar(top.iloc[::-1], x=col, y="zone_id", orientation="h",
                     color=col, color_continuous_scale=["#fde68a", "#f59e0b", "#dc2626"])
        fig.update_layout(height=430, margin=dict(l=0, r=0, t=0, b=0), coloraxis_showscale=False,
                          yaxis_title=None, xaxis_title=None, plot_bgcolor="rgba(0,0,0,0)")
        fig.update_xaxes(range=[top[col].min() * 0.97 if col != "score" else 0, top[col].max() * 1.01])
        st.plotly_chart(fig, width="stretch")

# ------------------------------------------------------------------ home check
with tab_home:
    st.subheader("Check the solar potential of your home")
    a, b = st.columns([1, 1.5])
    with a:
        lat = st.number_input("Latitude", 22.50, 22.95, 22.7196, format="%.4f")
        lon = st.number_input("Longitude", 75.65, 76.05, 75.8577, format="%.4f")
        size = st.slider("Rooftop system size (kW)", 1.0, 20.0, 5.0, 0.5)
        tariff = st.slider("Electricity tariff (₹/kWh)", 4.0, 12.0, 7.5, 0.5)
        cost = st.slider("Installed cost (₹ per kW)", 40000, 80000, 55000, 1000)
        st.caption("Tip: find your coordinates by right-clicking your house in Google Maps.")
    z, dist = nearest_zone(lat, lon)
    annual = z.annual_kwh_per_kwp * size
    savings = annual * tariff
    payback = size * cost / savings
    co2 = annual * 0.82 / 1000  # t CO2 / yr, India grid factor ~0.82 kg/kWh
    with b:
        if dist > 15:
            st.warning("These coordinates are far from Indore; showing the nearest modelled zone.")
        k = st.columns(3)
        kpi(k[0], "Annual energy", f"{annual:,.0f} kWh", f"Zone {z.zone_id} · {dist:.1f} km away")
        kpi(k[1], "Yearly savings", f"₹{savings:,.0f}", f"Payback ≈ {payback:.1f} yrs")
        kpi(k[2], "CO₂ avoided", f"{co2:.1f} t/yr", f"Suitability {z.score:.0f}/100")
        st.write("")
        monthly = [z[f"m{m:02d}"] * size for m in range(1, 13)]
        fig = go.Figure(go.Bar(x=MONTHS, y=monthly, marker_color="#f59e0b"))
        fig.update_layout(title="Expected monthly generation (kWh)", height=340,
                          margin=dict(l=0, r=0, t=40, b=0), plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, width="stretch")
        verdict = ("Excellent" if z.score >= 75 else "Good" if z.score >= 40 else "Fair")
        st.success(f"**{verdict} location** — ranked #{int(z['rank'])} of {len(df)} zones in Indore.")

# ------------------------------------------------------------------ model tab
with tab_model:
    st.subheader("Model evaluation (held-out final year)")
    m1, m2 = st.columns([1, 1.4])
    with m1:
        st.dataframe(metrics.style.format({"RMSE": "{:.3f}", "MAE": "{:.3f}", "R2": "{:.3f}"}),
                     hide_index=True, width="stretch")
        fi = px.bar(imp, x="importance", y="feature", orientation="h", title="XGBoost feature importance",
                    color_discrete_sequence=["#1e3a8a"])
        fi.update_layout(height=380, margin=dict(l=0, r=0, t=40, b=0), plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fi, width="stretch")
    with m2:
        zone = st.selectbox("Zone", sorted(df.zone_id), index=0)
        p = preds[preds.zone_id == zone]
        fig = go.Figure()
        fig.add_scatter(x=p.date, y=p.energy_kwh_kwp, name="Actual", line=dict(color="#0f172a", width=1.5))
        fig.add_scatter(x=p.date, y=p.pred_xgboost, name="XGBoost", line=dict(color="#f59e0b", width=1.5))
        fig.add_scatter(x=p.date, y=p.pred_ridge, name="Ridge", line=dict(color="#3b82f6", width=1, dash="dot"))
        fig.update_layout(title=f"{zone}: actual vs predicted daily energy (kWh/kWp)", height=480,
                          margin=dict(l=0, r=0, t=40, b=0), plot_bgcolor="rgba(0,0,0,0)",
                          legend=dict(orientation="h", y=1.08))
        st.plotly_chart(fig, width="stretch")

# ------------------------------------------------------------------ data tab
with tab_data:
    st.subheader("Zone-level predictions")
    show = df.drop(columns=["polygon"] + [f"m{m:02d}" for m in range(1, 13)]).sort_values("rank")
    st.dataframe(show.style.format({"lat": "{:.4f}", "lon": "{:.4f}", "annual_kwh_per_kwp": "{:.0f}",
                                    "avg_ghi": "{:.2f}", "avg_temp": "{:.1f}"}),
                 hide_index=True, width="stretch", height=420)
    st.download_button("⬇️ Download full CSV", show.to_csv(index=False).encode(),
                       "indore_solar_zones.csv", "text/csv")

st.markdown("---")
st.caption("Built with Streamlit · XGBoost · Ridge · PyDeck · Data: NASA POWER")
