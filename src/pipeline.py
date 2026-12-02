"""
End-to-end pipeline: data -> features -> models -> zone suitability.

Phase 1-2 : load NASA POWER daily data (data/raw/nasa_power_daily.parquet).
            If that file is absent (e.g. no internet), a physically-based
            NASA-POWER-style dataset is generated so the project still runs.
            Use `python src/fetch_nasa.py` to download the real data.
Phase 3   : feature engineering (seasonality, lags, rolling means)
Phase 4   : Ridge + XGBoost training, RMSE / MAE / R2
Phase 5   : zone aggregation -> annual kWh/kWp and 0-100 suitability score
"""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
RAW, PROC, MODELS = ROOT / "data/raw", ROOT / "data/processed", ROOT / "models"
for d in (RAW, PROC, MODELS):
    d.mkdir(parents=True, exist_ok=True)

CENTER = (22.7196, 75.8577)  # Indore
N_ZONES = 223
STEP = 0.02  # degrees (~2.2 km)


def build_zones() -> pd.DataFrame:
    """223 grid cells covering Indore (cells closest to the centre)."""
    n = 16
    lats = CENTER[0] + (np.arange(n) - (n - 1) / 2) * STEP
    lons = CENTER[1] + (np.arange(n) - (n - 1) / 2) * STEP
    cells = [(la, lo) for la in lats for lo in lons]
    cells.sort(key=lambda c: (c[0] - CENTER[0]) ** 2 + (c[1] - CENTER[1]) ** 2)
    cells = sorted(cells[:N_ZONES])
    h = STEP / 2
    rows = []
    for i, (la, lo) in enumerate(cells, 1):
        poly = [[lo - h, la - h], [lo + h, la - h], [lo + h, la + h], [lo - h, la + h], [lo - h, la - h]]
        rows.append({"zone_id": f"IND-{i:04d}", "lat": la, "lon": lo, "polygon": json.dumps(poly)})
    return pd.DataFrame(rows)


def synth_nasa_power(zones: pd.DataFrame, start="2019-01-01", end="2023-12-31", seed=42) -> pd.DataFrame:
    """NASA-POWER-like daily weather for Indore: monsoon, summer heat, clear winters."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, end)
    doy = dates.dayofyear.values
    lat_r = np.radians(CENTER[0])
    decl = np.radians(23.44) * np.sin(2 * np.pi * (doy - 81) / 365)
    ws = np.arccos(-np.tan(lat_r) * np.tan(decl))
    h0 = 24 / np.pi * 1.367 * (1 + 0.033 * np.cos(2 * np.pi * doy / 365)) * (
        ws * np.sin(lat_r) * np.sin(decl) + np.cos(lat_r) * np.cos(decl) * np.sin(ws))
    monsoon = np.exp(-(((doy - 205) / 40) ** 2))
    base_cloud = 0.12 + 0.55 * monsoon
    t2m_base = 25 + 7 * np.sin(2 * np.pi * (doy - 105) / 365) - 3 * monsoon
    rh_base = 40 + 42 * monsoon
    city_cloud = np.clip(base_cloud + rng.normal(0, 0.12, len(dates)), 0.02, 0.95)
    city_cloud = pd.Series(city_cloud).rolling(3, min_periods=1, center=True).mean().values
    city_t = t2m_base + rng.normal(0, 1.8, len(dates))
    frames = []
    for i, z in enumerate(zones.itertuples()):
        zr = np.random.default_rng(1000 + i)
        dist = ((z.lat - CENTER[0]) ** 2 + (z.lon - CENTER[1]) ** 2) ** 0.5
        aerosol = 0.04 + 0.05 * np.exp(-dist / 0.06)  # urban haze near the centre
        elev = 0.1 * (z.lat - CENTER[0]) + 0.1 * (z.lon - CENTER[1])
        cloud = np.clip(city_cloud + zr.normal(0, 0.03, len(dates)) + elev, 0.0, 0.97)
        ghi = h0 * (0.78 - aerosol) * (1 - 0.8 * cloud ** 1.6)
        ghi = np.clip(ghi + zr.normal(0, 0.12, len(dates)), 0.2, None)
        frames.append(pd.DataFrame({
            "zone_id": z.zone_id, "date": dates, "lat": z.lat, "lon": z.lon,
            "ALLSKY_SFC_SW_DWN": ghi,
            "T2M": city_t + zr.normal(0, 0.4, len(dates)) - 5 * (z.lat - CENTER[0]),
            "WS2M": np.clip(2.2 + 1.8 * monsoon + zr.normal(0, 0.7, len(dates)), 0.3, None),
            "RH2M": np.clip(rh_base + zr.normal(0, 6, len(dates)), 8, 100),
        }))
    return pd.concat(frames, ignore_index=True)


def load_raw(zones: pd.DataFrame):
    f = RAW / "nasa_power_daily.parquet"
    if f.exists():
        df = pd.read_parquet(f)
        df["date"] = pd.to_datetime(df["date"])
        return df, "NASA POWER (real data)"
    return synth_nasa_power(zones), "NASA POWER-style simulated data"


def pv_energy(df: pd.DataFrame) -> pd.Series:
    """Daily kWh per kWp = GHI x performance ratio (drops as cells heat up)."""
    cell_t = df["T2M"] + 2.5 * df["ALLSKY_SFC_SW_DWN"] - 0.8 * df["WS2M"]
    pr = 0.84 - 0.0040 * np.clip(cell_t - 25, 0, None) - 0.02 * df["RH2M"] / 100
    return df["ALLSKY_SFC_SW_DWN"] * pr


FEATURES = ["lat", "lon", "doy_sin", "doy_cos", "T2M", "WS2M", "RH2M",
            "ghi_lag1", "ghi_lag7", "ghi_roll7", "t_roll7", "month"]


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["zone_id", "date"]).copy()
    df["energy_kwh_kwp"] = pv_energy(df)
    doy = df["date"].dt.dayofyear
    df["doy_sin"], df["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    df["month"] = df["date"].dt.month
    g = df.groupby("zone_id")
    df["ghi_lag1"] = g["ALLSKY_SFC_SW_DWN"].shift(1)
    df["ghi_lag7"] = g["ALLSKY_SFC_SW_DWN"].shift(7)
    df["ghi_roll7"] = g["ALLSKY_SFC_SW_DWN"].transform(lambda s: s.shift(1).rolling(7).mean())
    df["t_roll7"] = g["T2M"].transform(lambda s: s.shift(1).rolling(7).mean())
    return df.dropna().reset_index(drop=True)


def run():
    zones = build_zones()
    raw, source = load_raw(zones)
    print(f"[1-2] data source: {source}, rows={len(raw):,}")
    df = make_features(raw)
    split = df["date"].max() - pd.DateOffset(years=1)
    tr, te = df[df["date"] <= split], df[df["date"] > split].copy()
    print(f"[3] train={len(tr):,} test={len(te):,}")

    ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    xgb = XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.08, subsample=0.85,
                       colsample_bytree=0.85, n_jobs=-1, random_state=42)
    metrics = []
    for name, m in (("Ridge", ridge), ("XGBoost", xgb)):
        m.fit(tr[FEATURES], tr["energy_kwh_kwp"])
        te[f"pred_{name.lower()}"] = m.predict(te[FEATURES])
        y, p = te["energy_kwh_kwp"], te[f"pred_{name.lower()}"]
        metrics.append({"model": name, "RMSE": float(np.sqrt(mean_squared_error(y, p))),
                        "MAE": float(mean_absolute_error(y, p)), "R2": float(r2_score(y, p))})
        joblib.dump(m, MODELS / f"{name.lower()}.pkl")
        print(f"[4] {name}: {metrics[-1]}")
    pd.DataFrame(metrics).to_csv(PROC / "model_metrics.csv", index=False)
    pd.DataFrame({"feature": FEATURES, "importance": xgb.feature_importances_}) \
        .sort_values("importance").to_csv(PROC / "feature_importance.csv", index=False)
    te[["zone_id", "date", "energy_kwh_kwp", "pred_ridge", "pred_xgboost"]].to_parquet(PROC / "test_predictions.parquet")

    z1 = te[te.zone_id == "IND-0001"]
    plt.figure(figsize=(11, 4))
    plt.plot(z1.date, z1.energy_kwh_kwp, label="Actual", color="#0f172a", lw=1.3)
    plt.plot(z1.date, z1.pred_xgboost, label="XGBoost", color="#f59e0b", lw=1.3)
    plt.title("Zone IND-0001: Actual vs Predicted Daily Energy (kWh/kWp)")
    plt.legend(); plt.tight_layout(); plt.savefig(PROC / "xgb_accuracy.png", dpi=130); plt.close()

    full = df.copy()
    full["pred"] = xgb.predict(full[FEATURES])
    full["year"] = full["date"].dt.year
    yearly = full.groupby(["zone_id", "year"])["pred"].sum().groupby("zone_id").mean().rename("annual_kwh_per_kwp")
    ghi = full.groupby("zone_id")["ALLSKY_SFC_SW_DWN"].mean().rename("avg_ghi")
    temp = full.groupby("zone_id")["T2M"].mean().rename("avg_temp")
    monthly = full.groupby(["zone_id", "month"])["pred"].mean().mul(30.4).unstack()
    monthly.columns = [f"m{c:02d}" for c in monthly.columns]
    out = zones.merge(yearly, on="zone_id").merge(ghi, on="zone_id").merge(temp, on="zone_id").merge(monthly, on="zone_id")
    a = out["annual_kwh_per_kwp"]
    out["score"] = ((a - a.min()) / (a.max() - a.min()) * 100).round(1)
    out["rank"] = a.rank(ascending=False).astype(int)
    out.to_parquet(PROC / "suitability_solar.parquet")
    (PROC / "meta.json").write_text(json.dumps({"source": source, "zones": len(out)}))
    print(f"[5] saved {len(out)} zones; annual kWh/kWp {a.min():.0f}-{a.max():.0f}")


if __name__ == "__main__":
    run()
