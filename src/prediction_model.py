"""
Parking Violation Prediction Model
XGBoost classifier: predict violation probability per zone per hour
Features: temporal, spatial, vehicle type, historical lag
"""
import sys, os, json, warnings, pickle
from datetime import datetime, timedelta
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.metrics import (classification_report, roc_auc_score,
                             precision_recall_curve, average_precision_score,
                             confusion_matrix, f1_score)
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb

warnings.filterwarnings("ignore", category=FutureWarning)

SCRIPT_DIR = Path(__file__).parent
CSV_PATH = SCRIPT_DIR.parent / "data" / "jan to may police violation_anonymized791b166.csv"
OUTPUT_DIR = SCRIPT_DIR.parent / "outputs"
MODEL_DIR = SCRIPT_DIR.parent / ".cache"

PARKING_CODES = {"104","105","106","107","108","109","111","112","113","139"}

LINES = []
def log(*a):
    t = " ".join(str(x) for x in a)
    print(t)
    LINES.append(t)

def divider(c="=", w=80):
    return c * w

def section(title):
    log(); log(divider("=")); log(f"  {title}"); log(divider("="))


def load_raw():
    section("LOADING DATA")
    df = pd.read_csv(CSV_PATH, low_memory=False)
    log(f"  Raw records: {len(df):,}")

    df["cdt"] = pd.to_datetime(df["created_datetime"], format="mixed", utc=True)
    df["code_list"] = df["offence_code"].apply(
        lambda s: json.loads(str(s).replace("'", '"')) if pd.notna(s) else []
    )
    pk = df["code_list"].apply(
        lambda codes: any(str(c) in PARKING_CODES for c in codes)
    )
    df = df[pk & df["latitude"].notna() & (df["latitude"] != 0)].copy()
    log(f"  Parking violations: {len(df):,}")

    df["hour"] = df["cdt"].dt.hour
    df["dayofweek"] = df["cdt"].dt.dayofweek
    df["month"] = df["cdt"].dt.month
    df["day"] = df["cdt"].dt.day
    df["week"] = df["cdt"].dt.isocalendar().week.astype(int)
    df["is_weekend"] = df["dayofweek"].isin([5, 6]).astype(int)
    df["date"] = df["cdt"].dt.date

    GRID_RES = 0.002
    df["lat_bin"] = (df["latitude"] / GRID_RES).round().astype(int)
    df["lon_bin"] = (df["longitude"] / GRID_RES).round().astype(int)
    df["zone_id"] = df["lat_bin"].astype(str) + "_" + df["lon_bin"].astype(str)

    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["dow_sin"] = np.sin(2 * np.pi * df["dayofweek"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["dayofweek"] / 7)

    center_lat, center_lon = 12.9716, 77.5946
    df["dist_to_center"] = np.sqrt(
        ((df["latitude"] - center_lat) * 111320) ** 2 +
        ((df["longitude"] - center_lon) * 111320 * np.cos(np.radians(center_lat))) ** 2
    )

    df["is_junction"] = (df["junction_name"] != "No Junction").astype(int)
    df["is_signal"] = df["junction_name"].apply(
        lambda x: 1 if isinstance(x, str) and "signal" in x.lower() else 0
    )

    return df


def build_zone_profiles(df):
    section("BUILDING ZONE PROFILES")

    zones = df.groupby("zone_id").agg(
        z_lat=("latitude", "mean"),
        z_lon=("longitude", "mean"),
        z_total=("id", "size"),
        z_junction_pct=("is_junction", "mean"),
        z_center_dist=("dist_to_center", "first"),
    ).reset_index()

    vh_cols = pd.get_dummies(df["vehicle_type"], prefix="vt", dtype=int)
    vh_zone = pd.concat([df[["zone_id"]], vh_cols], axis=1).groupby("zone_id").mean()
    vh_zone.columns = [f"z_{c}" for c in vh_zone.columns]
    vh_zone = vh_zone.reset_index()
    zones = zones.merge(vh_zone, on="zone_id", how="left")

    hourly = df.groupby(["zone_id", "hour"]).size().reset_index(name="count")
    hourly_pivot = hourly.pivot(index="zone_id", columns="hour", values="count").fillna(0)
    hourly_pivot.columns = [f"z_h{c}" for c in hourly_pivot.columns]
    hourly_pivot = hourly_pivot.reset_index()
    zones = zones.merge(hourly_pivot, on="zone_id", how="left")

    dow_dist = df.groupby(["zone_id", "dayofweek"]).size().reset_index(name="count")
    dow_pivot = dow_dist.pivot(index="zone_id", columns="dayofweek", values="count").fillna(0)
    dow_pivot.columns = [f"z_d{c}" for c in dow_pivot.columns]
    dow_pivot = dow_pivot.reset_index()
    zones = zones.merge(dow_pivot, on="zone_id", how="left")

    log(f"  Unique zones: {len(zones):,}")
    return zones


def build_training_set(df, zones):
    section("BUILDING TRAINING SET")

    daily_zone = df.groupby(["zone_id", "date"]).agg(
        daily_count=("id", "size"),
        daily_vehicles=("vehicle_type", lambda x: x.value_counts().to_dict()),
        daily_junction=("is_junction", "sum"),
    ).reset_index()

    daily_zone["date"] = pd.to_datetime(daily_zone["date"])
    daily_zone["hour"] = 12
    daily_zone["dayofweek"] = daily_zone["date"].dt.dayofweek
    daily_zone["month"] = daily_zone["date"].dt.month
    daily_zone["day"] = daily_zone["date"].dt.day
    daily_zone["week"] = daily_zone["date"].dt.isocalendar().week.astype(int)
    daily_zone["is_weekend"] = daily_zone["dayofweek"].isin([5, 6]).astype(int)
    daily_zone["hour_sin"] = 0.0
    daily_zone["hour_cos"] = 1.0
    daily_zone["month_sin"] = np.sin(2 * np.pi * daily_zone["month"] / 12)
    daily_zone["month_cos"] = np.cos(2 * np.pi * daily_zone["month"] / 12)
    daily_zone["dow_sin"] = np.sin(2 * np.pi * daily_zone["dayofweek"] / 7)
    daily_zone["dow_cos"] = np.cos(2 * np.pi * daily_zone["dayofweek"] / 7)

    daily_zone = daily_zone.merge(zones, on="zone_id", how="left", suffixes=("", "_z"))

    daily_zone = daily_zone.sort_values(["zone_id", "date"])

    lag_features = []
    for zid, grp in daily_zone.groupby("zone_id"):
        grp = grp.sort_values("date")
        counts = grp["daily_count"].values
        for i in range(len(grp)):
            row = grp.iloc[i]
            lags = {}
            for lag in [1, 2, 3, 7, 14, 28]:
                if i >= lag:
                    lags[f"lag_{lag}d"] = int(counts[i - lag])
                else:
                    lags[f"lag_{lag}d"] = 0
            if i >= 7:
                lags["rolling_7d_mean"] = float(np.mean(counts[max(0, i - 7):i]))
                lags["rolling_7d_std"] = float(np.std(counts[max(0, i - 7):i]))
            else:
                lags["rolling_7d_mean"] = float(np.mean(counts[:i + 1]))
                lags["rolling_7d_std"] = 0.0
            if i >= 28:
                lags["rolling_28d_mean"] = float(np.mean(counts[max(0, i - 28):i]))
            else:
                lags["rolling_28d_mean"] = float(np.mean(counts[:i + 1]))
            lags["trend_7d"] = lags["rolling_7d_mean"] - lags["rolling_28d_mean"]
            lags["zone_id"] = zid
            lags["date"] = row["date"]
            lag_features.append(lags)

    lag_df = pd.DataFrame(lag_features)
    daily_zone = daily_zone.merge(lag_df, on=["zone_id", "date"], how="left")

    median_count = daily_zone["daily_count"].median()
    daily_zone["high_violation"] = (daily_zone["daily_count"] >= median_count * 1.5).astype(int)

    log(f"  Training samples: {len(daily_zone):,}")
    log(f"  Positive rate (high_violation): {daily_zone['high_violation'].mean():.3f}")
    log(f"  Median daily count: {median_count:.0f}")
    log(f"  Threshold (1.5x median): {median_count * 1.5:.0f}")

    return daily_zone


FEATURE_COLS = [
    "month", "dayofweek", "is_weekend",
    "month_sin", "month_cos", "dow_sin", "dow_cos",
    "z_total", "z_junction_pct", "z_center_dist",
    "lag_1d", "lag_2d", "lag_3d", "lag_7d", "lag_14d", "lag_28d",
    "rolling_7d_mean", "rolling_7d_std", "rolling_28d_mean", "trend_7d",
]


def train_model(train_df):
    section("TRAINING XGBOOST MODEL")

    available = [c for c in FEATURE_COLS if c in train_df.columns]
    missing = [c for c in FEATURE_COLS if c not in train_df.columns]
    if missing:
        log(f"  WARNING: Missing features: {missing}")

    X = train_df[available].fillna(0).values
    y = train_df["high_violation"].values

    tscv = TimeSeriesSplit(n_splits=5)

    model = xgb.XGBClassifier(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        gamma=0.1,
        reg_alpha=0.1,
        reg_lambda=1.0,
        scale_pos_weight=len(y[y == 0]) / max(len(y[y == 1]), 1),
        random_state=42,
        eval_metric="auc",
        early_stopping_rounds=50,
        verbosity=0,
    )

    cv_scores = []
    for train_idx, val_idx in tscv.split(X):
        X_tr, X_val = X[train_idx], X[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]
        model_clone = xgb.XGBClassifier(
            n_estimators=500, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
            gamma=0.1, reg_alpha=0.1, reg_lambda=1.0,
            scale_pos_weight=len(y_tr[y_tr == 0]) / max(len(y_tr[y_tr == 1]), 1),
            random_state=42, eval_metric="auc", early_stopping_rounds=50, verbosity=0,
        )
        model_clone.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
        preds = model_clone.predict_proba(X_val)[:, 1]
        auc = roc_auc_score(y_val, preds)
        cv_scores.append(auc)

    log(f"  CV AUC scores: {[f'{s:.4f}' for s in cv_scores]}")
    log(f"  Mean CV AUC: {np.mean(cv_scores):.4f} (+/- {np.std(cv_scores):.4f})")

    model.fit(X, y, eval_set=[(X, y)], verbose=False)
    log(f"  Final model trained on {len(X)} samples")

    importance = model.feature_importances_
    feat_imp = sorted(zip(available, importance), key=lambda x: -x[1])
    log("  Top 10 features:")
    for fname, imp in feat_imp[:10]:
        log(f"    {fname:<25} {imp:.4f}")

    return model, available, feat_imp


def predict_next_24h(model, zones, feature_cols, train_df):
    section("PREDICTING NEXT 24H VIOLATIONS")

    today = train_df["date"].max()
    tomorrow = today + timedelta(days=1)

    log(f"  Prediction date: {tomorrow}")

    prediction_rows = []
    for _, z in zones.iterrows():
        zid = z["zone_id"]
        zone_hist = train_df[train_df["zone_id"] == zid].sort_values("date")

        for hour in range(24):
            row = {
                "zone_id": zid,
                "z_lat": z["z_lat"],
                "z_lon": z["z_lon"],
                "z_total": z["z_total"],
                "z_junction_pct": z.get("z_junction_pct", 0),
                "z_center_dist": z.get("z_center_dist", 0),
                "month": tomorrow.month,
                "dayofweek": tomorrow.weekday(),
                "is_weekend": int(tomorrow.weekday() >= 5),
                "month_sin": np.sin(2 * np.pi * tomorrow.month / 12),
                "month_cos": np.cos(2 * np.pi * tomorrow.month / 12),
                "hour_sin": np.sin(2 * np.pi * hour / 24),
                "hour_cos": np.cos(2 * np.pi * hour / 24),
                "dow_sin": np.sin(2 * np.pi * tomorrow.weekday() / 7),
                "dow_cos": np.cos(2 * np.pi * tomorrow.weekday() / 7),
                "hour": hour,
            }

            recent = zone_hist.tail(30)["daily_count"].values if len(zone_hist) > 0 else np.array([0])
            for lag in [1, 2, 3, 7, 14, 28]:
                row[f"lag_{lag}d"] = int(recent[-lag]) if len(recent) >= lag else 0
            row["rolling_7d_mean"] = float(np.mean(recent[-7:])) if len(recent) > 0 else 0
            row["rolling_7d_std"] = float(np.std(recent[-7:])) if len(recent) > 0 else 0
            row["rolling_28d_mean"] = float(np.mean(recent[-28:])) if len(recent) > 0 else 0
            row["trend_7d"] = row["rolling_7d_mean"] - row["rolling_28d_mean"]

            prediction_rows.append(row)

    pred_df = pd.DataFrame(prediction_rows)

    available = [c for c in feature_cols if c in pred_df.columns]
    X_pred = pred_df[available].fillna(0).values

    probs = model.predict_proba(X_pred)[:, 1]
    pred_df["violation_prob"] = probs

    hourly_agg = pred_df.groupby(["zone_id", "hour"]).agg(
        z_lat=("z_lat", "first"),
        z_lon=("z_lon", "first"),
        z_total=("z_total", "first"),
        violation_prob=("violation_prob", "mean"),
    ).reset_index()

    hourly_agg["risk_level"] = pd.cut(
        hourly_agg["violation_prob"],
        bins=[0, 0.3, 0.5, 0.7, 1.0],
        labels=["Low", "Medium", "High", "Critical"]
    )

    zone_agg = pred_df.groupby("zone_id").agg(
        z_lat=("z_lat", "first"),
        z_lon=("z_lon", "first"),
        z_total=("z_total", "first"),
        mean_prob=("violation_prob", "mean"),
        max_prob=("violation_prob", "max"),
        peak_hour=("hour", lambda x: x.iloc[pred_df.loc[x.index, "violation_prob"].argmax()]),
    ).reset_index()

    zone_agg = zone_agg.sort_values("mean_prob", ascending=False).reset_index(drop=True)
    zone_agg["rank"] = range(1, len(zone_agg) + 1)

    high_risk = hourly_agg[hourly_agg["risk_level"].isin(["High", "Critical"])]
    log(f"  High/Critical risk zone-hours: {len(high_risk):,}")

    peak_hours = [8, 9, 10, 17, 18, 19, 20]
    peak_risk = hourly_agg[
        (hourly_agg["hour"].isin(peak_hours)) &
        (hourly_agg["risk_level"].isin(["High", "Critical"]))
    ]
    log(f"  Peak-hour high-risk: {len(peak_risk):,}")

    log("  Top 10 predicted hotspots:")
    for _, r in zone_agg.head(10).iterrows():
        log(f"    Rank #{int(r['rank']):<4} zone={r['zone_id']:<12} "
            f"lat={r['z_lat']:.4f} lon={r['z_lon']:.4f} "
            f"mean_prob={r['mean_prob']:.3f} peak_hr={int(r['peak_hour']):02d}:00 "
            f"level={'High' if r['mean_prob'] > 0.5 else 'Medium'}")

    return pred_df, hourly_agg, zone_agg


def save_model(model, feature_cols, zone_agg, hourly_agg, pred_df):
    section("SAVING MODEL & PREDICTIONS")

    model_path = MODEL_DIR / "violation_predictor.pkl"
    with open(model_path, "wb") as f:
        pickle.dump({"model": model, "feature_cols": feature_cols}, f)
    log(f"  Model saved: {model_path}")

    zone_path = OUTPUT_DIR / "prediction_zones.csv"
    zone_agg.to_csv(zone_path, index=False)
    log(f"  Zone predictions: {zone_path}")

    hourly_path = OUTPUT_DIR / "prediction_hourly.csv"
    hourly_agg.to_csv(hourly_path, index=False)
    log(f"  Hourly predictions: {hourly_path}")

    full_path = OUTPUT_DIR / "prediction_full.csv"
    pred_df.to_csv(full_path, index=False)
    log(f"  Full predictions: {full_path}")


def generate_prediction_map(zone_agg, hourly_agg):
    section("GENERATING PREDICTION MAP")

    try:
        import folium
        from folium.plugins import HeatMap, MarkerCluster
    except ImportError:
        log("  Folium not available, skipping map generation")
        return

    m = folium.Map(location=[12.9716, 77.5946], zoom_start=12, tiles="cartodbpositron")

    heat_data = [[r["z_lat"], r["z_lon"], r["mean_prob"]]
                 for _, r in zone_agg.iterrows()]
    HeatMap(heat_data, radius=25, blur=15, max_zoom=10,
            gradient={0.4: "blue", 0.65: "lime", 0.8: "orange", 1.0: "red"}
            ).add_to(m)

    mc = MarkerCluster(name="Zone Predictions").add_to(m)

    for _, r in zone_agg.head(100).iterrows():
        risk = "Critical" if r["mean_prob"] > 0.7 else (
            "High" if r["mean_prob"] > 0.5 else (
            "Medium" if r["mean_prob"] > 0.3 else "Low"))
        color = {"Critical": "red", "High": "orange", "Medium": "blue", "Low": "green"}[risk]

        zone_hourly = hourly_agg[hourly_agg["zone_id"] == r["zone_id"]].sort_values("hour")
        peak_8h = zone_hourly[
            zone_hourly["hour"].isin([8, 9, 10, 17, 18, 19, 20])
        ]["violation_prob"].mean()
        off_peak = zone_hourly[
            ~zone_hourly["hour"].isin([8, 9, 10, 17, 18, 19, 20])
        ]["violation_prob"].mean()

        popup = (
            f"<b>Zone: {r['zone_id']}</b><br>"
            f"Rank: #{int(r['rank'])}<br>"
            f"Mean Risk: {r['mean_prob']:.3f}<br>"
            f"Peak Risk: {r['max_prob']:.3f}<br>"
            f"Peak Hour: {int(r['peak_hour']):02d}:00<br>"
            f"Risk Level: {risk}<br>"
            f"<hr>"
            f"Peak hrs risk: {peak_8h:.3f}<br>"
            f"Off-peak risk: {off_peak:.3f}<br>"
            f"Ratio: {peak_8h / max(off_peak, 0.01):.1f}x"
        )

        folium.CircleMarker(
            location=[r["z_lat"], r["z_lon"]],
            radius=max(6, int(r["mean_prob"] * 20)),
            color=color, fill=True, fill_color=color,
            fill_opacity=0.6, weight=2,
            popup=folium.Popup(popup, max_width=250),
        ).add_to(mc)

    peak_hours = [8, 9, 10, 17, 18, 19, 20]
    peak_risk = hourly_agg[
        (hourly_agg["hour"].isin(peak_hours)) &
        (hourly_agg["risk_level"].isin(["High", "Critical"]))
    ]

    if len(peak_risk) > 0:
        fg = folium.FeatureGroup(name="Peak-Hour Critical Zones").add_to(m)
        for _, r in peak_risk.iterrows():
            folium.CircleMarker(
                location=[r["z_lat"], r["z_lon"]],
                radius=10, color="red", fill=True,
                fill_color="red", fill_opacity=0.8, weight=2,
                popup=f"Zone {r['zone_id']} @ {int(r['hour']):02d}:00 — Risk: {r['violation_prob']:.3f}",
            ).add_to(fg)

    folium.TileLayer("openstreetmap", name="Street Map").add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)

    map_path = OUTPUT_DIR / "prediction_heatmap.html"
    m.save(str(map_path))
    sz = map_path.stat().st_size / 1e6
    log(f"  Prediction map saved: {map_path} ({sz:.1f} MB)")


def run_prediction():
    df = load_raw()
    zones = build_zone_profiles(df)
    train_df = build_training_set(df, zones)
    model, feature_cols, feat_imp = train_model(train_df)
    pred_df, hourly_agg, zone_agg = predict_next_24h(model, zones, feature_cols, train_df)
    save_model(model, feature_cols, zone_agg, hourly_agg, pred_df)
    generate_prediction_map(zone_agg, hourly_agg)

    section("PREDICTION COMPLETE")
    log(f"  Model: XGBoost with {model.n_estimators} estimators")
    log(f"  Features: {len(feature_cols)}")
    log(f"  Zones: {len(zone_agg):,}")
    log(f"  Zone-hour predictions: {len(pred_df):,}")

    return df, zones, model, zone_agg, hourly_agg


if __name__ == "__main__":
    run_prediction()
