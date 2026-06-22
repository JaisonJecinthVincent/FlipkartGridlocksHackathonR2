"""
Parking Intelligence Platform — End-to-End Pipeline
====================================================
Runs the complete system:
  1. Load & preprocess 298K violations
  2. Detect hotspots (grid clustering)
  3. Per-hotspot NaSch traffic simulation
  4. XGBoost violation prediction
  5. Generate enriched reports + maps

Usage:
    python pipeline.py                    # run everything
    python pipeline.py --skip-sim         # skip simulation (use cached)
    python pipeline.py --top-n 30         # simulate top 30 hotspots
    python pipeline.py --mc-runs 10       # 10 Monte Carlo runs per scenario
"""
import sys, os, time, argparse, json, random, pickle
from datetime import datetime, timedelta
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).parent
CSV_PATH = SCRIPT_DIR.parent / "data" / "jan to may police violation_anonymized791b166.csv"
OUTPUT_DIR = SCRIPT_DIR.parent / "outputs"
CACHE_DIR = SCRIPT_DIR.parent / ".cache"
os.makedirs(CACHE_DIR, exist_ok=True)

PARKING_CODES = {"104","105","106","107","108","109","111","112","113","139"}

VEHICLE_IMPACT = {
    "BUS (BMTC/KSRTC)": 5.0, "PRIVATE BUS": 5.0, "TOURIST BUS": 5.0,
    "FACTORY BUS": 5.0, "SCHOOL VEHICLE": 5.0,
    "HGV": 4.5, "TANKER": 4.5, "LORRY/GOODS VEHICLE": 4.5,
    "LGV": 4.0, "GOODS AUTO": 4.0, "TRACTOR": 4.0, "MINI LORRY": 4.0,
    "TEMPO": 3.5, "VAN": 3.5, "MAXI-CAB": 3.0, "PASSENGER AUTO": 3.0,
    "CAR": 2.5, "JEEP": 2.5,
    "SCOOTER": 1.5, "MOTOR CYCLE": 1.5, "MOPED": 1.5,
    "OTHERS": 2.0,
}

PEAK_HOURS = {8, 9, 10, 17, 18, 19, 20}
GRID_RES = 0.002

CA_L = 500
MAX_SPEED = 5
P_BRAKE = 0.15
TIMESTEPS = 800
WARMUP = 300
VEHICLE_DENSITY = 0.08

LINES = []
def log(*a):
    t = " ".join(str(x) for x in a)
    print(t)
    LINES.append(t)

def divider(c="=", w=80):
    return c * w

def section(title):
    log(); log(divider("=")); log(f"  {title}"); log(divider("="))


# ─── 1. DATA LOADING ────────────────────────────────────────────────────

def load_and_preprocess():
    section("STEP 1: LOAD & PREPROCESS DATA")
    df = pd.read_csv(CSV_PATH, low_memory=False)
    log(f"  Raw records: {len(df):,}")

    df["cdt"] = pd.to_datetime(df["created_datetime"], format="mixed", utc=True)
    df["hour"] = df["cdt"].dt.hour
    df["dayofweek"] = df["cdt"].dt.dayofweek
    df["month"] = df["cdt"].dt.month
    df["day"] = df["cdt"].dt.day
    df["date"] = df["cdt"].dt.date
    df["is_weekend"] = df["dayofweek"].isin([5, 6]).astype(int)

    df["code_list"] = df["offence_code"].apply(
        lambda s: json.loads(str(s).replace("'", '"')) if pd.notna(s) else []
    )
    pk = df["code_list"].apply(
        lambda codes: any(str(c) in PARKING_CODES for c in codes)
    )
    df = df[pk & df["latitude"].notna() & (df["latitude"] != 0)].copy()
    log(f"  Parking violations: {len(df):,}")

    df["lat_bin"] = (df["latitude"] / GRID_RES).round().astype(int)
    df["lon_bin"] = (df["longitude"] / GRID_RES).round().astype(int)
    df["zone_id"] = df["lat_bin"].astype(str) + "_" + df["lon_bin"].astype(str)
    df["is_junction"] = (df["junction_name"] != "No Junction").astype(int)

    log(f"  Date range: {df['cdt'].min().date()} to {df['cdt'].max().date()}")
    log(f"  Unique zones: {df['zone_id'].nunique():,}")
    log(f"  Unique dates: {df['date'].nunique()}")
    return df


# ─── 2. HOTSPOT DETECTION ──────────────────────────────────────────────

def detect_hotspots(df):
    section("STEP 2: DETECT HOTSPOTS")
    grid_m = GRID_RES * 111320
    log(f"  Grid cell: ~{grid_m:.0f}m x {grid_m:.0f}m")

    hot_cells = df.groupby(["lat_bin", "lon_bin"]).agg(
        count=("id", "size"),
        lat=("latitude", "mean"),
        lng=("longitude", "mean"),
        pct_junction=("is_junction", "mean"),
        pct_peak=("hour", lambda x: x.isin(PEAK_HOURS).mean()),
        avg_vehicle_impact=("vehicle_type", lambda x: x.map(VEHICLE_IMPACT).fillna(2.0).mean()),
        location=("location", lambda x: x.mode().iloc[0] if not x.mode().empty else ""),
        top_vehicle=("vehicle_type", lambda x: x.value_counts().index[0] if len(x) > 0 else ""),
    ).reset_index()
    hot_cells = hot_cells[hot_cells["count"] >= 20].sort_values("count", ascending=False)
    hot_cells["cluster"] = range(len(hot_cells))

    log(f"  Min violations per hotspot: 20")
    log(f"  Hotspots found: {len(hot_cells)}")
    log(f"  Top hotspot: {hot_cells.iloc[0]['count']:,} violations")

    density = hot_cells["count"] / (max(grid_m, 10) ** 2 * np.pi) * 1e6
    j_score = 1.0 + hot_cells["pct_junction"] * 2.0
    t_score = 1.0 + hot_cells["pct_peak"] * 3.0
    v_score = hot_cells["avg_vehicle_impact"] / 2.5
    hot_cells["congestion_score"] = (density * j_score * t_score * v_score).round(2)

    return hot_cells


# ─── 3. PER-HOTSPOT SIMULATION ─────────────────────────────────────────

class NaSchRoad:
    def __init__(self, length, lanes, vmax, violation_density=0.0, rng=None):
        self.L = length
        self.lanes = lanes
        self.vmax = vmax
        self.rng = rng if rng else random.Random()
        self.occupancy = np.zeros((lanes, length), dtype=bool)
        self.velocities = np.zeros((lanes, length), dtype=np.int32)
        self.violations = np.zeros((lanes, length), dtype=bool)
        self._place_violations(violation_density)
        self._place_vehicles()
        self._crossings = 0

    def _place_violations(self, density):
        n_blocks = int(self.L * density * 0.5)
        if n_blocks < 1:
            return
        try:
            positions = self.rng.sample(
                range(int(self.L * 0.15), int(self.L * 0.85)),
                min(n_blocks, int(self.L * 0.7))
            )
        except ValueError:
            return
        for pos in positions:
            self.violations[0, pos] = True
            if pos > 0:
                self.violations[1, max(0, pos - 1)] = True

    def _place_vehicles(self):
        min_gap = self.vmax + 1
        for lane in range(self.lanes):
            pos = 0
            while pos < self.L:
                if self.violations[lane, pos]:
                    pos += 1
                    continue
                if self.rng.random() < VEHICLE_DENSITY:
                    self.occupancy[lane, pos] = True
                    self.velocities[lane][pos] = self.vmax
                    pos += min_gap
                else:
                    pos += 1

    def timestep(self):
        total_crossings = 0
        for lane in range(self.lanes):
            occ = self.occupancy[lane]
            vel = self.velocities[lane]
            viol = self.violations[lane]
            new_occ = np.zeros(self.L, dtype=bool)
            new_vel = np.zeros(self.L, dtype=np.int32)
            for pos in range(self.L - 1, -1, -1):
                if not occ[pos]:
                    continue
                v = vel[pos]
                v = min(v + 1, self.vmax)
                for d in range(4):
                    np_pos = pos + d
                    if np_pos < self.L and viol[np_pos]:
                        v = min(v, 1)
                        break
                gap = v
                for d in range(1, v + 1):
                    np_pos = pos + d
                    if np_pos >= self.L:
                        if occ[np_pos - self.L]:
                            gap = d - 1
                        break
                    if occ[np_pos]:
                        gap = d - 1
                        break
                    gap = d
                v = min(v, gap)
                if v > 0 and self.rng.random() < P_BRAKE:
                    v = max(0, v - 1)
                new_pos = pos + v
                if new_pos >= self.L:
                    new_pos -= self.L
                    total_crossings += 1
                if not new_occ[new_pos]:
                    new_occ[new_pos] = True
                    new_vel[new_pos] = v
                else:
                    new_occ[pos] = True
                    new_vel[pos] = 0
            self.occupancy[lane] = new_occ
            self.velocities[lane] = new_vel
        self._crossings = total_crossings

    def avg_speed(self):
        speeds = []
        for lane in range(self.lanes):
            for pos in range(self.L):
                if self.occupancy[lane, pos]:
                    speeds.append(self.velocities[lane, pos])
        return float(np.mean(speeds)) if speeds else 0.0

    def queue_length(self):
        mq = 0
        for lane in range(self.lanes):
            q = 0
            for pos in range(self.L):
                if self.occupancy[lane, pos] and self.velocities[lane, pos] < 2:
                    q += 1
                elif q > 0:
                    mq = max(mq, q)
                    q = 0
            mq = max(mq, q)
        return mq

    def throughput(self):
        return self._crossings


def run_sim(violation_density, seed, vmax=MAX_SPEED, lanes=2):
    rng = random.Random(seed)
    road = NaSchRoad(CA_L, lanes, vmax, violation_density, rng)
    speeds = []
    queues = []
    throughputs = []
    for t in range(TIMESTEPS):
        road.timestep()
        if t >= WARMUP:
            speeds.append(road.avg_speed())
            queues.append(road.queue_length())
            throughputs.append(road.throughput())
    return {
        "speed": float(np.mean(speeds)) if speeds else 0,
        "queue": float(np.mean(queues)) if queues else 0,
        "throughput": float(np.mean(throughputs)) if throughputs else 0,
    }


def monte_carlo(violation_density, n_runs=5, vmax=MAX_SPEED, lanes=2):
    results = []
    for i in range(n_runs):
        seed = hash((violation_density, i)) % (2**31)
        results.append(run_sim(violation_density, seed, vmax, lanes))
    return {
        "speed_mean": float(np.mean([r["speed"] for r in results])),
        "speed_std": float(np.std([r["speed"] for r in results])),
        "queue_mean": float(np.mean([r["queue"] for r in results])),
        "throughput_mean": float(np.mean([r["throughput"] for r in results])),
    }


def simulate_hotspots(hotspots, top_n=50, mc_runs=5):
    section("STEP 3: PER-HOTSPOT TRAFFIC SIMULATION")
    top = hotspots.head(min(top_n, len(hotspots))).copy()

    baseline = monte_carlo(0.0, mc_runs)
    base_spd = baseline["speed_mean"]
    log(f"  Baseline speed: {base_spd:.3f}")
    log(f"  Monte Carlo runs per scenario: {mc_runs}")
    log(f"  Hotspots to simulate: {len(top)}")

    records = []
    for idx, row in top.iterrows():
        vcount = row["count"]
        density = min(0.15, vcount / 3000)

        current = monte_carlo(density, mc_runs)
        mitigated = monte_carlo(density * 0.5, mc_runs)

        cur_spd = current["speed_mean"]
        mit_spd = mitigated["speed_mean"]

        speed_drop = ((base_spd - cur_spd) / max(base_spd, 0.01)) * 100
        tt_increase = (1.0 / max(1.0 - speed_drop / 100, 0.01) - 1.0) * 100

        delay_per_veh_sec = max(0, base_spd * 10 / 3.6 - cur_spd * 10 / 3.6)
        veh_mins_lost = (delay_per_veh_sec / 60.0) * vcount * 0.15

        mit_drop = ((base_spd - mit_spd) / max(base_spd, 0.01)) * 100
        recovery = ((speed_drop - mit_drop) / max(speed_drop, 0.01) * 100) if speed_drop > 0 else 0

        junction_score = 1.0 + row["pct_junction"] * 2.0
        vehicle_score = row["avg_vehicle_impact"] / 2.5
        peak_score = 1.0 + row["pct_peak"] * 2.0
        priority = speed_drop * junction_score * vehicle_score * peak_score

        loc_name = str(row.get("location", "")).split(",")[0].strip()

        records.append({
            "rank": len(records) + 1,
            "cluster": row["cluster"],
            "location": loc_name,
            "center_lat": row["lat"],
            "center_lng": row["lng"],
            "violation_count": vcount,
            "violation_density": round(density, 4),
            "pct_at_junction": round(row["pct_junction"] * 100, 1),
            "pct_peak_hours": round(row["pct_peak"] * 100, 1),
            "avg_vehicle_impact": round(row["avg_vehicle_impact"], 2),
            "top_vehicle": row.get("top_vehicle", ""),
            "baseline_speed": round(base_spd, 3),
            "current_speed": round(cur_spd, 3),
            "mitigated_speed": round(mit_spd, 3),
            "speed_drop_pct": round(speed_drop, 1),
            "travel_time_increase_pct": round(tt_increase, 1),
            "veh_mins_lost_day": round(veh_mins_lost, 1),
            "mitigation_recovery_pct": round(recovery, 1),
            "avg_queue_current": round(current["queue_mean"], 1),
            "throughput_current": round(current["throughput_mean"], 1),
            "priority_score": round(priority, 1),
        })

        if (idx + 1) % 10 == 0:
            log(f"  Simulated {idx + 1}/{len(top)} hotspots")

    enriched = pd.DataFrame(records)
    enriched = enriched.sort_values("priority_score", ascending=False).reset_index(drop=True)
    enriched["rank"] = range(1, len(enriched) + 1)

    valid = enriched["priority_score"].dropna()
    q33, q66 = np.percentile(valid, [33, 66]) if len(valid) > 2 else (0, 1)
    enriched["tier"] = enriched["priority_score"].apply(
        lambda s: "Critical" if s >= q66 else ("High" if s >= q33 else "Medium")
    )

    total_mins = enriched["veh_mins_lost_day"].sum()
    log(f"  Total vehicle-mins lost/day: {total_mins:,.0f}")
    log(f"  Avg speed drop: {enriched['speed_drop_pct'].mean():.1f}%")
    log(f"  Critical: {(enriched['tier']=='Critical').sum()}, "
        f"High: {(enriched['tier']=='High').sum()}, "
        f"Medium: {(enriched['tier']=='Medium').sum()}")

    enriched.to_csv(OUTPUT_DIR / "enriched_hotspots.csv", index=False)
    log(f"  Saved: enriched_hotspots.csv")
    return enriched


# ─── 4. PREDICTION MODEL ────────────────────────────────────────────────

def train_prediction(df):
    section("STEP 4: XGBOOST PREDICTION MODEL")

    from sklearn.model_selection import TimeSeriesSplit
    from sklearn.metrics import roc_auc_score
    import xgboost as xgb

    zones = df.groupby("zone_id").agg(
        z_lat=("latitude", "mean"),
        z_lon=("longitude", "mean"),
        z_total=("id", "size"),
        z_junction_pct=("is_junction", "mean"),
    ).reset_index()

    daily_zone = df.groupby(["zone_id", "date"]).agg(
        daily_count=("id", "size"),
    ).reset_index()
    daily_zone["date"] = pd.to_datetime(daily_zone["date"])
    daily_zone["dayofweek"] = daily_zone["date"].dt.dayofweek
    daily_zone["month"] = daily_zone["date"].dt.month
    daily_zone["is_weekend"] = daily_zone["dayofweek"].isin([5, 6]).astype(int)
    daily_zone["dow_sin"] = np.sin(2 * np.pi * daily_zone["dayofweek"] / 7)
    daily_zone["dow_cos"] = np.cos(2 * np.pi * daily_zone["dayofweek"] / 7)
    daily_zone["month_sin"] = np.sin(2 * np.pi * daily_zone["month"] / 12)
    daily_zone["month_cos"] = np.cos(2 * np.pi * daily_zone["month"] / 12)
    daily_zone = daily_zone.merge(zones, on="zone_id", how="left")
    daily_zone = daily_zone.sort_values(["zone_id", "date"])

    lag_features = []
    for zid, grp in daily_zone.groupby("zone_id"):
        grp = grp.sort_values("date")
        counts = grp["daily_count"].values
        for i in range(len(grp)):
            lags = {}
            for lag in [1, 2, 3, 7, 14, 28]:
                lags[f"lag_{lag}d"] = int(counts[i - lag]) if i >= lag else 0
            lags["rolling_7d_mean"] = float(np.mean(counts[max(0, i - 7):i + 1]))
            lags["rolling_7d_std"] = float(np.std(counts[max(0, i - 7):i + 1]))
            lags["rolling_28d_mean"] = float(np.mean(counts[max(0, i - 28):i + 1]))
            lags["trend_7d"] = lags["rolling_7d_mean"] - lags["rolling_28d_mean"]
            lags["zone_id"] = zid
            lags["date"] = grp.iloc[i]["date"]
            lag_features.append(lags)

    lag_df = pd.DataFrame(lag_features)
    daily_zone = daily_zone.merge(lag_df, on=["zone_id", "date"], how="left")

    median_count = daily_zone["daily_count"].median()
    daily_zone["high_violation"] = (daily_zone["daily_count"] >= median_count * 1.5).astype(int)

    feature_cols = [
        "month", "dayofweek", "is_weekend",
        "month_sin", "month_cos", "dow_sin", "dow_cos",
        "z_total", "z_junction_pct",
        "lag_1d", "lag_2d", "lag_3d", "lag_7d", "lag_14d", "lag_28d",
        "rolling_7d_mean", "rolling_7d_std", "rolling_28d_mean", "trend_7d",
    ]
    available = [c for c in feature_cols if c in daily_zone.columns]

    X = daily_zone[available].fillna(0).values
    y = daily_zone["high_violation"].values
    log(f"  Training samples: {len(X):,} | Features: {len(available)} | Positive rate: {y.mean():.3f}")

    tscv = TimeSeriesSplit(n_splits=5)
    cv_scores = []
    for tr_idx, val_idx in tscv.split(X):
        X_tr, X_val = X[tr_idx], X[val_idx]
        y_tr, y_val = y[tr_idx], y[val_idx]
        m = xgb.XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
            scale_pos_weight=len(y_tr[y_tr == 0]) / max(len(y_tr[y_tr == 1]), 1),
            random_state=42, eval_metric="auc", early_stopping_rounds=30, verbosity=0,
        )
        m.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
        preds = m.predict_proba(X_val)[:, 1]
        cv_scores.append(roc_auc_score(y_val, preds))

    log(f"  CV AUC: {np.mean(cv_scores):.4f} (+/- {np.std(cv_scores):.4f})")

    best_n = 300
    model = xgb.XGBClassifier(
        n_estimators=best_n, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
        scale_pos_weight=len(y[y == 0]) / max(len(y[y == 1]), 1),
        random_state=42, eval_metric="auc", verbosity=0,
    )
    model.fit(X, y)

    importance = sorted(zip(available, model.feature_importances_), key=lambda x: -x[1])
    log("  Top features:")
    for fname, imp in importance[:8]:
        log(f"    {fname:<25} {imp:.4f}")

    with open(CACHE_DIR / "violation_predictor.pkl", "wb") as f:
        pickle.dump({"model": model, "feature_cols": available}, f)

    today = df["date"].max()
    tomorrow = today + timedelta(days=1)

    daily_counts = df.groupby(["zone_id", "date"]).size().reset_index(name="daily_count")
    daily_counts = daily_counts.sort_values(["zone_id", "date"])

    pred_rows = []
    for _, z in zones.iterrows():
        zid = z["zone_id"]
        zone_hist = daily_counts[daily_counts["zone_id"] == zid].sort_values("date")
        recent = zone_hist["daily_count"].values if len(zone_hist) > 0 else np.array([0])

        for hour in range(24):
            row = {
                "zone_id": zid, "z_lat": z["z_lat"], "z_lon": z["z_lon"],
                "z_total": z["z_total"], "z_junction_pct": z["z_junction_pct"],
                "month": tomorrow.month, "dayofweek": tomorrow.weekday(),
                "is_weekend": int(tomorrow.weekday() >= 5),
                "month_sin": np.sin(2 * np.pi * tomorrow.month / 12),
                "month_cos": np.cos(2 * np.pi * tomorrow.month / 12),
                "dow_sin": np.sin(2 * np.pi * tomorrow.weekday() / 7),
                "dow_cos": np.cos(2 * np.pi * tomorrow.weekday() / 7),
                "hour": hour,
            }
            for lag in [1, 2, 3, 7, 14, 28]:
                row[f"lag_{lag}d"] = int(recent[-lag]) if len(recent) >= lag else 0
            row["rolling_7d_mean"] = float(np.mean(recent[-7:]))
            row["rolling_7d_std"] = float(np.std(recent[-7:]))
            row["rolling_28d_mean"] = float(np.mean(recent[-28:]))
            row["trend_7d"] = row["rolling_7d_mean"] - row["rolling_28d_mean"]
            pred_rows.append(row)

    pred_df = pd.DataFrame(pred_rows)
    X_pred = pred_df[available].fillna(0).values
    pred_df["violation_prob"] = model.predict_proba(X_pred)[:, 1]

    hourly = pred_df.groupby(["zone_id", "hour"]).agg(
        z_lat=("z_lat", "first"), z_lon=("z_lon", "first"),
        z_total=("z_total", "first"), violation_prob=("violation_prob", "mean"),
    ).reset_index()
    hourly["risk_level"] = pd.cut(
        hourly["violation_prob"], bins=[0, 0.3, 0.5, 0.7, 1.0],
        labels=["Low", "Medium", "High", "Critical"]
    )

    zone_pred = pred_df.groupby("zone_id").agg(
        z_lat=("z_lat", "first"), z_lon=("z_lon", "first"),
        z_total=("z_total", "first"),
        mean_prob=("violation_prob", "mean"),
        max_prob=("violation_prob", "max"),
        peak_hour=("hour", lambda x: x.iloc[pred_df.loc[x.index, "violation_prob"].argmax()]),
    ).reset_index().sort_values("mean_prob", ascending=False).reset_index(drop=True)
    zone_pred["rank"] = range(1, len(zone_pred) + 1)

    zone_pred.to_csv(OUTPUT_DIR / "prediction_zones.csv", index=False)
    hourly.to_csv(OUTPUT_DIR / "prediction_hourly.csv", index=False)

    high_risk = hourly[hourly["risk_level"].isin(["High", "Critical"])]
    log(f"  High/Critical zone-hours: {len(high_risk):,}")
    log(f"  Top 5 predicted: {zone_pred.head(5)['zone_id'].tolist()}")

    return zone_pred, hourly


# ─── 5. GENERATE ALL MAPS ──────────────────────────────────────────────

def generate_maps(df, hotspots, enriched, zone_pred, hourly_pred):
    section("STEP 5: GENERATE INTERACTIVE MAPS")
    try:
        import folium
        from folium.plugins import HeatMap, MarkerCluster
    except ImportError:
        log("  Folium not available, skipping maps")
        return

    m = folium.Map(location=[12.9716, 77.5946], zoom_start=12, tiles="cartodbpositron")

    heat_data = [[r["lat"], r["lng"], r["count"] / 1000]
                 for _, r in hotspots.iterrows()]
    HeatMap(heat_data, radius=25, blur=15, max_zoom=10,
            gradient={0.4: "blue", 0.65: "lime", 0.8: "orange", 1.0: "red"}
            ).add_to(m)

    tier_colors = {"Critical": "red", "High": "orange", "Medium": "blue"}
    tier_radius = {"Critical": 22, "High": 16, "Medium": 10}

    mc = MarkerCluster(name="Hotspot Details").add_to(m)
    enriched_dict = {r["cluster"]: r for _, r in enriched.iterrows()}

    for _, r in hotspots.iterrows():
        cid = r["cluster"]
        sim = enriched_dict.get(cid, {})
        tier = sim.get("tier", "Medium")
        color = tier_colors.get(tier, "gray")

        spd_drop = sim.get("speed_drop_pct", "N/A")
        veh_mins = sim.get("veh_mins_lost_day", "N/A")
        tt_inc = sim.get("travel_time_increase_pct", "N/A")

        popup = (
            f"<b>Rank #{r.get('cluster', '?')} - {tier}</b><br>"
            f"Violations: {r['count']:,}<br>"
            f"Junction: {r['pct_junction']*100:.0f}% | Peak: {r['pct_peak']*100:.0f}%<br>"
            f"<hr>"
            f"<b>Simulation:</b><br>"
            f"Speed drop: {spd_drop}%<br>"
            f"TT increase: {tt_inc}%<br>"
            f"Veh-mins lost/day: {veh_mins}<br>"
        )

        folium.CircleMarker(
            location=[r["lat"], r["lng"]],
            radius=tier_radius.get(tier, 10),
            color=color, fill=True, fill_color=color, fill_opacity=0.6, weight=2,
            popup=folium.Popup(popup, max_width=280),
        ).add_to(mc)

    if zone_pred is not None and len(zone_pred) > 0:
        pred_fg = folium.FeatureGroup(name="Predictions (Tomorrow)").add_to(m)
        for _, r in zone_pred.head(100).iterrows():
            prob = r["mean_prob"]
            risk = "Critical" if prob > 0.7 else ("High" if prob > 0.5 else ("Medium" if prob > 0.3 else "Low"))
            color = {"Critical": "darkred", "High": "orangered", "Medium": "blue", "Low": "green"}[risk]
            folium.CircleMarker(
                location=[r["z_lat"], r["z_lon"]],
                radius=max(5, int(prob * 15)),
                color=color, fill=True, fill_color=color, fill_opacity=0.5, weight=1,
                popup=f"Zone {r['zone_id']}<br>Prob: {prob:.3f}<br>Peak: {int(r['peak_hour']):02d}:00<br>Risk: {risk}",
            ).add_to(pred_fg)

    folium.TileLayer("openstreetmap", name="Street Map").add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)

    heat_path = OUTPUT_DIR / "hotspot_heatmap.html"
    m.save(str(heat_path))
    log(f"  Updated hotspot_heatmap.html ({heat_path.stat().st_size / 1e6:.1f} MB)")

    # prediction map
    mp = folium.Map(location=[12.9716, 77.5946], zoom_start=12, tiles="cartodbpositron")
    if zone_pred is not None and len(zone_pred) > 0:
        heat_p = [[r["z_lat"], r["z_lon"], r["mean_prob"]] for _, r in zone_pred.iterrows()]
        HeatMap(heat_p, radius=25, blur=15, max_zoom=10,
                gradient={0.4: "blue", 0.65: "lime", 0.8: "orange", 1.0: "red"}
                ).add_to(mp)
        mc_p = MarkerCluster(name="Zone Predictions").add_to(mp)
        for _, r in zone_pred.head(100).iterrows():
            prob = r["mean_prob"]
            risk = "Critical" if prob > 0.7 else ("High" if prob > 0.5 else "Medium")
            color = {"Critical": "red", "High": "orange", "Medium": "blue"}[risk]
            folium.CircleMarker(
                location=[r["z_lat"], r["z_lon"]],
                radius=max(6, int(prob * 20)),
                color=color, fill=True, fill_color=color, fill_opacity=0.6, weight=2,
                popup=f"Zone {r['zone_id']}<br>Prob: {prob:.3f}<br>Peak: {int(r['peak_hour']):02d}:00",
            ).add_to(mc_p)
    folium.TileLayer("openstreetmap", name="Street Map").add_to(mp)
    folium.LayerControl(collapsed=False).add_to(mp)
    pred_path = OUTPUT_DIR / "prediction_heatmap.html"
    mp.save(str(pred_path))
    log(f"  prediction_heatmap.html ({pred_path.stat().st_size / 1e6:.1f} MB)")


# ─── MAIN ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Parking Intelligence Pipeline")
    parser.add_argument("--top-n", type=int, default=50, help="Hotspots to simulate")
    parser.add_argument("--mc-runs", type=int, default=5, help="Monte Carlo runs per scenario")
    args = parser.parse_args()

    t0 = time.time()
    log(f"  Parking Intelligence Platform")
    log(f"  Run: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log(f"  CSV: {CSV_PATH}")

    df = load_and_preprocess()
    hotspots = detect_hotspots(df)
    enriched = simulate_hotspots(hotspots, args.top_n, args.mc_runs)
    zone_pred, hourly_pred = train_prediction(df)
    generate_maps(df, hotspots, enriched, zone_pred, hourly_pred)

    from report_generator import run_report
    report_path = run_report(enriched, zone_pred, hourly_pred, df)

    elapsed = time.time() - t0
    section("PIPELINE COMPLETE")
    log(f"  Time: {elapsed:.1f}s")
    log(f"  Outputs:")
    log(f"    master_report.html        — unified dashboard")
    log(f"    enriched_hotspots.csv     — hotspots with simulation data")
    log(f"    prediction_zones.csv      — zone predictions")
    log(f"    prediction_hourly.csv     — hourly predictions")
    log(f"    prediction_heatmap.html   — prediction map")
    log(f"    hotspot_heatmap.html      — updated hotspot map")
    log(f"    city_congestion_map.html  — city-scale simulation map")
    log(f"    cache/violation_predictor.pkl — trained model")
    log(f"")
    log(f"  Open index.html to view all outputs")


if __name__ == "__main__":
    main()
