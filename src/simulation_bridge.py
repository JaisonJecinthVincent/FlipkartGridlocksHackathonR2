"""
Simulation Bridge: Connects hotspots to per-hotspot NaSch CA simulation
Runs 3 scenarios per hotspot (baseline, current, mitigated) with Monte Carlo
Outputs: speed_drop_pct, travel_time_increase_pct, veh_mins_lost_day per hotspot
"""
import sys, os, json, random, pickle
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).parent
CSV_PATH = SCRIPT_DIR.parent / "data" / "jan to may police violation_anonymized791b166.csv"
OUTPUT_DIR = SCRIPT_DIR.parent / "outputs"
CACHE_DIR = SCRIPT_DIR.parent / ".cache"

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

CA_L = 500
MAX_SPEED = 5
P_BRAKE = 0.15
TIMESTEPS = 800
WARMUP = 300
VEHICLE_DENSITY = 0.08
N_MONTE_CARLO = 5

try:
    import osmnx as ox
    OSMNX_OK = True
except Exception:
    OSMNX_OK = False

LINES = []
def log(*a):
    t = " ".join(str(x) for x in a)
    print(t)
    LINES.append(t)

def divider(c="=", w=80):
    return c * w

def section(title):
    log(); log(divider("=")); log(f"  {title}"); log(divider("="))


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
        positions = self.rng.sample(
            range(int(self.L * 0.15), int(self.L * 0.85)),
            min(n_blocks, int(self.L * 0.7))
        )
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
                        wp = np_pos - self.L
                        if occ[wp]:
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
        return np.mean(speeds) if speeds else -1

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
        return getattr(self, '_crossings', 0)


def run_single_sim(violation_density, seed, vmax=MAX_SPEED, lanes=2):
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
        "speed_std": float(np.std(speeds)) if speeds else 0,
    }


def run_monte_carlo(violation_density, n_runs=N_MONTE_CARLO, vmax=MAX_SPEED, lanes=2):
    results = []
    for i in range(n_runs):
        seed = hash((violation_density, i)) % (2**31)
        r = run_single_sim(violation_density, seed, vmax, lanes)
        results.append(r)
    return {
        "speed_mean": float(np.mean([r["speed"] for r in results])),
        "speed_std": float(np.std([r["speed"] for r in results])),
        "queue_mean": float(np.mean([r["queue"] for r in results])),
        "queue_std": float(np.std([r["queue"] for r in results])),
        "throughput_mean": float(np.mean([r["throughput"] for r in results])),
        "throughput_std": float(np.std([r["throughput"] for r in results])),
    }


def load_hotspots():
    section("LOADING HOTSPOTS")
    df = pd.read_csv(CSV_PATH, low_memory=False)
    df["cdt"] = pd.to_datetime(df["created_datetime"], format="mixed", utc=True)
    df["hour"] = df["cdt"].dt.hour
    df["code_list"] = df["offence_code"].apply(
        lambda s: json.loads(str(s).replace("'", '"')) if pd.notna(s) else []
    )
    pk = df["code_list"].apply(
        lambda codes: any(str(c) in PARKING_CODES for c in codes)
    )
    df = df[pk & df["latitude"].notna() & (df["latitude"] != 0)].copy()
    log(f"  Parking violations: {len(df):,}")

    GRID_RES = 0.002
    df["cell_lat"] = (df["latitude"] / GRID_RES).round().astype(int)
    df["cell_lon"] = (df["longitude"] / GRID_RES).round().astype(int)

    hot_cells = df.groupby(["cell_lat", "cell_lon"]).agg(
        count=("id", "size"),
        lat=("latitude", "mean"),
        lng=("longitude", "mean"),
        pct_junction=("junction_name", lambda x: (x != "No Junction").mean()),
        pct_peak=("hour", lambda x: x.isin(PEAK_HOURS).mean()),
        avg_vehicle_impact=("vehicle_type", lambda x: x.map(VEHICLE_IMPACT).fillna(2.0).mean()),
        location=("location", lambda x: x.mode().iloc[0] if not x.mode().empty else ""),
    ).reset_index()
    hot_cells = hot_cells[hot_cells["count"] >= 20].sort_values("count", ascending=False)
    hot_cells["cluster"] = range(len(hot_cells))

    grid_m = GRID_RES * 111320
    log(f"  Grid: ~{grid_m:.0f}m x {grid_m:.0f}m")
    log(f"  Hotspots (>=20 violations): {len(hot_cells)}")

    return df, hot_cells


def simulate_per_hotspot(hotspots, top_n=50):
    section("SIMULATING PER-HOTSPOT")

    top = hotspots.head(top_n).copy()

    baseline_results = run_monte_carlo(0.0)
    log(f"  Baseline: speed={baseline_results['speed_mean']:.3f}")
    log(f"  Road: L={CA_L}, lanes=2, vmax={MAX_SPEED}, density={VEHICLE_DENSITY}")

    sim_records = []
    for idx, row in top.iterrows():
        vcount = row["count"]
        density = min(0.15, vcount / 3000)
        loc_name = str(row.get("location", "")).split(",")[0].strip()

        current = run_monte_carlo(density)
        mitigated = run_monte_carlo(density * 0.5)

        base_spd = baseline_results["speed_mean"]
        cur_spd = current["speed_mean"]
        mit_spd = mitigated["speed_mean"]

        speed_drop_pct = ((base_spd - cur_spd) / max(base_spd, 0.01)) * 100
        travel_time_increase_pct = (1.0 / max(1.0 - speed_drop_pct / 100, 0.01) - 1.0) * 100

        avg_vehicle_length_m = 4.5
        avg_veh_speed_cells = cur_spd
        avg_veh_speed_kmh = avg_veh_speed_cells * 10
        avg_veh_speed_ms = max(avg_veh_speed_kmh / 3.6, 0.5)

        delay_per_veh_sec = (base_spd * 10 / 3.6 - cur_spd * 10 / 3.6)
        veh_mins_lost_day = (delay_per_veh_sec / 60.0) * vcount * 0.15

        mitigation_recovery = ((speed_drop_pct - ((base_spd - mit_spd) / max(base_spd, 0.01) * 100))
                              / max(speed_drop_pct, 0.01) * 100)

        peak_fraction = row["pct_peak"]
        junction_score = 1.0 + row["pct_junction"] * 2.0
        vehicle_score = row["avg_vehicle_impact"] / 2.5
        priority_score = speed_drop_pct * junction_score * vehicle_score * (1.0 + peak_fraction * 2.0)

        sim_records.append({
            "rank": len(sim_records) + 1,
            "cluster": row["cluster"],
            "location": loc_name,
            "center_lat": row["lat"],
            "center_lng": row["lng"],
            "violation_count": vcount,
            "violation_density": round(density, 4),
            "pct_at_junction": round(row["pct_junction"] * 100, 1),
            "pct_peak_hours": round(row["pct_peak"] * 100, 1),
            "avg_vehicle_impact": round(row["avg_vehicle_impact"], 2),
            "baseline_speed": round(base_spd, 3),
            "current_speed": round(cur_spd, 3),
            "mitigated_speed": round(mit_spd, 3),
            "speed_drop_pct": round(speed_drop_pct, 1),
            "travel_time_increase_pct": round(travel_time_increase_pct, 1),
            "veh_mins_lost_day": round(veh_mins_lost_day, 1),
            "mitigation_recovery_pct": round(mitigation_recovery, 1),
            "avg_queue_current": round(current["queue_mean"], 1),
            "avg_queue_mitigated": round(mitigated["queue_mean"], 1),
            "throughput_current": round(current["throughput_mean"], 1),
            "priority_score": round(priority_score, 1),
        })

        if (idx + 1) % 10 == 0:
            log(f"  Simulated {idx + 1}/{len(top)} hotspots")

    enriched = pd.DataFrame(sim_records)
    enriched = enriched.sort_values("priority_score", ascending=False).reset_index(drop=True)
    enriched["rank"] = range(1, len(enriched) + 1)

    q33, q66 = np.percentile(enriched["priority_score"], [33, 66])
    enriched["tier"] = enriched["priority_score"].apply(
        lambda s: "Critical" if s >= q66 else ("High" if s >= q33 else "Medium")
    )

    total_veh_mins = enriched["veh_mins_lost_day"].sum()
    total_veh_hours = total_veh_mins / 60
    total_veh_days = total_veh_hours / 24
    avg_speed_drop = enriched["speed_drop_pct"].mean()
    critical_count = (enriched["tier"] == "Critical").sum()

    log(f"  Completed {len(enriched)} hotspot simulations")
    log(f"  Total vehicle-minutes lost per day: {total_veh_mins:,.0f}")
    log(f"  Total vehicle-hours lost per day: {total_veh_hours:,.0f}")
    log(f"  Average speed drop: {avg_speed_drop:.1f}%")
    log(f"  Critical hotspots: {critical_count}")

    return enriched


def save_enriched(enriched):
    section("SAVING ENRICHED HOTSPOT DATA")
    out_path = OUTPUT_DIR / "enriched_hotspots.csv"
    enriched.to_csv(out_path, index=False)
    log(f"  Saved: {out_path}")
    return out_path


def run_simulation_bridge():
    df, hotspots = load_hotspots()
    enriched = simulate_per_hotspot(hotspots, top_n=min(50, len(hotspots)))
    out_path = save_enriched(enriched)

    section("SIMULATION BRIDGE COMPLETE")
    log(f"  Enriched hotspots: {len(enriched)}")
    log(f"  Columns: {list(enriched.columns)}")

    return df, hotspots, enriched


if __name__ == "__main__":
    run_simulation_bridge()
