"""
Full calibration pipeline: SUMO + CA comparison on corridors.
Runs all violation levels, saves results JSON, prints summary table.
"""
import sys, json, numpy as np
from datetime import datetime
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).parent.parent))
from city_network_sim import *
from calibration.corridors import ARTERIAL_3L, LOCAL_1L_SIG
from calibration.sumo_runner import run_sumo_corridor, SUMO_NETS

TRIAL_LEVELS = [0, 5, 10, 20, 50, 100, 200, 500]
RESULTS_FILE = Path(__file__).parent / "calibration_results.json"

def run_ca_corridor(corridor, em, levels, p_brake=0.15, density=0.08):
    """Run CA simulation for a corridor at given violation levels."""
    ln = corridor["gk"][0]
    edges = corridor["edges"]
    # Build class composition from edge types
    td = defaultdict(int)
    for ek in edges:
        if ek in em:
            for vt, c in em[ek].get("types", {}).items():
                td[vt] += c
    cp = class_pcts(td)

    import city_network_sim as cns
    cns.P_BRAKE = p_brake
    cns.DENSITY = density
    globals()["P_BRAKE"] = p_brake
    globals()["DENSITY"] = density

    base_seed = abs(hash(corridor["name"])) % 100000
    layout = build_base_layout(ln, cp, base_seed)

    results = {}
    for nv in levels:
        seed = base_seed + nv * 79 + 1
        spd = sim_with_layout(layout, nv, seed)
        results[nv] = spd
    return results

def run_sumo_calibration(corridor, em, levels, flow_rate=300, slow_speed=1.0):
    """Run SUMO for a corridor at given violation levels."""
    results = {}
    for nv in levels:
        scaled = {eid: nv for eid in corridor["sumo_edge_order"]}
        w(f"  SUMO nv={nv}...")
        r = run_sumo_corridor(corridor, scaled, seed=42+nv, flow_rate=flow_rate, slow_speed=slow_speed)
        mean_spd = np.mean([r[eid] for eid in corridor["sumo_edge_order"]])
        results[nv] = float(mean_spd)
    return results

def main():
    t0 = datetime.now()
    w("="*60)
    w("SUMO vs CA CALIBRATION")
    w("="*60)

    # Load data
    w("\nLoading data...")
    G = ox.load_graphml(str(GRAPH_FILE))
    df = load_data()
    em = map_all_violations(df, G)
    w(f"  {len(em)} violation edges loaded")

    all_results = {}

    for name, cor_def, flow, slow_spd in [
        ("arterial_3l", ARTERIAL_3L, 300, 1.0),
        ("local_1l_sig", LOCAL_1L_SIG, 300, 1.0),
    ]:
        corridor = dict(cor_def)
        corridor["net_file"] = SUMO_NETS / f"{corridor['name']}.net.xml"
        w(f"\n{'-'*50}")
        w(f"Corridor: {name} ({corridor['gk'][1]} {corridor['gk'][0]}l)")

        # SUMO
        w("  Running SUMO...")
        sumo_r = run_sumo_calibration(corridor, em, TRIAL_LEVELS, flow_rate=flow, slow_speed=slow_spd)

        # CA
        w("  Running CA...")
        ca_r = run_ca_corridor(corridor, em, TRIAL_LEVELS)

        all_results[name] = {
            "gk": list(corridor["gk"]),
            "sumo": sumo_r,
            "ca": ca_r,
        }

        # Per-level comparison
        w(f"\n  {'nv':>5}  {'SUMO km/h':>10}  {'CA km/h':>9}  {'Diff':>6}")
        w(f"  {'-'*35}")
        diffs = []
        for nv in TRIAL_LEVELS:
            sv = sumo_r.get(nv, 0) * 3.6
            cv = ca_r.get(nv, 0) * 3.6
            d = sv - cv
            diffs.append(abs(d))
            w(f"  {nv:>5}  {sv:>10.1f}  {cv:>9.1f}  {d:>+6.1f}")
        rmse = np.sqrt(np.mean(np.array(diffs)**2))
        w(f"\n  RMSE: {rmse:.2f} km/h")

    # Save results
    with open(RESULTS_FILE, "w") as f:
        json.dump(all_results, f, indent=2)
    w(f"\nResults saved to: {RESULTS_FILE}")

    elapsed = (datetime.now() - t0).total_seconds()
    w(f"Total runtime: {elapsed/60:.1f} minutes")

if __name__ == "__main__":
    main()
