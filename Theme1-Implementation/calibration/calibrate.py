"""Calibration: grid search CA parameters to match SUMO speed curves."""

import sys, os, json
from datetime import datetime
from pathlib import Path
from collections import defaultdict
import numpy as np

CALIB_DIR = Path(__file__).parent
sys.path.insert(0, str(CALIB_DIR.parent))

from city_network_sim import *
from calibration.corridors import ALL_CORRIDORS, ARTERIAL_3L, COLLECTOR_2L, LOCAL_1L_SIG
from calibration.sumo_runner import run_sumo_corridor, get_edge_violations, SUMO_NETS

TRIAL_LEVELS = [0, 5, 20, 50, 100, 200]

w = lambda *a: print(*a)


def run_ca_corridor(corridor, p_brake=0.15, density=0.08, viol_severity=1.0):
    """
    Run CA simulation mimicking a corridor layout.
    Returns {viol_level: mean_speed} across edges in corridor.
    """
    ln = corridor["gk"][0]
    edges = corridor["edges"]
    gk = corridor["gk"]

    # Build CA class composition from edge types in corridor
    td = defaultdict(int)
    for ek in edges:
        if ek in em:
            for vt, c in em[ek].get("types", {}).items():
                td[vt] += c
    cp = class_pcts(td)

    # CA constants - use passed params
    global P_BRAKE, DENSITY
    orig_p_brake = P_BRAKE
    orig_density = DENSITY
    # Override module-level constants
    import city_network_sim as cns
    cns.P_BRAKE = p_brake
    cns.DENSITY = density
    # Reload for current scope
    globals()["P_BRAKE"] = p_brake
    globals()["DENSITY"] = density

    base_seed = abs(hash(corridor["name"])) % 100000
    layout = build_base_layout(ln, cp, base_seed)
    total_viol = sum(em.get(ek, {}).get("cnt", 0) for ek in edges)

    results = {}
    for nv in TRIAL_LEVELS:
        # Scale violations proportionally
        if total_viol > 0:
            edge_viol = {ek: max(0, int(nv * em.get(ek, {}).get("cnt", 0) / total_viol))
                         for ek in edges}
        else:
            edge_viol = {}

        # Run CA with effective violation count
        eff_nv = max(0, int(nv * viol_severity))
        seed = base_seed + nv * 79 + 1
        spd = sim_with_layout(layout, eff_nv, seed)
        results[nv] = spd

    # Restore original values
    cns.P_BRAKE = orig_p_brake
    cns.DENSITY = orig_density
    globals()["P_BRAKE"] = orig_p_brake
    globals()["DENSITY"] = orig_density

    return results


def corridor_mean_speed(sumo_result):
    """Average speed across all edges in the corridor."""
    speeds = [v for v in sumo_result.values() if v > 0]
    return np.mean(speeds) if speeds else 0.0


def calibrate_corridor(corridor, em, sumo_results):
    """Grid search CA params to match SUMO speed curves for one corridor."""
    best = {"rmse": float("inf"), "params": {}}
    combos = [(p, d, v) for p in [0.10, 0.15, 0.20] for d in [0.06, 0.08, 0.10] for v in [0.8, 1.0, 1.2]]
    total = len(combos)
    grid_t0 = datetime.now()
    for ci, (p_brake, density, viol_sev) in enumerate(combos):
        pct = (ci + 1) / total * 100
        elapsed = (datetime.now() - grid_t0).total_seconds()
        eta = (elapsed / (ci + 1)) * (total - ci - 1) if ci + 1 < total else 0
        w(f"    [{datetime.now():%H:%M:%S}] Grid {ci+1}/{total} ({pct:.0f}%) | elapsed {elapsed/60:.0f}m {elapsed%60:.0f}s | ETA {eta/60:.0f}m {eta%60:.0f}s | p_brake={p_brake} density={density} sev={viol_sev}")
        ca_r = run_ca_corridor(corridor, p_brake, density, viol_sev)
        rmse = np.sqrt(np.mean([
            (corridor_mean_speed(ca_r.get(nv, {})) -
             corridor_mean_speed(sumo_results.get(nv, {})))**2
            for nv in TRIAL_LEVELS
        ]))
        if rmse < best["rmse"]:
            best = {"rmse": rmse, "params": {
                "p_brake": p_brake, "density": density,
                "viol_severity": viol_sev
            }}
            w(f"      → new best RMSE={rmse:.3f}")
    return best


def main():
    global em
    w("="*60)
    w("SUMO CALIBRATION PIPELINE")
    w("="*60)

    # Load data
    w("\nLoading data...")
    G = ox.load_graphml(str(GRAPH_FILE))
    df = load_data()
    em = map_all_violations(df, G)

    calibration = {}
    cal_t0 = datetime.now()

    for ci, corridor in enumerate(ALL_CORRIDORS):
        name = corridor["name"]
        gk = corridor["gk"]
        corridor["net_file"] = SUMO_NETS / f"{name}.net.xml"
        cal_pct = (ci + 1) / len(ALL_CORRIDORS) * 100
        cal_elapsed = (datetime.now() - cal_t0).total_seconds()
        w(f"\n{'─'*50}")
        w(f"[{datetime.now():%H:%M:%S}] Corridor {ci+1}/{len(ALL_CORRIDORS)} ({cal_pct:.0f}%) | elapsed {cal_elapsed/60:.0f}m | {name} ({gk[1]}, {gk[0]}l)")

        # Step 1: Run SUMO at multiple levels
        w("  Running SUMO at 6 violation levels...")
        sumo_results = {}
        base_viol = get_edge_violations(em, corridor)
        for nv in TRIAL_LEVELS:
            total_base = sum(base_viol.values()) or 1
            scaled = {eid: max(0, int(nv * base_viol.get(eid, 0) / total_base))
                      for eid in corridor["sumo_edge_order"]}
            w(f"    nv={nv:3d}...")
            sumo_results[nv] = run_sumo_corridor(corridor, scaled, seed=42 + nv)
            ms = corridor_mean_speed(sumo_results[nv])
            w(f"      speed={ms:.2f}")

        # Step 2: Run CA at same levels
        w("  Running CA grid search (27 combos)...")
        best = calibrate_corridor(corridor, em, sumo_results)
        w(f"  Best params: {best['params']}, RMSE: {best['rmse']:.3f}")

        calibration[str(gk)] = best["params"]

        # Save interim results
        w("  Saving interim calibration...")
        with open(CALIB_DIR / "params.json", "w") as f:
            json.dump(calibration, f, indent=2)

    total_elapsed = (datetime.now() - cal_t0).total_seconds()
    w(f"\n{'='*60}")
    w("CALIBRATION COMPLETE")
    w(f"  Total runtime: {total_elapsed/60:.1f} minutes")
    w(f"  Results saved to: {CALIB_DIR / 'params.json'}")
    w(json.dumps(calibration, indent=2))


if __name__ == "__main__":
    main()
