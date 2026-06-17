"""Automated SUMO corridor runner: place violations, run simulation, return per-edge speeds."""

import os, sys
from datetime import datetime
from pathlib import Path
from collections import defaultdict
import numpy as np

w = lambda *a: print(*a)

CALIB_DIR = Path(__file__).parent
SUMO_NETS = CALIB_DIR / "sumo_nets"

WARMUP = 300
RUN_STEPS = 1800

# Cache edge lengths from .net.xml for departPos clamping
_EDGE_LENGTHS = {}

def _get_edge_lengths(net_file):
    """Parse .net.xml to get length of each edge in meters."""
    import xml.etree.ElementTree as ET
    if net_file in _EDGE_LENGTHS:
        return _EDGE_LENGTHS[net_file]
    tree = ET.parse(net_file)
    root = tree.getroot()
    lengths = {}
    for edge in root.findall("edge"):
        eid = edge.get("id")
        if eid and not eid.startswith(":"):
            for lane in edge.findall("lane"):
                lengths[eid] = float(lane.get("length", 1000))
                break
    _EDGE_LENGTHS[net_file] = lengths
    return lengths


def _make_rou_xml(corridor, violations_per_edge=None, flow_rate=300, slow_speed=1.0):
    """Create .rou.xml with routes, background flow, and slow-moving violation vehicles.

    Violation vehicles move at `slow_speed` m/s, acting as moving bottlenecks.
    More viol vehicles = more congestion = graduated speed drop.
    """
    name = corridor["name"]
    sumo_edges = corridor["sumo_edge_order"]
    rou_file = SUMO_NETS / f"{name}.rou.xml"
    violations_per_edge = violations_per_edge or {}
    ln = corridor["gk"][0]  # number of lanes from group key

    # Get lane lengths to cap departPos
    edge_lengths = _get_edge_lengths(corridor["net_file"])
    viol_length = 4.5  # vehicle length (m)

    with open(rou_file, "w") as f:
        f.write('<?xml version="1.0"?>\n')
        f.write('<routes>\n')
        f.write('  <vType id="car" accel="2.6" decel="4.5" sigma="0.5" length="4.5" maxSpeed="55" imgFile="car.png" color="0.2,0.5,1.0"/>\n')
        f.write('  <vType id="bus" accel="1.2" decel="3.0" sigma="0.4" length="12.0" maxSpeed="40" imgFile="bus.png" color="1.0,0.8,0.0" width="2.5"/>\n')
        f.write('  <vType id="auto" accel="1.8" decel="3.5" sigma="0.5" length="3.5" maxSpeed="35" imgFile="auto.png" color="0.0,0.9,0.5" width="1.8"/>\n')
        f.write('  <vType id="truck" accel="1.0" decel="2.5" sigma="0.3" length="10.0" maxSpeed="40" imgFile="truck.png" color="0.8,0.4,0.1"/>\n')
        f.write('  <vType id="2w" accel="3.0" decel="5.0" sigma="0.6" length="2.0" maxSpeed="50" imgFile="bike.png" color="0.9,0.2,0.6" width="1.0"/>\n')
        # Slow violation vehicle — bright red car image
        f.write(f'  <vType id="slow_viol" accel="0.5" decel="0.5" length="4.5" maxSpeed="{slow_speed}" imgFile="car.png" color="1.0,0.0,0.0"/>\n')
        # Main route: through all edges in order
        edge_str = " ".join(sumo_edges)
        f.write(f'  <route id="main" edges="{edge_str}"/>\n')
        # Background traffic flows by class (total = flow_rate)
        total = max(flow_rate, 1)
        ratios = {"car": 0.50, "bus": 0.05, "auto": 0.13, "truck": 0.07, "2w": 0.25}
        for vt, ratio in ratios.items():
            veh_rate = int(total * ratio)
            if veh_rate > 0:
                f.write(f'  <flow id="flow_{vt}" type="{vt}" route="main" begin="0" end="1800" vehsPerHour="{veh_rate}"/>\n')
        # Slow violation vehicles — staggered depart, spread across lanes
        viol_idx = 0
        for eid in sumo_edges:
            n_viol = violations_per_edge.get(eid, 0)
            max_pos = edge_lengths.get(eid, 1000) - viol_length - 5  # leave 5m margin
            for i in range(min(n_viol, 40)):
                lane = i % ln
                depart = 1 + viol_idx * 8  # stagger departures by 8s
                pos = min((i // ln) * 6 + 2, max_pos)  # cap at lane length
                vid = f"viol_{eid}_{i}"
                f.write(f'  <vehicle id="{vid}" type="slow_viol" route="main" '
                        f'depart="{depart}" departLane="{lane}" '
                        f'departPos="{pos}" departSpeed="{slow_speed}"/>\n')
                viol_idx += 1
        f.write('</routes>\n')
    return rou_file


def _make_sumo_cfg(corridor, seed=42):
    """Create .sumocfg for the corridor."""
    name = corridor["name"]
    net_file = corridor["net_file"]
    cfg_file = SUMO_NETS / f"{name}.sumocfg"
    with open(cfg_file, "w") as f:
        f.write('<?xml version="1.0"?>\n')
        f.write('<configuration>\n')
        f.write('  <input>\n')
        f.write(f'    <net-file value="{net_file.resolve()}"/>\n')
        f.write(f'    <route-files value="{name}.rou.xml"/>\n')
        f.write('  </input>\n')
        f.write('  <time>\n')
        f.write(f'    <begin value="0"/>\n')
        f.write(f'    <end value="{RUN_STEPS}"/>\n')
        f.write('  </time>\n')
        f.write('  <processing>\n')
        f.write('    <ignore-route-errors value="true"/>\n')
        f.write('    <time-to-teleport value="-1"/>\n')
        f.write('  </processing>\n')
        f.write('</configuration>\n')
    return cfg_file


def get_edge_violations(em, corridor):
    """Get violation counts for each SUMO edge in the corridor from the em dict."""
    result = {}
    for osm_pair, sumo_eid in corridor["sumo_edges"].items():
        u, v = osm_pair
        for ek, ed in em.items():
            if ek[0] == u and ek[1] == v:
                result[sumo_eid] = ed["cnt"]
                break
        else:
            result[sumo_eid] = 0
    return result


def run_sumo_corridor(corridor, violations_per_edge, seed=42, flow_rate=300, slow_speed=1.0):
    """
    Run SUMO on a corridor with given violations (slow-moving vehicles).

    Parameters
    ----------
    corridor : dict
        Must have: name, net_file, sumo_edges, sumo_edge_order.
    violations_per_edge : dict
        {sumo_edge_id: violation_count}
    seed : int
    flow_rate : int
        Background flow in veh/h (default 300)
    slow_speed : float
        Speed of violation vehicles in m/s (default 1.0 ≈ 3.6 km/h)

    Returns
    -------
    dict {sumo_edge_id: mean_speed}
    """
    import traci

    name = corridor["name"]
    sumo_edges = corridor["sumo_edge_order"]

    _make_rou_xml(corridor, violations_per_edge, flow_rate=flow_rate, slow_speed=slow_speed)
    cfg_file = _make_sumo_cfg(corridor, seed)

    sumo_cmd = [
        "sumo",
        "-c", str(cfg_file),
        "--seed", str(seed),
        "--no-warnings", "true",
        "--duration-log.statistics", "false",
    ]

    traci.start(sumo_cmd)
    try:
        edge_speeds = defaultdict(list)
        sumo_t0 = datetime.now()
        for step in range(RUN_STEPS):
            traci.simulationStep()
            if step > WARMUP and step % 60 == 0:
                for eid in sumo_edges:
                    try:
                        spd = traci.edge.getLastStepMeanSpeed(eid)
                        edge_speeds[eid].append(spd)
                    except Exception:
                        pass
            if step > 0 and (step % 300 == 0 or step == RUN_STEPS - 1):
                pct = step / RUN_STEPS * 100
                elapsed = (datetime.now() - sumo_t0).total_seconds()
                eta = (elapsed / step) * (RUN_STEPS - step) if step > 0 else 0
                w(f"      [SUMO] step {step}/{RUN_STEPS} ({pct:.0f}%) | elapsed {elapsed:.0f}s | ETA {eta:.0f}s")

        result = {eid: float(np.mean(spds)) if spds else 0.0
                  for eid, spds in edge_speeds.items()}
    finally:
        traci.close()

    return result


def run_corridor_levels(corridor, em, levels, seed=42, flow_rate=300):
    """Run SUMO at multiple violation levels for a corridor.
    Returns {level: {sumo_edge_id: mean_speed}}
    """
    base_violations = get_edge_violations(em, corridor)
    results = {}
    for nv in levels:
        scaled = {eid: max(0, int(nv * base_violations.get(eid, 0) / max(sum(base_violations.values()), 1)))
                  for eid in corridor["sumo_edge_order"]}
        results[nv] = run_sumo_corridor(corridor, scaled, seed + nv, flow_rate=flow_rate)
        w(f"    viol_level={nv}: { {eid: f'{results[nv][eid]:.2f}' for eid in results[nv]} }")
    return results


if __name__ == "__main__":
    sys.path.insert(0, str(CALIB_DIR.parent))
    from city_network_sim import *
    from calibration.corridors import ALL_CORRIDORS, COLLECTOR_2L, LOCAL_1L_SIG

    w("Testing SUMO runner...")
    G = ox.load_graphml(str(GRAPH_FILE))
    df = load_data()
    em = map_all_violations(df, G)

    for name, cor_def in [("local_1l_sig", LOCAL_1L_SIG), ("collector_2l", COLLECTOR_2L)]:
        corridor = dict(cor_def)
        corridor["net_file"] = SUMO_NETS / f"{corridor['name']}.net.xml"
        w(f"\nRunning: {name} (flow_rate=300)")
        r = run_corridor_levels(corridor, em, [0, 5, 20, 50, 100, 200], seed=42, flow_rate=300)
        w(f"Done")
