"""Quick test: run SUMO with slow-moving violation vehicles."""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from city_network_sim import *
from calibration.corridors import ALL_CORRIDORS, ARTERIAL_3L, LOCAL_1L_SIG
from calibration.sumo_runner import run_sumo_corridor, SUMO_NETS

w = lambda *a: print(*a)

# Load data
G = ox.load_graphml(str(GRAPH_FILE))
df = load_data()
em = map_all_violations(df, G)

# Test arterial_3l and local_1l_sig
for name, cor_def in [("arterial_3l", ARTERIAL_3L), ("local_1l_sig", LOCAL_1L_SIG)]:
    corridor = dict(cor_def)
    corridor["net_file"] = SUMO_NETS / f"{corridor['name']}.net.xml"
    w(f"\nCorridor: {corridor['name']}, edges: {corridor['sumo_edge_order']}, lanes: {corridor['gk'][0]}")

    for nv in [0, 10, 100]:
        scaled = {eid: nv for eid in corridor["sumo_edge_order"]}
        w(f"  nv={nv}...")
        r = run_sumo_corridor(corridor, scaled, seed=42+nv, flow_rate=300, slow_speed=1.0)
        speeds = [r[eid] for eid in corridor["sumo_edge_order"]]
        mean_spd = sum(speeds)/len(speeds)
        w(f"    edge speeds: {[f'{spd*3.6:.1f}' for spd in speeds]} km/h | mean={mean_spd*3.6:.1f} km/h")
