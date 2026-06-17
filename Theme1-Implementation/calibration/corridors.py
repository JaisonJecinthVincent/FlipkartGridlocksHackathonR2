"""Corridor definitions for SUMO calibration.

Each corridor is a connected path of edges with:
  - OSMnx edge tuples (u, v, k) for CA-side lookup
  - SUMO edge IDs for SUMO-side simulation
  - from/to OSM node mapping for cross-referencing

The sumo_edges dict maps: OSM node_pair -> SUMO edge_id
"""

from pathlib import Path

CALIB_DIR = Path(__file__).parent


# ── Corridor 1: Arterial (3-lane secondary) ──────────────────────────
# Seed: (562174791, 12301712499, 0) — 3 lanes, secondary highway, 1065m, 1971 viol
# SUMO edges read from arterial_3l.net.xml
ARTERIAL_3L = {
    "name": "arterial_3l",
    "gk": (3, "arterial"),
    "seed_edge": (562174791, 12301712499, 0),
    "nodes": [562174791, 12301712499, 12074579672],
    "edges": [
        (562174791, 12301712499, 0),
        (12301712499, 12074579672, 0),
    ],
    "length_m": 1261,
    # Map OSM (from, to) -> SUMO edge_id
    "sumo_edges": {
        (562174791, 12301712499): "898417531",
        (12301712499, 12074579672): "1530791504",
    },
    # Ordered list of SUMO edge IDs in the corridor direction
    "sumo_edge_order": ["898417531", "1530791504"],
}

# ── Corridor 2: Collector (2-lane secondary) ─────────────────────────
# Seed: (9994790366, 2829453028, 0) — 2 lanes, secondary, 313m, 3743 viol
COLLECTOR_2L = {
    "name": "collector_2l",
    "gk": (2, "collector"),
    "seed_edge": (9994790366, 2829453028, 0),
    "nodes": [9994790366, 2829453028, 13088924516, 2080209194],
    "edges": [
        (9994790366, 2829453028, 0),
        (2829453028, 13088924516, 0),
        (13088924516, 2080209194, 0),
        (2080209194, 13088924516, 0),  # reverse direction
        (13088924516, 9994790365, 0),
    ],
    "length_m": 857,
    "sumo_edges": {
        (9994790366, 2829453028): "1103051546",
        (2829453028, 13088924516): "1067043217",
        (13088924516, 2080209194): "228607408",   # forward
        (2080209194, 13088924516): "1177607102",   # reverse
        (13088924516, 9994790365): "1150795411",
    },
    "sumo_edge_order": ["1103051546", "1067043217", "228607408", "1177607102", "1150795411"],
}

# ── Corridor 3: Local 1-lane with signals (for S2 calibration) ──────
# Seed: (287905080, 287904822, 0) — 1 lane, tertiary, 187m, 1581 viol
# Has traffic_signals at node 287905080 and node 343594553
LOCAL_1L_SIG = {
    "name": "local_1l_sig",
    "gk": (1, "local"),
    "seed_edge": (287905080, 287904822, 0),
    "nodes": [287905080, 287904822, 1449013782, 578141801, 343594553, 287905127],
    "edges": [
        (287905080, 287904822, 0),
        (287904822, 1449013782, 0),
        (1449013782, 578141801, 0),
        (578141801, 343594553, 0),
        (343594553, 287905127, 0),
    ],
    "length_m": 565,
    "signal_nodes": [287905080, 343594553],
    "sumo_edges": {
        (287905080, 287904822): "1006955014",
        (287904822, 1449013782): "1237181633",
        (1449013782, 578141801): "341555493",
        (578141801, 343594553): "1443305932",
        (343594553, 287905127): "1527699275",
    },
    "sumo_edge_order": ["1006955014", "1237181633", "341555493", "1443305932", "1527699275"],
}

ALL_CORRIDORS = [ARTERIAL_3L, COLLECTOR_2L, LOCAL_1L_SIG]
