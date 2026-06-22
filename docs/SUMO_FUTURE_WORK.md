# SUMO Integration — Future Work Plan

## Overview

Eclipse SUMO (Simulation of Urban MObility) is a full-featured microscopic traffic simulator with:
- Lane-changing, intersection logic, traffic signals, roundabouts
- Multi-modal traffic (cars, buses, trucks, bikes, pedestrians)
- Built-in routing, OD matrix support
- Python API (`traci`) for real-time control
- Network import from OSM via `netconvert` or `osmWebWizard`

This document outlines how SUMO integrates with the existing CA-based pipeline, from lightweight calibration to a full hybrid architecture.

---

## Why SUMO?

| Capability | Current CA | SUMO | Impact |
|-----------|-----------|------|--------|
| Intersection modeling | ❌ None | ✅ Full (signal, stop, yield, roundabout) | Queue spillback at junctions |
| Lane-changing / overtaking | ❌ Single-lane perps only | ✅ Continuous lane-change models | Indian mixed-traffic realism |
| Traffic signals | ❌ None | ✅ Cycle-based with phase plans | Signal-related violation impact |
| Multi-modal | ⚠️ 6 classes, no interaction | ✅ Separate lanes, speeds, lengths | Bus-only lane violations |
| Route assignment | ❌ Random ring road | ✅ OD-based shortest path | Realistic congestion patterns |
| Time-of-day | ⚠️ Manual bins | ✅ Built-in demand profiles | Peak vs off-peak dynamics |
| City-wide scale (250K nodes) | ✅ ~3min | ❌ Would crash (30+ GB) | N/A — use CA city-wide |
| Colocated parking obstacles | ❌ Cell-level bool | ✅ Stopped vehicles, parking bays | Precise lane occupancy modeling |

## Strategy: Hybrid Architecture

Keep the CA for city-wide coverage. Use SUMO for:
1. **Calibration** — tune CA parameters against SUMO ground truth on corridors
2. **Validation** — verify CA speed-drop curves match SUMO
3. **Detailed sub-model** — replace CA on high-impact zones where intersection/signal effects dominate

```
┌──────────────────────────────────────────────────────┐
│                  CITY-WIDE (CA)                       │
│  250K nodes, 619K edges, 298K violations              │
│  Run: ~3min                                           │
│  Output: per-edge speed-drop %                        │
└────────────────────┬─────────────────────────────────┘
                     │ feeds initial conditions
                     ▼
┌──────────────────────────────────────────────────────┐
│              CORRIDOR VALIDATION (SUMO)                │
│  10 representative corridors, 1-2 km each              │
│  Run: ~5-10min per corridor                            │
│  Output: calibrated CA params                          │
└────────────────────┬─────────────────────────────────┘
                     │ validates and tunes
                     ▼
┌──────────────────────────────────────────────────────┐
│        HIGH-IMPACT ZONE DETAILED MODEL (SUMO)         │
│  Top 50 congestion hotspots + signalized junctions     │
│  Run: ~15min (small network, focused)                 │
│  Output: queue length, delay, spillback chains        │
└──────────────────────────────────────────────────────┘
```

---

## Phased Roadmap

### Phase S0 — Environment Setup (~1hr)

| Step | Task | Details |
|------|------|---------|
| S0.1 | Install SUMO | Download from eclipse.dev/sumo or `winget install EclipseSUMO.SUMO` on Windows |
| S0.2 | Install Python bindings | `pip install sumo` or set `SUMO_HOME` + `%SUMO_HOME%/tools` in PATH |
| S0.3 | Verify installation | `sumo --version` and `python -c "import traci; print(traci)"` |
| S0.4 | Export Bengaluru OSM to SUMO | `netconvert --osm-files bengaluru.osm -o bengaluru.net.xml` (or osmWebWizard GUI) |
| S0.5 | Test corridor extraction | Pick 1 corridor, extract .net.xml, run `sumo-gui` to visualize |

**Deliverable**: Working SUMO + `traci` with at least one Bengaluru corridor loaded.

---

### Phase S1 — Corridor Calibration Pipeline (~4hr)

_Goal: Calibrate CA parameters (P_BRAKE, DENSITY, violation_severity) against SUMO truth._

#### S1A: Corridor Selection (~1hr)

- [ ] Select 10 corridors covering the 8 road groups, plus 2 bonus:
  - arterial_4l × 2 (e.g., Outer Ring Road, Hosur Road)
  - arterial_3l × 1 (e.g., Mysore Road)
  - arterial_2l × 1 (e.g., Old Airport Road)
  - arterial_1l × 1 (e.g., single-lane one-way)
  - collector_2l × 2 (e.g., 100 Feet Road, Bannerghatta inner)
  - collector_1l × 1
  - local_1l × 1
  - 1 truck-heavy edge (from vehicle_type data)
  - 1 signalized corridor (high intersection density)
- [ ] For each corridor, extract OSM data via `osmnx.graph_from_bbox` with the corridor bounds
- [ ] Export to SUMO `.net.xml` via `netconvert`
- [ ] Define corridor route: simple straight path through the corridor

**Data stored per corridor:**

```python
corridor = {
    "name": "ORR_4l_segment",
    "gk": (4, "arterial"),
    "length_m": 1500,
    "nodes": [n1, n2, ..., n10],
    "edges": [(u1,v1,k1), (u2,v2,k2), ...],
    "signals": [n3, n7],  # signalized nodes
    "net_file": "corridors/orr_4l.net.xml",
    "route_file": "corridors/orr_4l.rou.xml",
}
```

#### S1B: Automated SUMO Runner (~1.5hr)

- [ ] Write `run_summo_corridor(corridor, nv, seed)` — places `nv` violation obstacles on corridor edges, runs SUMO, returns per-edge mean speed
- [ ] Violation placement: via `traci.vehicle.add("viol_N", route, depart=step, pos=m, speed=0, type="stopped")`
- [ ] Background traffic: random insertion at entry node with headway ~2s
- [ ] Run duration: 1800s (30min simulated, ~2-3min real-time)
- [ ] Output: per-edge `meanSpeed` from `traci.edge.getLastStepMeanSpeed()`

```python
def run_summo_corridor(corridor, violations_per_edge, seed):
    """Run SUMO on a corridor with given violations. Return {edge_id: mean_speed}."""
    traci.start(["sumo", "-c", corridor["sumo_cfg"], "--seed", str(seed)])

    # Place violation obstacles at depart=0
    for edge_id, n_viol in violations_per_edge.items():
        for i in range(min(n_viol, 20)):  # max 20 per edge to avoid SUMO overload
            lane_idx = i % int(traci.edge.getLaneNumber(edge_id))
            pos = (i // int(traci.edge.getLaneNumber(edge_id))) * 10  # 10m spacing
            vid = f"park_{edge_id}_{i}"
            traci.vehicle.add(vid, f"route_{edge_id}", depart=0,
                              departLane=str(lane_idx), departPos=str(pos),
                              speed=0, type="parked_vehicle", color="1,0,0")

    # Run and record edge speeds every 60s
    edge_speeds = defaultdict(list)
    for step in range(1800):  # 30 min
        traci.simulationStep()
        if step > 300 and step % 60 == 0:  # warmup 5min, then every 60s
            for eid in corridor["edges"]:
                edge_speeds[eid].append(traci.edge.getLastStepMeanSpeed(eid))

    traci.close()
    return {eid: np.mean(spds) for eid, spds in edge_speeds.items()}
```

#### S1C: Calibration Loop (~1.5hr)

- [ ] For each corridor, run SUMO at violation levels: `[0, 5, 20, 50, 100, 200, 500]`
- [ ] Run CA at same levels with current parameters
- [ ] Tune CA parameters to minimize RMSE vs SUMO:

```python
def calibrate_ca(corridor, sumo_results):
    """Grid search over CA params to match SUMO speed curves."""
    best_params = {}
    best_rmse = float("inf")
    for p_brake in [0.1, 0.15, 0.20, 0.25]:
        for density in [0.06, 0.08, 0.10, 0.12]:
            for viol_sev in [0.8, 1.0, 1.2]:
                ca_results = run_ca_corridor(corridor,
                                             p_brake=p_brake,
                                             density=density,
                                             viol_severity=viol_sev)
                rmse = np.sqrt(np.mean([
                    (ca_results[nv] - sumo_results[nv])**2
                    for nv in VIOL_LEVELS[:7]
                ]))
                if rmse < best_rmse:
                    best_rmse = rmse
                    best_params = {"p_brake": p_brake, "density": density,
                                   "viol_severity": viol_sev}
    return best_params, best_rmse
```

- [ ] Store calibration results per group:

```python
calibration = {
    (4, "arterial"): {"p_brake": 0.20, "density": 0.10, "viol_severity": 1.0, "rmse": 0.12},
    (2, "collector"): {"p_brake": 0.15, "density": 0.08, "viol_severity": 1.1, "rmse": 0.15},
    ...
}
```

**Deliverable**: Calibrated CA parameters per road group, with RMSE < 0.3 speed units.

---

### Phase S2 — Signal + Intersection Calibration (~3hr)

_Goal: Use SUMO to build a signal delay model that the CA + QueueModel can replicate._

- [ ] For each signalized corridor, run SUMO with:
  - No violations (baseline) → signal delay per edge
  - With violations near signals (50m) → additional delay
- [ ] Extract relationship: `additional_delay = f(violations_near_signal, green_time_remaining, cycle_length)`
- [ ] Build a **SignalDelayModel** that feeds into the QueueModel outflow calculation:

```python
def signal_delay(edge_id, violation_count, cycle_length=60, green_ratio=0.5):
    """Return multiplier applied to QueueModel outflow."""
    base_outflow = green_ratio  # fraction of time vehicles can pass
    if violation_count == 0:
        return base_outflow
    # Each violation near signal blocks 1 lane for ~15s per cycle
    block_fraction = min(1.0, violation_count * 15 / cycle_length)
    return base_outflow * (1 - block_fraction)
```

- [ ] Validate: for 5 signalized corridors, compare queue growth from SUMO vs QueueModel + SignalDelayModel

**Deliverable**: Validated signal delay function integrated with QueueModel.

---

### Phase S3 — Spillback Validation (~2hr)

_Goal: Verify the QueueModel's spillback propagation against SUMO._

- [ ] Run SUMO on a 3-intersection corridor (e.g., 2km stretch with 3 signals)
- [ ] Place violations at the middle intersection → measure queue growth upstream
- [ ] Run QueueModel with same inputs → compare spillback distance and queue length
- [ ] Tune QueueModel parameters (capacity, queue_velocity, spillback_threshold)

```python
# Spillback comparison
sumo_queue = get_sumo_queue_lengths("corridor_3sig", violations_at_node=5)
model_queue = queue_model.run(corridor, violations=5)

for edge_id in corridor["edges"]:
    error = abs(model_queue[edge_id] - sumo_queue[edge_id])
    print(f"  {edge_id}: model={model_queue[edge_id]:.1f} m, "
          f"sumo={sumo_queue[edge_id]:.1f} m, error={error:.1f} m")
```

**Deliverable**: Validated spillback with <20% mean absolute error vs SUMO.

---

### Phase S4 — High-Impact Zone Detail Model (~3hr)

_Goal: Replace CA with SUMO for the top 50 most congested edges, embed results back into the Folium map._

- [ ] Identify top 50 edges by congestion_score from current CA pipeline
- [ ] Build a single SUMO network covering all 50 edges + their feeder networks (~5-10 km radius)
- [ ] Import violation data for those edges only
- [ ] Run detailed SUMO simulation with signals, lane-changing, mixed traffic
- [ ] Extract per-edge speed drops
- [ ] Overlay SUMO results onto the Folium map (replace CA data for those 50 edges)

```python
def build_high_impact_zone(top_50_edges, G, violations_df):
    """Extract subgraph, convert to SUMO, run detailed sim, return speed drops."""
    # 1. Find bounding box and extract subgraph
    nodes = set()
    for u, v, k in top_50_edges:
        nodes.add(u); nodes.add(v)
    # Expand by 2 hops for feeder roads
    for _ in range(2):
        for n in list(nodes):
            for u2, v2, k2 in G.in_edges(n, keys=True):
                nodes.add(u2)
            for u2, v2, k2 in G.out_edges(n, keys=True):
                nodes.add(v2)
    subG = G.subgraph(nodes)

    # 2. Export to SUMO and run
    # 3. Return {edge_key: speed_drop_pct}
```

**Deliverable**: Folium map with 50 edges showing SUMO-quality detail (lane-level precision, signal delay) while 16K+ edges still use CA.

---

### Phase S5 — Nightly Re-Run with Current Data (~1hr)

_Keep the system up to date._

- [ ] Script that re-downloads current violation data (if new data available)
- [ ] Re-runs CA pipeline with calibrated parameters
- [ ] Re-runs high-impact zone SUMO for top 50 edges
- [ ] Rebuilds Folium map
- [ ] Pushes updated HTML to GitHub Pages (optional CRON job)

**Deliverable**: Fully automated pipeline from raw data → map.

---

## Architecture Diagram (Full Hybrid)

```
                         ┌──────────────────────┐
                         │  Raw Violation CSV    │
                         │  298K rows            │
                         └──────────┬───────────┘
                                    │
                         ┌──────────▼───────────┐
                         │  load_data()          │
                         │  map_all_violations() │
                         └──────────┬───────────┘
                                    │
                    ┌───────────────┼───────────────┐
                    │               │               │
         ┌──────────▼─────────┐    │    ┌──────────▼─────────┐
         │ Is edge in top 50  │    │    │ Is edge in         │
         │ congestion score?  │    │    │ calibration        │
         └──────────┬─────────┘    │    │ corridor?          │
                    │              │    └──────────┬─────────┘
               ┌────▼────┐        │          ┌────▼────┐
               │  YES    │        │          │  YES    │
               └────┬────┘        │          └────┬────┘
                    │              │               │
         ┌──────────▼─────────┐    │    ┌──────────▼─────────┐
         │ SUMO detailed sim  │    │    │ SUMO validation    │
         │ (signals, lanes,   │    │    │ (compare CA vs     │
         │  lane-changing)    │    │    │  SUMO, use CA)     │
         └──────────┬─────────┘    │    └──────────┬─────────┘
                    │              │               │
                    │    ┌─────────▼────────┐      │
                    │    │ CA with          │      │
                    │    │ calibrated       ├──────┘
                    │    │ params per group │
                    │    └─────────┬────────┘
                    │              │
                    └──────┬───────┘
                           │
                    ┌──────▼───────┐
                    │ Merge results │
                    └──────┬───────┘
                           │
                    ┌──────▼───────┐
                    │ Folium map   │
                    │ (per-edge    │
                    │  coloring)   │
                    └──────────────┘
```

## Decision Tree

This plan supports two goals. Pick your path:

### Path A: Hackathon Demo (~10-12hr)
_Focus on visible output, not exhaustive calibration._

- [ ] **S0** (Setup) — 1hr
- [ ] **S1A** (3 corridors only, one per major group) — 0.5hr
- [ ] **S1C** (quick calibration, grid search 3×2×2) — 0.5hr
- [ ] **S4** (top 20 edges only, small zone) — 2hr
- [ ] **CA TODO Phase 0 + 1** — 8hr (per-edge mix + spillback)
- **Total: ~12hr** → City-wide CA with per-edge mix + spillback + 20 SUMO-detailed hotspots

### Path B: Research-Grade Digital Twin (~20-25hr)
_Full calibration, validation, large-scale detail._

- [ ] All S0-S5 phases — 14hr
- [ ] CA TODO Phase 0-4 — 13hr
- **Total: ~27hr** → Calibrated hybrid with time-of-day, signals, spillback, 50 SUMO-detailed zones

## Files to Create

| File | Contents |
|------|----------|
| `calibration/corridors.py` | Corridor definitions (node lists, edge lists, net_file paths) |
| `calibration/sumo_runner.py` | `run_sumo_corridor()`, `run_sumo_zone()` |
| `calibration/calibrate.py` | Grid search loop, RMSE computation, param storage |
| `calibration/signal_model.py` | Signal delay function + validation |
| `calibration/spillback_validate.py` | SUMO vs QueueModel spillback comparison |
| `calibration/params.json` | Calibrated CA parameters per group |
| `high_impact_zone.py` | Zone extraction, SUMO sim, result merge |
| `ci/rebuild.py` | Nightly rebuild script |

## Dependencies

```text
# Python
pip install sumo traci  # requires SUMO_HOME
pip install scikit-learn  # for profile clustering in Phase 0

# Binary
Eclipse SUMO >= 1.20 (from eclipse.dev/sumo or winget)
  - netconvert.exe
  - sumo.exe
  - sumo-gui.exe (optional, for visualization)

# OSM data (one-time, ~200MB)
bengaluru.osm  # from geofabrik or overpass
```

## Risks and Mitigations

| Risk | Impact | Mitigation |
|------|--------|-----------|
| SUMO OSM import fails on 200MB file | S0 blocked | Use `osmWebWizard` GUI which handles large files; or split Bengaluru into 4 quadrants |
| SUMO corridor sim too slow | S1B takes hours | Limit to 30min sim time, 1s step, only measure 10 edges per corridor |
| SUMO vs CA mismatch > 50% RMSE | Calibration fails | Accept CA as-is; use SUMO only for relative direction (not absolute speed values) |
| Memory > 16GB during zone sim | S4 impossible | Keep zone to < 100 edges; reduce background traffic to 500 veh/hr |
| SUMO version incompatibility | Setup time | Pin to SUMO 1.20 LTS; test with Docker if needed |
