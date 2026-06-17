# Traffic Simulation — Improvement TODO

> **Decisions** (from data analysis):
> | # | Decision | Rationale |
> |---|----------|-----------|
> | 1 | **4 profiles** (2W-heavy, Car-heavy, Auto-mixed, Heavy-vehicle) | Bus+Truck only 2.2% but user flagged truck spots; k=4 captures them |
> | 2 | **3 spillback iterations** | Fixed 3 hops, no convergence loop |
> | 3 | **3 periods** (Morning/Afternoon/Night) | Enforcement data supports 3; 96% violations in UTC 00-06 + 21-23 |
> | 4 | **3 categories** (Standard/Junction/Multi-lane) | Codes 112+113+107 = 96.71%; rest are rare |
> | 5 | **Sampled 1,682 edges** | Only 31.5% edges have geometry; compute only for map display |

## Priority Order (Best Demo Impact Per Hour)

### Phase 0 — Foundation: Per-Edge Vehicle Mix (~2hr)
_Standalone — can be done independently._

- [ ] 0.1 Add `edge_cls_pcts(ed)` — convert `ed["types"]` (raw vehicle_type counts) to class fraction dict via `VMAP`
- [ ] 0.2 Add `profile_cluster(edges, k=4)` — k-means on `[pct_2w, pct_car, pct_auto, pct_lgv, pct_bus, pct_truck]` per edge → 4 prototype profiles per group
- [ ] 0.3 Add optional `cp` param to `sim_group_levels` — allow using profile centroid instead of group average
- [ ] 0.4 Change `allr` key from `gk` → `(gk, profile_id)` — each group now has 4 speed tables
- [ ] 0.5 Add `"profile_id"` to each edge dict in `em`
- [ ] 0.6 Update `build_map_per_edge` — 2D lookup: `nearest_level(nv, levels)` + pick profile's speed table
- [ ] 0.7 Update popup to show vehicle composition labels
- [ ] **Verify**: edges with heavy vehicles show different drops than 2W-heavy edges in same group

### Phase 1 — Intersections + Queue Spillback (~6hr) ✅
_Builds on Phase 0. Biggest single realism gain._

#### 1A: Edge Network Model ✅
- [x] 1A.1 Add `build_edge_network(G)` — predecessor/successor adjacency from OSMnx graph
- [x] 1A.2 Add `infer_junction_type(G, node)` — returns `"signal"`, `"roundabout"`, `"t_junction"`, `"cross"`, `"dead_end"` from node degree + OSM tags
- [x] 1A.3 Store junction type per edge endpoint: `ed["u_junction"]`, `ed["v_junction"]`
- [x] 1A.4 Add `"length_m"` from OSMnx edge geometry to each `ed`

#### 1B: Spillback Propagation (BFS, 3 hops) ✅
- [x] 1B.1 `compute_spillback()` — BFS upstream from congested edges (top 15% drops)
- [x] 1B.2 Decay factor: `spill_veh = seed_drop / depth`
- [x] 1B.3 4473 edges affected (26%), max depth 3 hops

#### 1C: Spillback Visualization ✅
- [x] 1C.1 Spillback overlay layer ("Spillback (3-hop)") in Folium map
- [x] 1C.2 Popup text: `"Spillback: depth {d}, {n} veh from {m} downstream edges"`
- [x] 1C.3 Color by depth: yellow=1, orange=2, red=3 (semi-transparent circles)
- [x] 1C.4 Junction type + predecessor/successor count in popups
- [x] **Verify**: 4,473 edges show spillback in popup (verified via simulation)

### Phase 2 — Violation-Type Specific Effects (~3hr) ✅
_Builds on Phases 0-1._

- [x] 2.1 Add `OFFENCE_CATEGORIES` + `SEVERITY_WEIGHTS` — 3 categories (standard 1.0, junction 0.5, multi 1.2)
- [x] 2.2 `offence_profile(ed)` — per-edge fraction in each category from raw offence codes
- [x] 2.3 `effective_severity(op)` — weighted severity = Σ(weight × fraction); `eff_nv = int(nv × sev)`
- [x] 2.4 Speed lookup uses `eff_nv` instead of raw `nv` — junction-heavy edges show smaller drops, multi-heavy show larger
- [x] Popup shows `"Violations: {nv} (eff {eff_nv}) Sev: {sev:.2f}"` + `"Offence: S97% J2% M1%"`
- [x] Mean severity: 0.992 (97.8% standard, 1.8% junction, 0.4% multi) — matches data analysis

### Phase 3 — Traffic Signal Timing (~3hr)
_Extends Phase 1._

- [ ] 3.1 Identify signalized nodes: `G.nodes[n].get("highway") in ("traffic_signals", "stop")`
- [ ] 3.2 Add `SignalTiming` class — `cycle_length`, `green_phases` (default 60s cycle, 30s green)
- [ ] 3.3 Integrate with QueueModel — outflow multiplied by `green_time / cycle_length`; 0 outflow during red
- [ ] 3.4 Violation effect: violations within 50m of signalized node reduce effective green proportionally
- [ ] 3.5 Update popups with signal delay estimate
- [ ] **Verify**: signalized intersection shows larger delays at same violation count vs unsignalized

### Phase 4 — Time-of-Day Profiles (~2hr)
_Independent — can work with all previous phases._

- [ ] 4.1 Add `bin_violations_by_hour(df)` — group by hour: `{hour: edge_violations_dict}`
- [ ] 4.2 Define 3 periods: Early Morning (UTC 00-06), Afternoon (UTC 07-16), Night (UTC 17-23)
- [ ] 4.3 Run main pipeline per period (cache shared results where possible)
- [ ] 4.4 Add period selector to Folium map (LayerControl or HTML tabs)
- [ ] 4.5 Show per-period congestion in popups
- [ ] **Verify**: morning period shows higher drops than night

### Phase 5 — Road Geometry (~2hr)
_Independent polish._

- [ ] 5.1 Extract `G.edges[(u,v,k)]["geometry"]` (shapely LineString) for sampled 1,682 edges
- [ ] 5.2 Compute `curvature = path_length / straight_line_distance` per edge
- [ ] 5.3 Adjust CA `vmax` per edge: `vmax *= max(0.7, 1 - curvature * 0.3)`
- [ ] 5.4 Visualize curvature as edge thickness or dash pattern on map
- [ ] **Verify**: curved roads show slightly higher drops at same violation count

---

## Summary

| Phase | Effort | Dependencies | Realism Gain |
|-------|--------|-------------|--------------|
| 0: Per-edge vehicle mix | ~2hr | None | Medium |
| 1: Intersections + spillback | ~6hr | Phase 0 | Very High ✅ |
| 2: Violation-type effects | ~3hr | Phases 0-1 | High ✅ |
| 3: Traffic signals | ~3hr | Phase 1 | High |
| 4: Time-of-day | ~2hr | None | Medium |
| 5: Road geometry | ~2hr | None | Low-Medium |
| **Done** | **~8hr** | | |
