# AI-Driven Parking Hotspot Analysis — Bengaluru

Flipkart Gridlocks Hackathon R2, Theme 2.

Detects illegal parking hotspots from 298K police violation records and quantifies congestion impact using a multi-class Nagel-Schreckenberg cellular automaton on the Bengaluru OSMnx road network.

## Requirements

- Python 3.9+
- 16GB RAM recommended

### Install dependencies

```bash
pip install pandas numpy osmnx folium scikit-learn
```

OSMnx may also require `shapely`, `geopandas`, `rtree`, `pyproj` — these usually get pulled in automatically.

## Data

Place the violation CSV at:
```
Theme1/jan to may police violation_anonymized791b166.csv
```

This file is NOT tracked in git (748 MB).

## How to Run

All scripts live in `Theme1-Implementation/`. Run from the repo root.

### 1. Hotspot Detection + Enforcement Report

```bash
python Theme1-Implementation/parking_hotspot_analysis.py
```

Outputs:
- `hotspot_heatmap.html` — 1.6 MB interactive heatmap
- `enforcement_priority_report.html` — ranked hotspot priority list
- `enforcement_priority_report.txt` — text version
- `hotspots_data.csv` — intermediate data for the simulation

### 2. City-Scale Congestion Map (Multi-Class CA)

```bash
python Theme1-Implementation/city_network_sim.py
```

Does everything in one pipeline:
1. Loads violations + filters parking
2. Downloads/caches Bengaluru OSMnx graph (**first run**: ~3-5 min, **cached after**: instant)
3. Maps 298K violations to 17K road edges
4. Groups edges by lanes + road type → 8 groups
5. Runs 6-class CA (2W/Car/Auto/LGV/Bus/Truck) at 17 violation levels per group (136 total)
6. Colors each edge individually by its speed drop %
7. Generates `city_congestion_map.html` (1.9 MB)

Total runtime: ~3 minutes on subsequent runs.

### 3. Traffic Simulation Report (Single-Type CA)

```bash
python Theme1-Implementation/traffic_simulation.py
```

Outputs:
- `traffic_simulation_report.html`
- `congestion_impact_report.txt`

## Viewing Outputs

Open `index.html` in the repo root for a landing page linking all outputs. Or open the individual HTML files in a browser.

## File Structure

```
├── index.html                          # Landing page
├── readme.md
├── Theme1-Implementation/
│   ├── city_network_sim.py             # Main multi-class CA + map
│   ├── parking_hotspot_analysis.py     # DBSCAN clustering + reports
│   ├── traffic_simulation.py           # Original single-type CA
│   ├── city_congestion_map.html        # Per-edge congestion map
│   ├── hotspot_heatmap.html            # Heatmap with severity markers
│   ├── enforcement_priority_report.html
│   ├── enforcement_priority_report.txt
│   ├── traffic_simulation_report.html
│   ├── congestion_impact_report.txt
│   └── cache/
│       └── bengaluru_drive.graphml     # Cached OSMnx graph (229 MB)
```
