"""
Traffic Microsimulation: Nagel-Schreckenberg Cellular Automaton
Maps parking violations to lane blockages and simulates congestion impact.
"""
import sys, os, json, math, random
from datetime import datetime
from pathlib import Path
from io import StringIO

sys.path.insert(0, str(Path(__file__).parent))
os.chdir(Path(__file__).parent.parent)

import pandas as pd
import numpy as np

HOTSPOT_CSV = Path("E:/Flipkart Gridlocks Hacakthon 2.0 R2/Theme1-Implementation/hotspots_data.csv")
CSV_PATH = "E:/Flipkart Gridlocks Hacakthon 2.0 R2/Theme1/jan to may police violation_anonymized791b166.csv"
OUTPUT_DIR = Path("E:/Flipkart Gridlocks Hacakthon 2.0 R2/Theme1-Implementation")
SIM_REPORT_HTML = OUTPUT_DIR / "traffic_simulation_report.html"
SIM_REPORT_TXT = OUTPUT_DIR / "congestion_impact_report.txt"

try:
    import osmnx as ox
    OSMNX_AVAIL = True
except Exception:
    OSMNX_AVAIL = False

L = 500
MAX_SPEED = 5
P_BRAKE = 0.15
TIMESTEPS = 1200
WARMUP = 400
VEHICLE_DENSITY = 0.08

_lines = []
def w(*args, **kwargs):
    text = " ".join(str(a) for a in args)
    print(text, **kwargs)
    _lines.append(text)
def divider(c="=", w_=80):
    return c * w_
def section(title):
    w(); w(divider("=")); w(f"  {title}"); w(divider("="))
def save_report():
    SIM_REPORT_TXT.write_text("\n".join(_lines) + "\n", encoding="utf-8")
    w(f"\n  Report saved to: {SIM_REPORT_TXT}")

def load_hotspots_and_violations():
    w("Loading parking violation data...")
    df = pd.read_csv(CSV_PATH, low_memory=False)
    df["created_datetime"] = pd.to_datetime(df["created_datetime"], format="mixed", utc=True)
    df["hour"] = df["created_datetime"].dt.hour
    df["code_list"] = df["offence_code"].apply(
        lambda s: json.loads(str(s).replace("'", '"')) if pd.notna(s) else []
    )

    PARKING_CODES = {"104", "105", "106", "107", "108", "109", "111", "112", "113", "139"}
    is_parking = df["code_list"].apply(
        lambda codes: any(c in PARKING_CODES for c in map(str, codes))
    )
    df = df[is_parking & df["latitude"].notna() & (df["latitude"] != 0)].copy()

    df["cell_lat"] = (df["latitude"] / 0.002).round().astype(int)
    df["cell_lon"] = (df["longitude"] / 0.002).round().astype(int)
    cell_centers = df.groupby(["cell_lat", "cell_lon"]).agg(
        count=("id", "size"),
        lat=("latitude", "mean"),
        lng=("longitude", "mean"),
        pct_junction=("junction_name", lambda x: (x != "No Junction").mean()),
        pct_peak=("hour", lambda x: x.isin({8,9,10,17,18,19,20}).mean()),
        approval=("validation_status", lambda x: ((x == "approved").sum() / max((x.isin(["approved","rejected"])).sum(), 1)) * 100),
    ).reset_index()
    cell_centers = cell_centers[cell_centers["count"] >= 20].sort_values("count", ascending=False)

    w(f"  Loaded {len(df):,} parking violations, {len(cell_centers)} hotspots")
    return df, cell_centers.head(10)

def download_road_network(hotspot):
    lat, lng = hotspot["lat"], hotspot["lng"]
    name = f"{lat:.4f}_{lng:.4f}"
    w(f"  Downloading road network around ({lat:.4f}, {lng:.4f})...")
    try:
        G = ox.graph_from_point((lat, lng), dist=400, network_type="drive", simplify=True)
        return G, name
    except Exception as e:
        w(f"    OSMnx failed: {e}")
        return None, name

def create_synthetic_road():
    class SynEdge:
        def __init__(self):
            self.length = 250
            self.lanes = 2
            self.maxspeed = 40
    class SynGraph:
        def __init__(self):
            self.edges = [SynEdge() for _ in range(4)]
    return SynGraph()

def edge_to_cells(graph, edge_id, edge_data):
    length = edge_data.get("length", 100)
    lanes = edge_data.get("lanes", 1)
    if isinstance(lanes, list):
        lanes = lanes[0] if lanes else 1
    try:
        lanes = int(float(lanes))
    except (ValueError, TypeError):
        lanes = 1
    speed_str = edge_data.get("maxspeed", "30")
    if isinstance(speed_str, list):
        speed_str = speed_str[0] if speed_str else "30"
    try:
        speed_kph = float(speed_str)
    except (ValueError, TypeError):
        speed_kph = 30
    vmax = max(2, min(9, int(speed_kph / 10)))
    cell_count = max(50, int(length / 5))
    return cell_count, lanes, vmax

class Road:
    def __init__(self, length, lanes, vmax, violation_density=0.0):
        self.L = length
        self.lanes = lanes
        self.vmax = vmax
        self.violation_density = violation_density
        self.occupancy = np.zeros((lanes, length), dtype=bool)
        self.velocities = np.zeros((lanes, length), dtype=np.int32)
        self.violations = np.zeros((lanes, length), dtype=bool)
        self._place_violations()
        self._place_vehicles()

    def _place_violations(self):
        n_blocks = int(self.L * self.violation_density * 0.5)
        if n_blocks < 1:
            return
        positions = random.sample(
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
                if random.random() < VEHICLE_DENSITY:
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

                if v > 0 and random.random() < P_BRAKE:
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
            occ = self.occupancy[lane]
            vel = self.velocities[lane]
            for pos in range(self.L):
                if occ[pos]:
                    speeds.append(vel[pos])
        return np.mean(speeds) if speeds else -1

    def queue_length(self):
        stopped = 0
        for lane in range(self.lanes):
            occ = self.occupancy[lane]
            vel = self.velocities[lane]
            for pos in range(self.L):
                if occ[pos] and vel[pos] < 2:
                    stopped += 1
        return stopped

    def throughput(self):
        return getattr(self, '_crossings', 0)

    def queue_length(self):
        max_q = 0
        for lane in range(self.lanes):
            q = 0
            for pos in range(self.L):
                if self.occupancy[lane][pos] and self.velocities[lane][pos] < 2:
                    q += 1
                elif q > 0 and self.velocities[lane][pos] >= 2:
                    max_q = max(max_q, q)
                    q = 0
            max_q = max(max_q, q)
        return max_q

def run_simulation(hotspot_label, violation_density):
    road = Road(L, 2, MAX_SPEED, violation_density)
    history = []

    vehicle_count = int(road.occupancy.sum())
    viol_count = int(road.violations.sum())
    w(f"    DEBUG: {vehicle_count} vehicles, {viol_count} violation blocks")

    base_speeds = []
    for t in range(TIMESTEPS):
        road.timestep()
        sp = road.avg_speed()
        if t < 50:
            base_speeds.append(sp)
        if t >= WARMUP and t % 5 == 0:
            history.append({
                "t": t - WARMUP, "speed": sp,
                "throughput": road.throughput(),
                "queue": road.queue_length()
            })
    w(f"    DEBUG: avg speed first 50 steps = {np.mean(base_speeds):.3f}")
    return history, road

def build_html_output(results):
    w(divider("-"))
    w("  Generating traffic simulation HTML report...")
    w(divider("-"))

    cells_js = {}
    for label, sim_data in results.items():
        cells_js[label] = []
        for h in sim_data["history"]:
            cells_js[label].append([h["t"], round(h["speed"], 2), round(h["throughput"], 1), h["queue"]])
    cells_json = json.dumps(cells_js)

    summary_rows = ""
    for label, sd in results.items():
        avg_sp = np.mean([h["speed"] for h in sd["history"]])
        avg_th = np.mean([h["throughput"] for h in sd["history"]])
        avg_q = np.mean([h["queue"] for h in sd["history"]])
        color = "#22c55e" if label == "baseline" else ("#f97316" if label == "current" else "#3b82f6")
        summary_rows += f"<tr style='background:{color}15'><td style='color:{color};font-weight:600'>{label.title()}</td><td>{avg_sp:.2f}</td><td>{avg_th:.1f}</td><td>{avg_q:.0f}</td></tr>"

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Traffic Congestion Simulation</title>
<style>
*{{margin:0;padding:0;box-sizing:border-box}}
body{{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;background:#0f172a;color:#e2e8f0;padding:20px}}
.container{{max-width:1100px;margin:0 auto}}
h1{{font-size:24px;margin-bottom:4px}}
.sub{{color:#94a3b8;font-size:14px;margin-bottom:24px}}
.card{{background:#1e293b;border-radius:10px;padding:20px;margin-bottom:16px;border:1px solid #334155}}
.card h2{{font-size:15px;font-weight:600;margin-bottom:12px;color:#f8fafc}}
canvas{{width:100%;height:160px;background:#0f172a;border-radius:6px}}
.stats-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:12px;margin-bottom:20px}}
.stat-box{{background:#1e293b;border:1px solid #334155;border-radius:8px;padding:14px;text-align:center}}
.stat-box .val{{font-size:26px;font-weight:700}}
.stat-box .lbl{{font-size:11px;color:#64748b;text-transform:uppercase;letter-spacing:0.5px;margin-top:4px}}
.scenario-selector{{display:flex;gap:12px;margin-bottom:16px;flex-wrap:wrap}}
.scenario-btn{{padding:8px 20px;border-radius:6px;border:1px solid #334155;background:#1e293b;color:#e2e8f0;cursor:pointer;font-weight:500;font-size:13px}}
.scenario-btn.active{{border-color:#60a5fa;color:#60a5fa;background:#1e293b}}
.scenario-btn:hover{{border-color:#60a5fa}}
table{{width:100%;border-collapse:collapse;font-size:13px;margin-top:12px}}
th{{text-align:left;padding:8px;color:#64748b;font-weight:600;font-size:11px;text-transform:uppercase;border-bottom:1px solid #334155}}
td{{padding:8px;border-bottom:1px solid #1e293b}}
.legend{{display:flex;gap:16px;font-size:12px;color:#94a3b8;margin-bottom:12px}}
.legend-dot{{display:inline-block;width:12px;height:12px;border-radius:50%;margin-right:4px;vertical-align:middle}}
.nav-bar{{background:#1a2332;padding:12px 20px;border-radius:8px;margin-bottom:20px;display:flex;justify-content:space-between;align-items:center}}
.nav-bar a{{color:#60a5fa;text-decoration:none;font-weight:500;font-size:14px;padding:6px 16px;border:1px solid #60a5fa;border-radius:4px}}
.nav-bar a:hover{{background:#60a5fa;color:#1a2332}}
</style>
</head>
<body>
<div class="container">
<div class="nav-bar">
  <span style="font-weight:600">Traffic Congestion Simulation</span>
  <a href="enforcement_priority_report.html" target="_blank">View Priority Report →</a>
</div>

<h1>Nagel-Schreckenberg Traffic Microsimulation</h1>
<p class="sub">Parking violations → lane blockages → congestion. Each scenario runs for {TIMESTEPS} timesteps on a {L}-cell road.</p>

<div class="scenario-selector">
  <button class="scenario-btn active" onclick="showScenario('baseline')" id="btn-baseline">Baseline (No Violations)</button>
  <button class="scenario-btn" onclick="showScenario('current')" id="btn-current">Current (With Violations)</button>
  <button class="scenario-btn" onclick="showScenario('mitigated')" id="btn-mitigated">Mitigated (-50%)</button>
</div>

<canvas id="simCanvas"></canvas>

<div class="stats-grid">
  <div class="stat-box"><div class="val" id="stat-speed" style="color:#22c55e">0</div><div class="lbl">Avg Speed</div></div>
  <div class="stat-box"><div class="val" id="stat-throughput" style="color:#60a5fa">0</div><div class="lbl">Throughput</div></div>
  <div class="stat-box"><div class="val" id="stat-queue" style="color:#ef4444">0</div><div class="lbl">Max Queue</div></div>
  <div class="stat-box"><div class="val" id="stat-congestion" style="color:#f97316">0%</div><div class="lbl">Congestion Impact</div></div>
</div>

<div class="legend">
  <span><span class="legend-dot" style="background:#22c55e"></span>Baseline</span>
  <span><span class="legend-dot" style="background:#f97316"></span>Current</span>
  <span><span class="legend-dot" style="background:#3b82f6"></span>Mitigated</span>
</div>

<div class="card">
  <h2>Summary Comparison</h2>
  <table>
    <tr><th>Scenario</th><th>Avg Speed</th><th>Throughput</th><th>Max Queue</th></tr>
    {summary_rows}
  </table>
</div>

<div class="card">
  <h2>Impact Quantification</h2>
  <p style="color:#94a3b8;font-size:13px" id="impact-text">Loading...</p>
</div>
</div>

<script>
const simData = {cells_json};

const scenarios = Object.keys(simData);
let currentScenario = "baseline";
const canvas = document.getElementById("simCanvas");
const ctx = canvas.getContext("2d");

function resize() {{
    canvas.width = canvas.clientWidth * 2;
    canvas.height = canvas.clientHeight * 2;
    ctx.scale(2, 2);
}}
resize();
window.addEventListener("resize", resize);

const colors = {{baseline:"#22c55e", current:"#f97316", mitigated:"#3b82f6"}};
const allData = scenarios.map(s => simData[s].map(d => d[1]));
const maxVal = Math.max(1, ...allData.flat());
const yMax = Math.ceil(maxVal * 1.15);

function drawScenario(scenario) {{
    currentScenario = scenario;
    const w = canvas.clientWidth, h = canvas.clientHeight;
    ctx.clearRect(0, 0, w, h);
    const data = simData[scenario];
    if (!data || data.length < 2) return;
    const padding = {{top:20, bottom:25, left:40, right:20}};
    const pw = w - padding.left - padding.right;
    const ph = h - padding.top - padding.bottom;

    // Grid lines
    ctx.strokeStyle = "#1e293b";
    ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {{
        const y = padding.top + ph * (1 - i / 4);
        ctx.beginPath(); ctx.moveTo(padding.left, y); ctx.lineTo(w-padding.right, y); ctx.stroke();
        ctx.fillStyle = "#475569"; ctx.font = "10px sans-serif"; ctx.textAlign = "right";
        ctx.fillText((yMax * i / 4).toFixed(1), padding.left-5, y+4);
    }}

    // Axis labels
    ctx.fillStyle = "#64748b"; ctx.font = "10px sans-serif"; ctx.textAlign = "center";
    ctx.fillText("Timestep", padding.left + pw/2, h-4);

    // Draw all scenarios as faint background
    scenarios.forEach(s => {{
        if (s === scenario) return;
        const d = simData[s];
        if (!d) return;
        ctx.strokeStyle = colors[s] + "30";
        ctx.lineWidth = 2;
        ctx.beginPath();
        d.forEach((p, i) => {{
            const x = padding.left + (i / (d.length-1)) * pw;
            const y = padding.top + ph * (1 - p[1] / yMax);
            i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
        }});
        ctx.stroke();
    }});

    // Draw active scenario bold
    const d = simData[scenario];
    ctx.strokeStyle = colors[scenario];
    ctx.lineWidth = 3;
    ctx.shadowColor = colors[scenario] + "60";
    ctx.shadowBlur = 8;
    ctx.beginPath();
    d.forEach((p, i) => {{
        const x = padding.left + (i / (d.length-1)) * pw;
        const y = padding.top + ph * (1 - p[1] / yMax);
        i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
    }});
    ctx.stroke();
    ctx.shadowBlur = 0;

    // Update stats
    const last = d[d.length-1];
    const avgSpd = d.reduce((s,p) => s + p[1], 0) / d.length;
    const avgThr = d.reduce((s,p) => s + p[2], 0) / d.length;
    const avgQ = d.reduce((s,p) => s + p[3], 0) / d.length;

    document.getElementById("stat-speed").textContent = avgSpd.toFixed(2);
    document.getElementById("stat-throughput").textContent = avgThr.toFixed(1);
    document.getElementById("stat-queue").textContent = Math.round(avgQ);
}}

function showScenario(name) {{
    document.querySelectorAll(".scenario-btn").forEach(b => b.classList.remove("active"));
    document.getElementById("btn-" + name).classList.add("active");
    drawScenario(name);

    // Congestion impact
    const base = simData["baseline"];
    const cur = simData["current"];
    if (base && cur && name === "current") {{
        const baseAvg = base.reduce((s,p) => s + p[1], 0) / base.length;
        const curAvg = cur.reduce((s,p) => s + p[1], 0) / cur.length;
        const pctDrop = ((baseAvg - curAvg) / baseAvg * 100);
        document.getElementById("stat-congestion").textContent = Math.round(pctDrop) + "%";
        document.getElementById("stat-congestion").style.color = pctDrop > 20 ? "#ef4444" : "#f97316";
        const ttIncrease = Math.round(pctDrop / (1 - pctDrop/100) * 10) / 10;
        document.getElementById("impact-text").innerHTML =
            "With current parking violations, average traffic speed drops <b>" + Math.round(pctDrop) +
            "%</b> compared to the baseline (no violations). This translates to <b>" +
            ttIncrease + "% longer travel times</b> through affected corridors.";
    }} else if (name === "mitigated") {{
        const baseAvg = base.reduce((s,p) => s + p[1], 0) / base.length;
        const mitAvg = simData["mitigated"].reduce((s,p) => s + p[1], 0) / simData["mitigated"].length;
        const pctDrop = ((baseAvg - mitAvg) / baseAvg * 100);
        document.getElementById("stat-congestion").textContent = Math.round(pctDrop) + "%";
        document.getElementById("stat-congestion").style.color = "#3b82f6";
        document.getElementById("impact-text").innerHTML =
            "With a 50% reduction in parking violations (targeted enforcement), speed drop reduces to <b>" +
            Math.round(pctDrop) + "%</b> — a <b>" + Math.round((1-pctDrop/((baseAvg - simData['current'].reduce((s,p) => s + p[1], 0)/simData['current'].length)/baseAvg*100))*100) +
            "% improvement</b> over current conditions.";
    }} else {{
        document.getElementById("stat-congestion").textContent = "0%";
        document.getElementById("stat-congestion").style.color = "#22c55e";
        document.getElementById("impact-text").innerHTML = "Baseline conditions — free flow traffic with no parking violations.";
    }}
}}

// Initial draw
showScenario("baseline");
</script>
</body>
</html>"""
    SIM_REPORT_HTML.write_text(html, encoding="utf-8")
    w(f"  HTML saved to: {SIM_REPORT_HTML}")

def main():
    section("TRAFFIC CONGESTION SIMULATION")
    w(f"  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    w(f"  OSMnx available: {OSMNX_AVAIL}")

    df, hotspots = load_hotspots_and_violations()

    section("SIMULATION SETUP")
    violation_levels = []
    for _, hs in hotspots.iterrows():
        density = min(0.12, hs["count"] / 3000)
        violation_levels.append(density)
        w(f"  Hotspot ({hs['lat']:.4f}, {hs['lng']:.4f}): {hs['count']:,} violations -> density {density:.3f}")

    avg_violation_density = np.mean(violation_levels) if violation_levels else 0.03
    w(f"  Average violation density: {avg_violation_density:.3f}")
    w(f"  Road length: {L} cells, Lanes: 2, Max speed: {MAX_SPEED}")
    w(f"  Timesteps: {TIMESTEPS}, Vehicle density: {VEHICLE_DENSITY}")
    w()

    section("RUNNING SIMULATIONS")
    scenarios = {
        "baseline": 0.0,
        "current": avg_violation_density,
        "mitigated": avg_violation_density * 0.5,
    }
    results = {}
    for label, vd in scenarios.items():
        w(f"  Running '{label}' (violation density={vd:.3f})...")
        history, road = run_simulation(label, vd)
        avg_sp = np.mean([h["speed"] for h in history])
        avg_th = np.mean([h["throughput"] for h in history])
        avg_q = np.mean([h["queue"] for h in history])
        w(f"    Avg Speed: {avg_sp:.2f} | Throughput: {avg_th:.1f} | Queue: {avg_q:.0f}")
        results[label] = {"history": history, "road": road}

    section("IMPACT SUMMARY")
    base_speed = np.mean([h["speed"] for h in results["baseline"]["history"]])
    cur_speed = np.mean([h["speed"] for h in results["current"]["history"]])
    mit_speed = np.mean([h["speed"] for h in results["mitigated"]["history"]])
    pct_drop_current = ((base_speed - cur_speed) / base_speed) * 100
    pct_drop_mitigated = ((base_speed - mit_speed) / base_speed) * 100
    recovery = ((pct_drop_current - pct_drop_mitigated) / pct_drop_current) * 100 if pct_drop_current > 0 else 0

    w(f"  Baseline avg speed:  {base_speed:.2f}")
    w(f"  Current avg speed:   {cur_speed:.2f} ({pct_drop_current:.1f}% drop)")
    w(f"  Mitigated avg speed: {mit_speed:.2f} ({pct_drop_mitigated:.1f}% drop)")
    w(f"  Potential recovery:  {recovery:.0f}% of lost speed recovered with 50% enforcement")
    w()

    build_html_output(results)

    section("FILES")
    w(f"  Simulation Report (HTML): {SIM_REPORT_HTML}")
    w(f"  Congestion Impact (TXT): {SIM_REPORT_TXT}")
    save_report()
    w(divider("="))
    w("  Simulation complete.")

if __name__ == "__main__":
    main()
