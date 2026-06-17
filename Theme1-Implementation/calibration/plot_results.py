"""Generate comparison chart: CA vs SUMO speed curves per corridor."""
import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

w = lambda *a: print(*a)
import numpy as np

RESULTS_FILE = Path(__file__).parent / "calibration_results.json"
CHART_FILE = Path(__file__).parent / "sumo_calibration.html"

def main():
    with open(RESULTS_FILE) as f:
        data = json.load(f)

    # Conversion: CA cells/tick → approximate km/h
    # Car vmax=5 cells/tick maps to ~80 km/h real max
    # Other classes scale proportionally
    # So 1 cell/tick ≈ 16 km/h as a rough conversion
    CELL_TO_KPH = 16.0

    html_parts = []
    html_parts.append("""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>SUMO vs CA Calibration</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
<style>
  body { font-family: monospace; margin: 20px; background: #111; color: #eee; }
  h1 { color: #4ade80; }
  h2 { color: #60a5fa; }
  .chart-container { width: 700px; height: 400px; margin: 20px 0; }
  table { border-collapse: collapse; margin: 10px 0; }
  th, td { border: 1px solid #444; padding: 6px 12px; text-align: right; }
  th { background: #222; color: #4ade80; }
  tr:nth-child(even) { background: #1a1a2e; }
  .section { margin: 30px 0; padding: 15px; border: 1px solid #333; border-radius: 8px; }
  .note { color: #fbbf24; font-size: 0.9em; }
</style></head><body>
<h1>SUMO vs CA Calibration Results</h1>
""")

    for name, cor in sorted(data.items()):
        gk = cor["gk"]
        sumo_r = cor["sumo"]
        ca_r = cor["ca"]

        levels = sorted(int(k) for k in sumo_r)
        sumo_vals = [sumo_r[str(k)] * 3.6 for k in levels]  # m/s → km/h
        ca_vals_raw = [ca_r[str(k)] for k in levels]         # cells/tick
        ca_vals = [v * CELL_TO_KPH for v in ca_vals_raw]     # cells/tick → km/h

        # Percentage drop
        sumo_base = sumo_vals[0]
        ca_base = ca_vals[0]
        sumo_pct = [(v / sumo_base * 100) if sumo_base else 0 for v in sumo_vals]
        ca_pct = [(v / ca_base * 100) if ca_base else 0 for v in ca_vals]

        html_parts.append(f'<div class="section">')
        html_parts.append(f'<h2>{name} ({gk[1]} {gk[0]}l)</h2>')

        # Chart 1: Absolute speeds
        chart_id = f"chart_{name.replace(' ', '_')}"
        html_parts.append(f'<div class="chart-container"><canvas id="{chart_id}"></canvas></div>')

        # Table
        html_parts.append(f'''<table>
<tr><th>nv</th><th>SUMO (km/h)</th><th>CA (km/h)</th><th>Diff</th><th>SUMO %</th><th>CA %</th></tr>''')
        diffs = []
        for i, nv in enumerate(levels):
            d = sumo_vals[i] - ca_vals[i]
            diffs.append(abs(d))
            html_parts.append(
                f'<tr><td>{nv}</td><td>{sumo_vals[i]:.1f}</td><td>{ca_vals[i]:.1f}</td>'
                f'<td>{d:+.1f}</td><td>{sumo_pct[i]:.1f}</td><td>{ca_pct[i]:.1f}</td></tr>'
            )
        rmse = np.sqrt(np.mean(np.array(diffs)**2))
        html_parts.append(
            f'<tr><th colspan="2">RMSE</th><td>{rmse:.1f} km/h</td><td colspan="3"></td></tr>'
        )
        html_parts.append('</table>')

        # Chart JS
        html_parts.append(f'''
<script>
new Chart(document.getElementById("{chart_id}"), {{
  type: "scatter",
  data: {{
    datasets: [
      {{
        label: "SUMO (km/h)",
        data: {json.dumps([{"x": l, "y": round(sumo_vals[i], 1)} for i, l in enumerate(levels)])},
        showLine: true, borderColor: "#ef4444", backgroundColor: "#ef4444",
        tension: 0.3, pointRadius: 6
      }},
      {{
        label: "CA (km/h, 1cell=16km)",
        data: {json.dumps([{"x": l, "y": round(ca_vals[i], 1)} for i, l in enumerate(levels)])},
        showLine: true, borderColor: "#3b82f6", backgroundColor: "#3b82f6",
        tension: 0.3, pointRadius: 6
      }},
      {{
        label: "SUMO (% of baseline)",
        data: {json.dumps([{"x": l, "y": round(sumo_pct[i], 1)} for i, l in enumerate(levels)])},
        showLine: true, borderColor: "#f97316", backgroundColor: "#f97316",
        tension: 0.3, pointRadius: 4, yAxisID: "y1", hidden: true
      }},
      {{
        label: "CA (% of baseline)",
        data: {json.dumps([{"x": l, "y": round(ca_pct[i], 1)} for i, l in enumerate(levels)])},
        showLine: true, borderColor: "#a78bfa", backgroundColor: "#a78bfa",
        tension: 0.3, pointRadius: 4, yAxisID: "y1", hidden: true
      }}
    ]}}
  }},
  options: {{
    responsive: true,
    plugins: {{ legend: {{ position: "bottom", labels: {{ color: "#eee" }} }} }},
    scales: {{
      x: {{ title: {{ display: true, text: "Violation count", color: "#eee" }}, ticks: {{ color: "#ccc" }} }},
      y: {{ title: {{ display: true, text: "Speed (km/h)", color: "#eee" }}, ticks: {{ color: "#ccc" }}, min: 0 }},
      y1: {{ position: "right", title: {{ display: true, text: "Speed (%)", color: "#f97316" }}, ticks: {{ color: "#ccc" }}, min: 0, max: 120, grid: {{ drawOnChartArea: false }} }}
    }}
  }}
}});
</script>
''')

        html_parts.append('</div>')

    # Summary
    html_parts.append('''
<div class="section">
<h2>Summary</h2>
<p style="color:#ccc">Both SUMO and CA show <b style="color:#4ade80">graduated speed drops</b> with increasing violations.</p>
<p>The <b style="color:#f97316">percentage drop curves</b> (hidden by default — click legend to show) enable scale-independent comparison.</p>
<p class="note">CA speeds converted from cells/tick to km/h using 1 cell/tick ≈ 16 km/h (based on Car vmax=5 → 80 km/h real max).</p>
</div>
</body></html>
''')

    with open(CHART_FILE, "w", encoding="utf-8") as f:
        f.write("".join(html_parts))
    w(f"Chart saved: {CHART_FILE}")

if __name__ == "__main__":
    main()
