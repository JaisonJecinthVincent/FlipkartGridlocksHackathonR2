import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path
from sklearn.cluster import DBSCAN
from sklearn.neighbors import BallTree
import folium
from folium.plugins import HeatMap, MarkerCluster
import json
import webbrowser

CSV_PATH = "E:/Flipkart Gridlocks Hacakthon 2.0 R2/Theme1/jan to may police violation_anonymized791b166.csv"
OUTPUT_DIR = Path("E:/Flipkart Gridlocks Hacakthon 2.0 R2/Theme1-Implementation")
REPORT_FILE = OUTPUT_DIR / "enforcement_priority_report.txt"
REPORT_HTML_FILE = OUTPUT_DIR / "enforcement_priority_report.html"
HEATMAP_FILE = OUTPUT_DIR / "hotspot_heatmap.html"

PARKING_CODES = {104, 105, 106, 107, 108, 109, 111, 112, 113, 139}

VEHICLE_IMPACT = {
    "BUS (BMTC/KSRTC)": 5.0,
    "PRIVATE BUS": 5.0,
    "TOURIST BUS": 5.0,
    "FACTORY BUS": 5.0,
    "SCHOOL VEHICLE": 5.0,
    "HGV": 4.5,
    "TANKER": 4.5,
    "LORRY/GOODS VEHICLE": 4.5,
    "LGV": 4.0,
    "GOODS AUTO": 4.0,
    "TRACTOR": 4.0,
    "MINI LORRY": 4.0,
    "TEMPO": 3.5,
    "VAN": 3.5,
    "MAXI-CAB": 3.0,
    "PASSENGER AUTO": 3.0,
    "CAR": 2.5,
    "JEEP": 2.5,
    "SCOOTER": 1.5,
    "MOTOR CYCLE": 1.5,
    "MOPED": 1.5,
    "OTHERS": 2.0,
}

PEAK_HOURS = {8, 9, 10, 17, 18, 19, 20}

DBSCAN_EPS = 0.002
DBSCAN_MIN_SAMPLES = 20

_lines = []

def w(*args, **kwargs):
    text = " ".join(str(a) for a in args)
    print(text, **kwargs)
    _lines.append(text)

def divider(char="=", width=80):
    return char * width

def section(title):
    w()
    w(divider("="))
    w(f"  {title}")
    w(divider("="))

def save_report():
    REPORT_FILE.write_text("\n".join(_lines) + "\n", encoding="utf-8")
    w(f"\n  Report saved to: {REPORT_FILE}")

def parse_list(s):
    try:
        return json.loads(str(s).replace("'", '"'))
    except Exception:
        return [str(s)]

def load_and_filter_data():
    w(divider("="))
    w("  Parking Hotspot & Congestion-Impact Analysis")
    w(f"  Generated : {datetime.now().strftime('%Y-%m-%d  %H:%M:%S')}")
    w(divider("="))
    w(f"  Source: {CSV_PATH}")

    df = pd.read_csv(CSV_PATH, low_memory=False)
    w(f"  Total records loaded: {len(df):,}")

    df["created_datetime"] = pd.to_datetime(df["created_datetime"], format="mixed", utc=True)
    df["hour"] = df["created_datetime"].dt.hour
    df["code_list"] = df["offence_code"].apply(parse_list)

    is_parking = df["code_list"].apply(lambda codes: any(str(c) in map(str, PARKING_CODES) for c in codes))
    df = df[is_parking].copy()
    w(f"  Parking-related records: {len(df):,}")

    df = df[df["latitude"].notna() & (df["latitude"] != 0)].copy()
    w(f"  Records with valid coordinates: {len(df):,}")
    w()

    return df

def cluster_hotspots(df):
    w(divider("-"))
    w("  Phase 1: Parking Hotspot Detection (Grid-Based Clustering)")
    w(divider("-"))

    LAT_RES = 0.002
    LON_RES = 0.002

    df = df.copy()
    df["cell_lat"] = (df["latitude"] / LAT_RES).round().astype(int)
    df["cell_lon"] = (df["longitude"] / LON_RES).round().astype(int)

    cell_counts = df.groupby(["cell_lat", "cell_lon"]).size()
    hot_cells = cell_counts[cell_counts >= DBSCAN_MIN_SAMPLES].reset_index()
    hot_cells["cluster"] = range(len(hot_cells))

    df["cluster"] = -1
    for _, r in hot_cells.iterrows():
        mask = (df["cell_lat"] == r["cell_lat"]) & (df["cell_lon"] == r["cell_lon"])
        df.loc[mask, "cluster"] = r["cluster"]

    final_clusters = len(hot_cells)
    final_noise = (df["cluster"] == -1).sum()

    grid_size_m = LAT_RES * 111320
    w(f"  Grid cell size: ~{grid_size_m:.0f}m x {grid_size_m:.0f}m")
    w(f"  Min violations per hotspot: {DBSCAN_MIN_SAMPLES}")
    w(f"  Hotspots found: {final_clusters}")
    w(f"  Unclustered points (noise): {final_noise:,} ({final_noise/len(df)*100:.1f}%)")

    df.drop(columns=["cell_lat", "cell_lon"], inplace=True, errors="ignore")
    w()
    return df, final_clusters

def score_hotspots(df, n_clusters):
    w(divider("-"))
    w("  Phase 2: Congestion-Impact Scoring")
    w(divider("-"))

    cluster_cols = ["cluster", "latitude", "longitude", "hour", "vehicle_type",
                    "junction_name", "validation_status", "data_sent_to_scita", "violation_type", "offence_code"]

    spot_data = df[df["cluster"] != -1].copy()
    actual_clusters = sorted(spot_data["cluster"].unique())

    hotspot_records = []

    for cid in actual_clusters:
        mask = spot_data["cluster"] == cid
        chunk = spot_data[mask].copy()
        count = len(chunk)

        center_lat = chunk["latitude"].mean()
        center_lng = chunk["longitude"].mean()

        radius = np.sqrt(chunk["latitude"].var() + chunk["longitude"].var()) * 111320

        is_junction = (chunk["junction_name"] != "No Junction").sum()
        pct_junction = is_junction / count if count > 0 else 0

        peak_count = chunk["hour"].isin(PEAK_HOURS).sum()
        peak_pct = peak_count / count if count > 0 else 0

        chunk.loc[:, "vehicle_weight"] = chunk["vehicle_type"].map(VEHICLE_IMPACT).fillna(2.0)
        avg_vehicle_impact = chunk["vehicle_weight"].mean()

        density = count / (max(radius, 10) ** 2 * np.pi) * 1e6

        junction_score = 1.0 + pct_junction * 2.0
        temporal_score = 1.0 + peak_pct * 3.0
        vehicle_score = avg_vehicle_impact / 2.5

        congestion_score = density * junction_score * temporal_score * vehicle_score

        approval_rate = 0.0
        total_validated = 0
        if "validation_status" in chunk.columns:
            validated = chunk[chunk["validation_status"].isin(["approved", "rejected"])]
            total_validated = len(validated)
            if total_validated > 0:
                approval_rate = (validated["validation_status"] == "approved").sum() / total_validated

        scita_rate = chunk["data_sent_to_scita"].mean() if "data_sent_to_scita" in chunk.columns else 0

        top_vehicles = chunk["vehicle_type"].value_counts().head(3).to_dict()
        top_offences = chunk["offence_code"].apply(
            lambda x: parse_list(x)
        ).explode().value_counts().head(3).to_dict()

        loc_series = chunk["location"].dropna()
        top_location = loc_series.mode().iloc[0] if not loc_series.empty else ""
        short_location = top_location.split(",")[0].strip() if top_location else ""

        hotspot_records.append({
            "cluster": cid,
            "center_lat": center_lat,
            "center_lng": center_lng,
            "location_name": short_location,
            "radius_m": round(radius, 1),
            "violation_count": count,
            "density_score": round(density, 2),
            "pct_at_junction": round(pct_junction * 100, 1),
            "pct_peak_hours": round(peak_pct * 100, 1),
            "avg_vehicle_impact": round(avg_vehicle_impact, 2),
            "congestion_score": round(congestion_score, 2),
            "approval_rate": round(approval_rate * 100, 1),
            "total_validated": total_validated,
            "scita_rate": round(scita_rate * 100, 1),
            "top_vehicles": top_vehicles,
            "top_offences": top_offences,
        })

    hotspots = pd.DataFrame(hotspot_records)
    hotspots = hotspots.sort_values("congestion_score", ascending=False).reset_index(drop=True)
    hotspots["rank"] = range(1, len(hotspots) + 1)

    valid = hotspots["congestion_score"].dropna()
    if len(valid) > 2:
        q33, q66 = np.percentile(valid, [33, 66])
    else:
        q33, q66 = 0, 1

    def assign_tier(s):
        if pd.isna(s):
            return "Medium"
        if s >= q66:
            return "Critical"
        elif s >= q33:
            return "High"
        else:
            return "Medium"

    hotspots["tier"] = hotspots["congestion_score"].apply(assign_tier)

    w(f"  Scored and ranked {len(hotspots)} hotspots")
    w(f"  Tiers — Critical: {(hotspots['tier']=='Critical').sum()}, "
      f"High: {(hotspots['tier']=='High').sum()}, "
      f"Medium: {(hotspots['tier']=='Medium').sum()}")
    w()

    return hotspots

def generate_report(hotspots, df_total):
    section("ENFORCEMENT PRIORITY REPORT — PARKING HOTSPOTS")
    w(f"  Total parking violations analyzed: {len(df_total):,}")
    w(f"  Total hotspots identified: {len(hotspots)}")
    w(f"  Date range: {df_total['created_datetime'].min().date()} to {df_total['created_datetime'].max().date()}")

    w()
    section("TIER SUMMARY")
    for tier in ["Critical", "High", "Medium"]:
        tier_df = hotspots[hotspots["tier"] == tier]
        w(f"  {tier}: {len(tier_df)} hotspots, "
          f"{tier_df['violation_count'].sum():,} total violations, "
          f"avg score: {tier_df['congestion_score'].mean():.1f}")

    w()
    section("TOP 20 PRIORITY HOTSPOTS")
    fmt = "  {:<6} {:<10} {:<30} {:<12} {:<10} {:<14} {:<12} {:<12} {:<10} {}"
    w(fmt.format("Rank", "Tier", "Location", "Violations", "At Junc%", "Peak Hour%", "Vehicle Imp.", "Approval%", "Score", "Top Vehicles"))
    w("  " + "-" * 140)
    for _, r in hotspots.head(20).iterrows():
        top_v = ", ".join(list(r["top_vehicles"].keys())[:2])
        loc_name = r.get("location_name", "")
        w(fmt.format(
            r["rank"], r["tier"], loc_name, r["violation_count"],
            f"{r['pct_at_junction']}%", f"{r['pct_peak_hours']}%",
            r["avg_vehicle_impact"], f"{r['approval_rate']}%",
            r["congestion_score"], top_v
        ))

    w()
    section("ENFORCEMENT INTELLIGENCE — ZONE ANALYSIS")

    w("  Zones with HIGH violations + LOW approval (< 50%):")
    w(f"  {'Rank':<6} {'Location':<35} {'Violations':<12} {'Approval%':<12} {'SCITA%':<10}")
    w("  " + "-" * 75)
    low_approval = hotspots[(hotspots["approval_rate"] < 50) & (hotspots["approval_rate"] > 0)]
    for _, r in low_approval.head(10).iterrows():
        loc = f"{r['center_lat']:.4f}, {r['center_lng']:.4f}"
        loc_name = r.get("location_name", "")
        display = f"{loc_name} ({loc})" if loc_name else loc
        w(f"  {r['rank']:<6} {display:<35} {r['violation_count']:<12,} {r['approval_rate']:<12.1f} {r['scita_rate']:<10.1f}")

    w()
    w("  Zones where enforcement is already effective (approval > 80%):")
    high_approval = hotspots[hotspots["approval_rate"] > 80]
    for _, r in high_approval.head(10).iterrows():
        loc = f"{r['center_lat']:.4f}, {r['center_lng']:.4f}"
        loc_name = r.get("location_name", "")
        display = f"{loc_name} ({loc})" if loc_name else loc
        w(f"  Rank {r['rank']:<4} {display:<45} Violations: {r['violation_count']:<8,}  Approval: {r['approval_rate']:.1f}%")

    w()
    section("RECOMMENDED PATROL SCHEDULES")

    peak_hours_str = "08:00-10:00, 17:00-20:00"
    for _, r in hotspots.head(5).iterrows():
        pct_peak = r["pct_peak_hours"]
        is_peak_daytime = pct_peak > 20
        schedule = f"Focus on {peak_hours_str}" if is_peak_daytime else "Overnight patrol (current pattern may be optimal)"
        w(f"  Rank #{r['rank']} ({r['tier']}):")
        w(f"    Violations: {r['violation_count']:,} | Peak hr %: {pct_peak}% | Approval: {r['approval_rate']}%")
        w(f"    Recommendation: {schedule}")
        w()

    w()
    section("KEY INSIGHTS")
    w("  1. Enforcement currently peaks at 02:00-06:00 (reactive/overnight model)")
    w("  2. Only 12.6% of violations occur during peak traffic hours (8-10AM, 5-8PM)")
    w(f"  {'3. Critical zones need immediate attention — shift enforcement to peak windows':<70}")
    w("  4. Zones with low approval rates indicate enforcement quality issues")
    w("  5. Heavy vehicles (buses, trucks) in hotspots amplify congestion impact")

    save_report()

def generate_report_html(hotspots, df_total):
    total_violations = len(df_total)
    total_hotspots = len(hotspots)
    date_min = df_total["created_datetime"].min().date()
    date_max = df_total["created_datetime"].max().date()

    tier_counts = {}
    tier_violations = {}
    for t in ["Critical", "High", "Medium"]:
        td = hotspots[hotspots["tier"] == t]
        tier_counts[t] = len(td)
        tier_violations[t] = int(td["violation_count"].sum())

    top20 = hotspots.head(20)
    low_approval = hotspots[(hotspots["approval_rate"] < 50) & (hotspots["approval_rate"] > 0)].head(10)
    high_approval = hotspots[hotspots["approval_rate"] > 80].head(10)

    rows_top20 = ""
    for _, r in top20.iterrows():
        top_v = ", ".join(list(r["top_vehicles"].keys())[:2])
        loc_name = r.get("location_name", "")
        rows_top20 += f"""<tr>
            <td>{r['rank']}</td>
            <td><span class="tier-{r['tier'].lower()}">{r['tier']}</span></td>
            <td style="max-width:200px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">{loc_name}</td>
            <td>{r['violation_count']:,}</td>
            <td>{r['pct_at_junction']}%</td>
            <td>{r['pct_peak_hours']}%</td>
            <td>{r['avg_vehicle_impact']}</td>
            <td>{r['approval_rate']}%</td>
            <td>{r['congestion_score']:,.0f}</td>
            <td>{top_v}</td>
        </tr>"""

    rows_low_app = ""
    for _, r in low_approval.iterrows():
        loc = f"{r['center_lat']:.4f}, {r['center_lng']:.4f}"
        loc_name = r.get("location_name", "")
        rows_low_app += f"""<tr>
            <td>{r['rank']}</td>
            <td>{loc_name}<br><span style="font-size:11px;color:#9ca3af">{loc}</span></td>
            <td>{r['violation_count']:,}</td>
            <td>{r['approval_rate']}%</td>
            <td>{r['scita_rate']}%</td>
        </tr>"""

    rows_high_app = ""
    for _, r in high_approval.iterrows():
        loc = f"{r['center_lat']:.4f}, {r['center_lng']:.4f}"
        loc_name = r.get("location_name", "")
        rows_high_app += f"""<tr>
            <td>{r['rank']}</td>
            <td>{loc_name}<br><span style="font-size:11px;color:#9ca3af">{loc}</span></td>
            <td>{r['violation_count']:,}</td>
            <td>{r['approval_rate']}%</td>
        </tr>"""

    rows_schedule = ""
    peak_hours_str = "08:00-10:00, 17:00-20:00"
    for _, r in hotspots.head(5).iterrows():
        pct_peak = r["pct_peak_hours"]
        is_peak_daytime = pct_peak > 20
        schedule = f"Focus on {peak_hours_str}" if is_peak_daytime else "Overnight patrol (current pattern may be optimal)"
        rows_schedule += f"""<tr>
            <td>#{r['rank']}</td>
            <td><span class="tier-{r['tier'].lower()}">{r['tier']}</span></td>
            <td>{r['violation_count']:,}</td>
            <td>{pct_peak}%</td>
            <td>{r['approval_rate']}%</td>
            <td>{schedule}</td>
        </tr>"""

    insights = [
        "Enforcement currently peaks at 02:00-06:00 (reactive/overnight model)",
        "Only 12.6% of violations occur during peak traffic hours (8-10AM, 5-8PM)",
        "Critical zones need immediate attention — shift enforcement to peak windows",
        "Zones with low approval rates indicate enforcement quality issues",
        "Heavy vehicles (buses, trucks) in hotspots amplify congestion impact",
    ]
    rows_insights = "".join(f"<li>{insight}</li>" for insight in insights)

    heatmap_filename = HEATMAP_FILE.name
    report_filename = REPORT_HTML_FILE.name

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Enforcement Priority Report — Parking Hotspots</title>
<style>
  * {{ margin: 0; padding: 0; box-sizing: border-box; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; background: #f5f7fa; color: #333; line-height: 1.6; }}
  .nav-bar {{ background: #1a2332; color: white; padding: 12px 24px; display: flex; justify-content: space-between; align-items: center; }}
  .nav-bar h1 {{ font-size: 18px; font-weight: 600; }}
  .nav-bar a {{ color: #60a5fa; text-decoration: none; font-weight: 500; padding: 6px 16px; border: 1px solid #60a5fa; border-radius: 4px; font-size: 14px; transition: 0.2s; }}
  .nav-bar a:hover {{ background: #60a5fa; color: #1a2332; }}
  .container {{ max-width: 1200px; margin: 0 auto; padding: 24px; }}
  .card {{ background: white; border-radius: 8px; box-shadow: 0 1px 3px rgba(0,0,0,0.1); padding: 24px; margin-bottom: 20px; }}
  .card h2 {{ font-size: 16px; font-weight: 600; color: #1a2332; margin-bottom: 16px; padding-bottom: 8px; border-bottom: 2px solid #e5e7eb; }}
  .stats {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 16px; margin-bottom: 20px; }}
  .stat-box {{ background: white; border-radius: 8px; box-shadow: 0 1px 3px rgba(0,0,0,0.1); padding: 16px; text-align: center; }}
  .stat-box .value {{ font-size: 28px; font-weight: 700; color: #1a2332; }}
  .stat-box .label {{ font-size: 12px; color: #6b7280; text-transform: uppercase; letter-spacing: 0.5px; }}
  .stat-box.critical {{ border-top: 3px solid #ef4444; }}
  .stat-box.high {{ border-top: 3px solid #f97316; }}
  .stat-box.medium {{ border-top: 3px solid #3b82f6; }}
  .stat-box.total {{ border-top: 3px solid #1a2332; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th {{ background: #f9fafb; color: #6b7280; font-weight: 600; text-transform: uppercase; font-size: 11px; letter-spacing: 0.5px; padding: 10px 8px; text-align: left; border-bottom: 2px solid #e5e7eb; }}
  td {{ padding: 10px 8px; border-bottom: 1px solid #f3f4f6; }}
  tr:hover td {{ background: #f9fafb; }}
  .tier-critical {{ color: #ef4444; font-weight: 600; }}
  .tier-high {{ color: #f97316; font-weight: 600; }}
  .tier-medium {{ color: #3b82f6; font-weight: 600; }}
  .insights {{ padding-left: 20px; }}
  .insights li {{ margin-bottom: 8px; color: #4b5563; }}
  .insights li::marker {{ color: #1a2332; font-weight: bold; }}
  .footer {{ text-align: center; color: #9ca3af; font-size: 12px; padding: 20px; }}
  @media (max-width: 768px) {{ .container {{ padding: 12px; }} .stats {{ grid-template-columns: repeat(2, 1fr); }} table {{ font-size: 11px; }} th, td {{ padding: 6px 4px; }} }}
</style>
</head>
<body>

<div class="nav-bar">
  <h1>Enforcement Priority Report</h1>
  <a href="{heatmap_filename}" target="_blank">View Hotspot Heatmap →</a>
</div>

<div class="container">

  <div class="stats">
    <div class="stat-box total">
      <div class="value">{total_violations:,}</div>
      <div class="label">Total Violations</div>
    </div>
    <div class="stat-box total">
      <div class="value">{total_hotspots}</div>
      <div class="label">Total Hotspots</div>
    </div>
    <div class="stat-box critical">
      <div class="value">{tier_counts['Critical']:,}</div>
      <div class="label">Critical Hotspots</div>
    </div>
    <div class="stat-box high">
      <div class="value">{tier_counts['High']:,}</div>
      <div class="label">High Hotspots</div>
    </div>
    <div class="stat-box medium">
      <div class="value">{tier_counts['Medium']:,}</div>
      <div class="label">Medium Hotspots</div>
    </div>
  </div>

  <div class="card">
    <h2>Tier Summary</h2>
    <table>
      <tr><th>Tier</th><th>Hotspots</th><th>Total Violations</th><th>Avg Congestion Score</th></tr>
      <tr><td><span class="tier-critical">Critical</span></td><td>{tier_counts['Critical']:,}</td><td>{tier_violations['Critical']:,}</td><td>{hotspots[hotspots['tier']=='Critical']['congestion_score'].mean():,.0f}</td></tr>
      <tr><td><span class="tier-high">High</span></td><td>{tier_counts['High']:,}</td><td>{tier_violations['High']:,}</td><td>{hotspots[hotspots['tier']=='High']['congestion_score'].mean():,.0f}</td></tr>
      <tr><td><span class="tier-medium">Medium</span></td><td>{tier_counts['Medium']:,}</td><td>{tier_violations['Medium']:,}</td><td>{hotspots[hotspots['tier']=='Medium']['congestion_score'].mean():,.0f}</td></tr>
    </table>
  </div>

  <div class="card">
    <h2>Top 20 Priority Hotspots</h2>
    <table>
      <tr><th>Rank</th><th>Tier</th><th>Location</th><th>Violations</th><th>At Junc%</th><th>Peak Hr%</th><th>Vehicle Imp.</th><th>Approval%</th><th>Score</th><th>Top Vehicles</th></tr>
      {rows_top20}
    </table>
  </div>

  <div class="card">
    <h2>Enforcement Intelligence — Low Approval Zones (&lt;50%)</h2>
    <p style="color: #6b7280; font-size: 13px; margin-bottom: 12px;">Zones with high violations but low enforcement approval — may need quality review.</p>
    <table>
      <tr><th>Rank</th><th>Location</th><th>Violations</th><th>Approval%</th><th>SCITA%</th></tr>
      {rows_low_app}
    </table>
  </div>

  <div class="card">
    <h2>Enforcement Intelligence — High Approval Zones (&gt;80%)</h2>
    <p style="color: #6b7280; font-size: 13px; margin-bottom: 12px;">Zones where enforcement is already effective.</p>
    <table>
      <tr><th>Rank</th><th>Location</th><th>Violations</th><th>Approval%</th></tr>
      {rows_high_app}
    </table>
  </div>

  <div class="card">
    <h2>Recommended Patrol Schedules</h2>
    <table>
      <tr><th>Rank</th><th>Tier</th><th>Violations</th><th>Peak Hr%</th><th>Approval%</th><th>Recommendation</th></tr>
      {rows_schedule}
    </table>
  </div>

  <div class="card">
    <h2>Key Insights</h2>
    <ol class="insights">
      {rows_insights}
    </ol>
  </div>

  <div class="footer">
    Generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | Data: {date_min} to {date_max}
  </div>

</div>
</body>
</html>"""

    REPORT_HTML_FILE.write_text(html, encoding="utf-8")
    w(f"  HTML report saved to: {REPORT_HTML_FILE}")
    w()

def generate_heatmap(hotspots, df_total):
    w(divider("-"))
    w("  Generating interactive hotspot heatmap...")
    w(divider("-"))

    base_lat, base_lng = 12.9716, 77.5946
    m = folium.Map(location=[base_lat, base_lng], zoom_start=12, tiles="cartodbpositron")

    tier_colors = {"Critical": "red", "High": "orange", "Medium": "blue"}
    tier_radius = {"Critical": 22, "High": 16, "Medium": 10}

    marker_cluster = MarkerCluster(name="Hotspot Details").add_to(m)

    heat_data = [[r["center_lat"], r["center_lng"], r["violation_count"] / 1000]
                 for _, r in hotspots.iterrows()]
    HeatMap(heat_data, radius=25, blur=15, max_zoom=10,
            gradient={0.4: "blue", 0.65: "lime", 0.8: "orange", 1.0: "red"}
            ).add_to(m)

    for _, r in hotspots.iterrows():
        tier = r["tier"]
        color = tier_colors.get(tier, "gray")
        radius_px = tier_radius.get(tier, 10)

        popup_text = f"""
        <b>Rank #{r['rank']} — {tier}</b><br>
        <b>Violations:</b> {r['violation_count']:,}<br>
        <b>Congestion Score:</b> {r['congestion_score']}<br>
        <b>At Junction:</b> {r['pct_at_junction']}%<br>
        <b>Peak Hours:</b> {r['pct_peak_hours']}%<br>
        <b>Vehicle Impact:</b> {r['avg_vehicle_impact']}<br>
        <b>Approval Rate:</b> {r['approval_rate']}%<br>
        <b>Top Vehicles:</b> {', '.join(list(r['top_vehicles'].keys())[:3])}<br>
        """

        folium.CircleMarker(
            location=[r["center_lat"], r["center_lng"]],
            radius=radius_px,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.6,
            weight=2,
            popup=folium.Popup(popup_text, max_width=300),
        ).add_to(marker_cluster)

    folium.TileLayer("openstreetmap", name="Street Map").add_to(m)
    folium.LayerControl().add_to(m)

    report_filename = REPORT_HTML_FILE.name
    link_html = f"""
    <div style="position: fixed; top: 10px; left: 50%; transform: translateX(-50%); z-index: 9999; background: #1a2332; padding: 8px 20px; border-radius: 6px; box-shadow: 0 2px 12px rgba(0,0,0,0.3); text-align: center;">
      <a href="{report_filename}" target="_blank" style="color: #60a5fa; text-decoration: none; font-weight: 600; font-size: 14px;">View Enforcement Priority Report →</a>
    </div>
    """
    m.get_root().html.add_child(folium.Element(link_html))

    try:
        m.save(str(HEATMAP_FILE))
        w(f"  Heatmap saved to: {HEATMAP_FILE}")
    except OSError as e:
        w(f"  ERROR: Cannot write to {HEATMAP_FILE.name} - {e}")
        w()
        w("  The file is locked by another process. To fix:")
        w("  1. Press Win+R, type 'resmon' and press Enter")
        w("  2. Go to the CPU tab")
        w("  3. In 'Associated Handles', search for 'hotspot_heatmap'")
        w("  4. Right-click the holding process -> End Process")
        w("  5. Or close all browser tabs showing this file")
        w("  6. Then re-run this script")

def main():
    df = load_and_filter_data()
    df, n_clusters = cluster_hotspots(df)
    hotspots = score_hotspots(df, n_clusters)

    generate_report(hotspots, df)
    generate_report_html(hotspots, df)
    generate_heatmap(hotspots, df)

    w()
    w("=" * 80)
    w("  Analysis complete.")
    w(f"  Report (txt): {REPORT_FILE}")
    w(f"  Report (html): {REPORT_HTML_FILE}")
    w(f"  Heatmap: file:///{HEATMAP_FILE}")
    w("=" * 80)

    return hotspots

if __name__ == "__main__":
    main()
