import pandas as pd
import json
import sys
from datetime import datetime
from pathlib import Path

# ── Config ────────────────────────────────────────────────────────────────────
CSV_PATH    = "E:\Flipkart Gridlocks Hacakthon 2.0 R2\Theme1\jan to may police violation_anonymized791b166.csv"
OUTPUT_FILE = "violation_analysis_report.txt"

CODE_NAMES = {
    "104": "Parking near Road Crossing",
    "105": "Parking on Footpath",
    "106": "Parking near Traffic Light / Zebra",
    "107": "Parking in Main Road",
    "108": "Parking Opposite Parked Vehicle",
    "109": "Double Parking",
    "110": "Fail to Use Safety Belts",
    "111": "Parking near Bustop / School / Hospital",
    "112": "Wrong Parking",
    "113": "No Parking",
    "115": "Jumping Traffic Signal",
    "116": "Defective Number Plate",
    "123": "Carrying Lengthy Material",
    "124": "Refuse to Go for Hire",
    "125": "Demanding Excess Fare",
    "130": "Violating Lane Discipline",
    "133": "Using Black Film / Tinted Glass",
    "134": "U-Turn Prohibited",
    "135": "Against One Way / No Entry",
    "136": "Obstructing Driver",
    "139": "Parking Other than Bus Stop",
    "140": "Rider Not Wearing Helmet",
    "144": "Without Side Mirror",
    "146": "Stopping on White / Stop Line",
    "147": "HTV Prohibited",
    "237": "2W/3W - Using Mobile Phone",
    "437": "Other - Using Mobile Phone",
}

# ── Writer: prints to console AND collects lines for the text file ─────────────
_lines = []

def w(*args, **kwargs):
    """Print to stdout and collect into _lines."""
    text = " ".join(str(a) for a in args)
    print(text, **kwargs)
    _lines.append(text)

def divider(char="─", width=80):
    return char * width

def section(title):
    w()
    w(divider("═"))
    w(f"  {title}")
    w(divider("═"))

def write_table(df, col_widths, headers):
    fmt = "  ".join(f"{{:<{w}}}" for w in col_widths)
    w(f"  {fmt.format(*headers)}")
    w(f"  {divider('-', sum(col_widths) + 2 * (len(col_widths) - 1))}")
    for row in df.itertuples(index=False):
        cells = [str(v) for v in row]
        w(f"  {fmt.format(*cells)}")

def save_report():
    Path(OUTPUT_FILE).write_text("\n".join(_lines) + "\n", encoding="utf-8")
    w()
    w(divider("═"))
    w(f"  Report saved to: {OUTPUT_FILE}")
    w(divider("═"))

# ── Helpers ───────────────────────────────────────────────────────────────────
def parse_list(s):
    try:
        return json.loads(str(s).replace("'", '"'))
    except Exception:
        return [str(s)]

# ── Load & prepare ────────────────────────────────────────────────────────────
w(divider("═"))
w("  Bengaluru Traffic Violations - Offence Code Analysis")
w(f"  Generated : {datetime.now().strftime('%Y-%m-%d  %H:%M:%S')}")
w(divider("═"))

df = pd.read_csv(CSV_PATH)
df["created_datetime"] = pd.to_datetime(df["created_datetime"], format="ISO8601", utc=True)
df["hour"] = df["created_datetime"].dt.hour
df["code_list"] = df["offence_code"].apply(parse_list)

exploded = df.explode("code_list").rename(columns={"code_list": "code"})
exploded["code"] = exploded["code"].astype(str).str.strip()
exploded["violation"] = exploded["code"].map(CODE_NAMES).fillna("Unknown")

total = len(df)
w(f"  Source file   : {CSV_PATH}")
w(f"  Total records : {total:,}")
w(f"  Date range    : {df['created_datetime'].min().date()}  to  {df['created_datetime'].max().date()}")


# ── 1. Junction violations ────────────────────────────────────────────────────
section("1 of 5  |  Most Common Offence Codes in Junction Violations")

junc = exploded[exploded["junction_name"] != "No Junction"]
t = junc["code"].value_counts().reset_index()
t.columns = ["code", "count"]
t["violation"]            = t["code"].map(CODE_NAMES).fillna("Unknown")
t["pct_of_junction"]      = (t["count"] / len(junc) * 100).map("{:.1f}%".format)

write_table(
    t[["code", "violation", "count", "pct_of_junction"]],
    col_widths=[6, 44, 10, 22],
    headers=["Code", "Violation", "Count", "% of junction records"],
)
w()
w(f"  Total junction records : {len(junc):,}  ({len(junc)/total*100:.1f}% of all records)")


# ── 2. Codes sent to SCITA ────────────────────────────────────────────────────
section("2 of 5  |  Offence Codes Sent to SCITA  (sorted by count)")

scita      = exploded[exploded["data_sent_to_scita"] == True]
total_scita = len(scita)

t = scita["code"].value_counts().reset_index()
t.columns = ["code", "count"]
t["violation"]         = t["code"].map(CODE_NAMES).fillna("Unknown")
t["pct_of_scita"]      = (t["count"] / total_scita * 100).map("{:.1f}%".format)

write_table(
    t[["code", "violation", "count", "pct_of_scita"]],
    col_widths=[6, 44, 10, 20],
    headers=["Code", "Violation", "Count", "% of SCITA records"],
)
w()
w(f"  Total SCITA records : {total_scita:,}  ({total_scita/total*100:.1f}% of all records)")
w()
w("  Note: SCITA count can exceed total because records with multiple offence")
w("  codes are counted once per code after exploding the code list.")


# ── 3. Most approved codes ────────────────────────────────────────────────────
section("3 of 5  |  Offence Codes by Validation  (sorted by approved count)")

approved = exploded[exploded["validation_status"] == "approved"]
rejected = exploded[exploded["validation_status"] == "rejected"]

app_cnt = approved["code"].value_counts().rename("approved")
rej_cnt = rejected["code"].value_counts().rename("rejected")

t = pd.concat([app_cnt, rej_cnt], axis=1).fillna(0).astype(int).reset_index()
t.columns = ["code", "approved", "rejected"]
t["total_validated"] = t["approved"] + t["rejected"]
t["approval_rate"]   = (t["approved"] / t["total_validated"] * 100).map("{:.1f}%".format)
t = t.sort_values("approved", ascending=False).reset_index(drop=True)
t["violation"] = t["code"].map(CODE_NAMES).fillna("Unknown")

write_table(
    t[["code", "violation", "approved", "rejected", "total_validated", "approval_rate"]],
    col_widths=[6, 44, 10, 10, 17, 14],
    headers=["Code", "Violation", "Approved", "Rejected", "Total validated", "Approval rate"],
)
w()
w(f"  Total approved : {len(approved):,}   |   Total rejected : {len(rejected):,}")


# ── 4. Code x vehicle type ────────────────────────────────────────────────────
section("4 of 5  |  Offence Code x Vehicle Type  (top 30, sorted by count)")

t = (
    exploded
    .groupby(["code", "violation", "vehicle_type"])
    .size()
    .reset_index(name="count")
    .sort_values("count", ascending=False)
    .head(30)
    .reset_index(drop=True)
)
t.index     += 1
t.index.name = "rank"
t = t.reset_index()

write_table(
    t[["rank", "code", "violation", "vehicle_type", "count"]],
    col_widths=[6, 6, 44, 20, 10],
    headers=["Rank", "Code", "Violation", "Vehicle type", "Count"],
)


# ── 5. Code x hour ────────────────────────────────────────────────────────────
section("5 of 5  |  Offence Code x Hour of Day  (top 30, sorted by count)")

t = (
    exploded
    .groupby(["code", "violation", "hour"])
    .size()
    .reset_index(name="count")
    .sort_values("count", ascending=False)
    .head(30)
    .reset_index(drop=True)
)
t["hour_label"] = t["hour"].map(lambda h: f"{h:02d}:00 - {h:02d}:59")
t.index      += 1
t.index.name  = "rank"
t = t.reset_index()

write_table(
    t[["rank", "code", "violation", "hour_label", "count"]],
    col_widths=[6, 6, 44, 16, 10],
    headers=["Rank", "Code", "Violation", "Hour (IST)", "Count"],
)

w()
w(divider("═"))
w("  Analysis complete.")
w(divider("═"))

# ── Save to file ──────────────────────────────────────────────────────────────
save_report()