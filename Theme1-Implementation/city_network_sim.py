"""
City-Scale Multi-Class Traffic Microsimulation (Bangalore)
Single OSMnx graph download → all violations mapped → CA per road group → Folium map
"""
import sys, os, json, random, pickle
from datetime import datetime
from pathlib import Path
from collections import defaultdict

import pandas as pd
import numpy as np

from sklearn.cluster import KMeans

CSV_PATH = r"E:\Flipkart Gridlocks Hacakthon 2.0 R2\Theme1\jan to may police violation_anonymized791b166.csv"
OUTPUT_DIR = Path(__file__).parent
CACHE_DIR = OUTPUT_DIR / "cache"
GRAPH_FILE = CACHE_DIR / "bengaluru_drive.graphml"
EDGE_CACHE = CACHE_DIR / "edge_map.pkl"
os.makedirs(CACHE_DIR, exist_ok=True)

try:
    import osmnx as ox
    OSMNX_OK = True
except Exception:
    OSMNX_OK = False

try:
    import folium
    FOLIUM_OK = True
except Exception:
    FOLIUM_OK = False

PARKING_CODES = {"104","105","106","107","108","109","111","112","113","139"}
CA_L = 500
CA_T = 600
WARMUP = 200
P_BRAKE = 0.15
DENSITY = 0.08

_CLASSES = [
    ("2W",   4, 2),
    ("Car",  5, 1),
    ("Auto", 4, 1),
    ("LGV",  4, 1),
    ("Bus",  3, 1),
    ("Truck",3, 1),
]
CORDER = [c[0] for c in _CLASSES]
CATTRS = {c[0]: {"vmax":c[1],"accel":c[2]} for c in _CLASSES}

# Violation levels for per-edge speed drop lookups
# Geometric progression — covers 0→2000 cells at ~1.5× steps
VIOL_LEVELS = [0, 1, 2, 3, 5, 8, 12, 18, 25, 35, 50, 75, 100, 150, 200, 300,
               500, 750, 1000, 1500, 2000]

def nearest_level(nv, levels):
    return min(levels, key=lambda x: abs(x - nv))

VMAP = {
    "SCOOTER":"2W","MOTOR CYCLE":"2W","MOPED":"2W",
    "CAR":"Car","JEEP":"Car",
    "PASSENGER AUTO":"Auto","MAXI-CAB":"Auto","GOODS AUTO":"Auto",
    "LGV":"LGV","VAN":"LGV","TEMPO":"LGV","MINI LORRY":"LGV",
    "BUS (BMTC/KSRTC)":"Bus","PRIVATE BUS":"Bus","TOURIST BUS":"Bus",
    "FACTORY BUS":"Bus","SCHOOL VEHICLE":"Bus",
    "HGV":"Truck","LORRY/GOODS VEHICLE":"Truck","TANKER":"Truck","TRACTOR":"Truck",
    "OTHERS":"Car",
}

# Offence category mapping and severity weights (Phase 2)
OFFENCE_CATEGORIES = {
    "112":"standard","113":"standard","107":"standard","139":"standard",
    "104":"junction","105":"junction","106":"junction","111":"junction",
    "108":"multi","109":"multi",
}
SEVERITY_WEIGHTS = {"standard":1.0, "junction":0.5, "multi":1.2}

def w(*a):
    print(*a)

def sec(t):
    w();w("="*80);w(f"  {t}");w("="*80)

def load_data():
    w("Loading violations...")
    df = pd.read_csv(CSV_PATH, low_memory=False)
    df["cdt"] = pd.to_datetime(df["created_datetime"], format="mixed", utc=True)
    df["code_list"] = df["offence_code"].apply(
        lambda s: json.loads(str(s).replace("'",'"')) if pd.notna(s) else [])
    pk = df["code_list"].apply(lambda c: any(x in PARKING_CODES for x in map(str,c)))
    df = df[pk & df["latitude"].notna() & (df["latitude"]!=0)].copy()
    w(f"  {len(df):,} parking violations")
    return df

def get_bengaluru_graph(lat_min, lat_max, lng_min, lng_max):
    if GRAPH_FILE.exists():
        w("Loading cached Bengaluru graph...")
        return ox.load_graphml(str(GRAPH_FILE))
    if not OSMNX_OK:
        return None
    north, south = lat_max + 0.02, lat_min - 0.02
    east, west = lng_max + 0.02, lng_min - 0.02
    w(f"Downloading Bengaluru road network N={north:.3f} S={south:.3f} E={east:.3f} W={west:.3f}...")
    G = ox.graph_from_bbox((west, south, east, north), network_type="drive", simplify=True)
    ox.save_graphml(G, str(GRAPH_FILE))
    w(f"  Saved ({len(G.nodes)} nodes, {len(G.edges)} edges)")
    return G

def map_all_violations(df, G):
    w("Mapping 298K violations to graph edges...")
    lats = df["latitude"].values
    lngs = df["longitude"].values
    edges = ox.nearest_edges(G, lngs, lats)
    em = {}
    for i, (u, v, k) in enumerate(edges):
        ek = (u, v, k)
        if ek not in em:
            em[ek] = {"cnt": 0, "types": defaultdict(int), "codes": defaultdict(int), "lat": 0.0, "lng": 0.0}
        em[ek]["cnt"] += 1
        em[ek]["lat"] += lats[i]
        em[ek]["lng"] += lngs[i]
        vt = df.iloc[i].get("vehicle_type", "OTHERS")
        em[ek]["types"][vt] += 1
        for code in df.iloc[i].get("code_list", []):
            em[ek]["codes"][str(code)] += 1
    for ek in em:
        em[ek]["lat"] /= em[ek]["cnt"]
        em[ek]["lng"] /= em[ek]["cnt"]
    w(f"  {len(em)} unique edges with violations")
    return em

def add_road_props(em, G):
    w("Adding road properties from graph...")
    for u, v, k, ed in G.edges(keys=True, data=True):
        ek = (u, v, k)
        if ek not in em:
            continue
        ln = ed.get("lanes", 1)
        if isinstance(ln, list):
            ln = ln[0] if ln else 1
        try:
            ln = int(float(ln))
        except:
            ln = 1
        ln = max(1, min(ln, 4))
        sp = ed.get("maxspeed", "30")
        if isinstance(sp, list):
            sp = sp[0] if sp else "30"
        try:
            sp = float(sp)
        except:
            sp = 30
        em[ek].update({"lanes": ln, "maxspeed": sp})
    n = sum(1 for v in em.values() if "lanes" in v)
    w(f"  {n}/{len(em)} edges have properties")

def hwtype(ln, sp):
    if ln >= 4 or sp >= 60:
        return "arterial"
    if ln >= 2 or sp >= 40:
        return "collector"
    return "local"

def group_edges(em):
    g = defaultdict(list)
    for ek, ed in em.items():
        ln = ed.get("lanes", 1)
        sp = ed.get("maxspeed", 30)
        gk = (ln, hwtype(ln, sp))
        ed["group_key"] = gk
        ed["lanes"] = ln
        g[gk].append((ek, ed))
    return g

def infer_junction_type(node_data):
    highway = node_data.get("highway", "")
    if highway == "traffic_signals":
        return "signal"
    sc = node_data.get("street_count", 0)
    if sc <= 1: return "dead_end"
    if sc == 2: return "pass_through"
    if sc == 3: return "t_junction"
    if sc == 4: return "cross"
    return "complex"

def build_edge_network(em, G):
    ek_set = set(em.keys())
    for ek, ed in em.items():
        u, v, k = ek
        preds = [(pu, pv, pk) for pu, pv, pk in G.in_edges(u, keys=True)
                 if (pu, pv, pk) in ek_set and (pu, pv, pk) != ek]
        ed["predecessors"] = preds
        succs = [(su, sv, sk) for su, sv, sk in G.out_edges(v, keys=True)
                 if (su, sv, sk) in ek_set and (su, sv, sk) != ek]
        ed["successors"] = succs
        edge_data = G.edges.get(ek, {})
        ed["length_m"] = float(edge_data.get("length", 100))
        ed["u_junction"] = infer_junction_type(G.nodes[u])
        ed["v_junction"] = infer_junction_type(G.nodes[v])

def merge_types(edges):
    m = defaultdict(int)
    for _, ed in edges:
        for vt, c in ed.get("types", {}).items():
            m[vt] += c
    return dict(m)

def class_pcts(td):
    t = sum(td.values()) or 1
    p = defaultdict(float)
    for rt, c in td.items():
        p[VMAP.get(rt.upper(), "Car")] += c / t
    for c2 in CORDER:
        if p[c2] < 0.001:
            p[c2] = 0.01
    tp = sum(p.values())
    for c2 in list(p):
        p[c2] /= tp
    return dict(p)

def edge_cls_pcts(ed):
    """Convert edge's raw vehicle_type counts to class fractions (like class_pcts but per-edge)."""
    td = dict(ed.get("types", {}))
    t = sum(td.values()) or 1
    p = defaultdict(float)
    for vt, c in td.items():
        p[VMAP.get(vt.upper(), "Car")] += c / t
    for c2 in CORDER:
        if p[c2] < 0.001:
            p[c2] = 0.01
    tp = sum(p.values())
    for c2 in list(p):
        p[c2] /= tp
    return dict(p)

def profile_cluster(edges, k=4):
    """Cluster edges by vehicle class composition. Returns (centroids, assignments)."""
    X = []
    items = []
    for ek, ed in edges:
        pcts = edge_cls_pcts(ed)
        X.append([pcts[c] for c in CORDER])
        items.append(ek)
    k = min(k, max(2, len(X)))
    if len(X) < 2:
        centroid = {c: 1.0 / len(CORDER) for c in CORDER}
        return {0: centroid}, {ek: 0 for ek in items}
    km = KMeans(n_clusters=k, random_state=0, n_init="auto")
    labels = km.fit_predict(X)
    centroids = {}
    for pid in range(k):
        centroid_vec = km.cluster_centers_[pid]
        centroids[pid] = {c: float(centroid_vec[j]) for j, c in enumerate(CORDER)}
    assignments = {ek: int(labels[i]) for i, ek in enumerate(items)}
    return centroids, assignments

def offence_profile(ed):
    codes = ed.get("codes", {})
    total = sum(codes.values()) or 1
    cats = defaultdict(int)
    for code, cnt in codes.items():
        cats[OFFENCE_CATEGORIES.get(str(code), "standard")] += cnt
    return {c: cats[c] / total for c in ("standard","junction","multi")}

def effective_severity(op):
    return sum(SEVERITY_WEIGHTS[c] * op.get(c, 0) for c in ("standard","junction","multi"))

class MultiCA:
    def __init__(self, L, ln, vmax, cpts, vpos=None, rng=None):
        self.L = L
        self.ln = ln
        self.vmax = vmax
        self.rng = rng if rng else random
        self.occ = np.zeros((ln, L), dtype=np.int32)
        self.vel = np.zeros((ln, L), dtype=np.int32)
        self.cls = {}
        self.front = {}
        self.viol = np.zeros((ln, L), dtype=bool)
        self.nid = 1
        self.cross = 0
        if vpos:
            for p, la in vpos:
                if 0 <= la < ln and 0 <= p < L:
                    self.viol[la, p] = True
        self._place(cpts)

    def _place(self, cpts):
        cs = [c for c in CORDER if cpts.get(c, 0) > 0]
        if not cs:
            cs = ["Car"]
            cpts = {"Car": 1}
        wt = [cpts[c] for c in cs]
        for la in range(self.ln):
            p = 0
            while p < self.L:
                if self.viol[la, p]:
                    p += 1
                    continue
                if self.rng.random() >= DENSITY:
                    p += 1
                    continue
                cl = self.rng.choices(cs, weights=wt)[0]
                vid = self.nid
                self.nid += 1
                self.occ[la, p] = vid
                self.vel[la, p] = self.vmax
                self.cls[vid] = cl
                self.front[vid] = (la, p)
                p += self.vmax + 1

    @classmethod
    def from_layout(cls, L, ln, layout, viol, rng):
        ca = cls.__new__(cls)
        ca.L = L
        ca.ln = ln
        ca.rng = rng
        ca.occ = layout["occ"].copy()
        ca.vel = layout["vel"].copy()
        ca.cls = layout["cls"].copy()
        ca.front = layout["front"].copy()
        ca.nid = layout["nid"]
        ca.viol = viol.copy()
        ca.cross = 0
        return ca

    def step(self):
        self.cross = 0
        for la in range(self.ln):
            old = self.occ[la].copy()
            vel = self.vel[la]
            vi = self.viol[la]
            nocc = np.zeros(self.L, dtype=np.int32)
            nvel = np.zeros(self.L, dtype=np.int32)
            for p in range(self.L - 1, -1, -1):
                vid = old[p]
                if vid == 0 or (p > 0 and old[p - 1] == vid):
                    continue
                at = CATTRS[self.cls[vid]]
                vm = at["vmax"]
                ac = at["accel"]
                ld = None
                for d in range(1, self.L):
                    cp = (p + d) % self.L
                    if old[cp] != 0 and old[cp] != vid:
                        ld = cp
                        break
                gap = (ld - p - 1) % self.L if ld else self.L - p - 1
                v = vel[p]
                for d in range(1, vm + 2):
                    if vi[(p + d) % self.L]:
                        v = min(v, 1)
                        break
                v = min(v + ac, vm, gap)
                if v > 0 and self.rng.random() < P_BRAKE:
                    v = max(0, v - 1)
                np2 = (p + v) % self.L
                nocc[np2] = vid
                nvel[np2] = v
                self.front[vid] = (la, np2)
                if np2 < p:
                    self.cross += 1
            self.occ[la] = nocc
            self.vel[la] = nvel

    def avg_spd(self):
        s = []
        for la in range(self.ln):
            o = self.occ[la]
            v = self.vel[la]
            for p in range(self.L):
                if o[p] > 0 and v[p] > 0:
                    s.append(v[p])
        return np.mean(s) if s else -1

    def qlen(self):
        mq = 0
        for la in range(self.ln):
            q = 0
            o = self.occ[la]
            v = self.vel[la]
            for p in range(self.L):
                if o[p] > 0 and v[p] < 2:
                    q += 1
                elif q > 0:
                    mq = max(mq, q)
                    q = 0
            mq = max(mq, q)
        return mq

def build_base_layout(ln, cp, seed):
    """Create one deterministic vehicle layout (0 violations). Returns layout dict."""
    rng = random.Random(seed)
    vpos = []
    ca = MultiCA(CA_L, ln, 3, cp, vpos, rng)
    free = [(la, p) for la in range(ln) for p in range(CA_L) if ca.occ[la, p] == 0]
    return {
        "occ": ca.occ.copy(),
        "vel": ca.vel.copy(),
        "cls": ca.cls.copy(),
        "front": ca.front.copy(),
        "nid": ca.nid,
        "free": free,
    }

def sim_with_layout(layout, nv, seed):
    """Run CA on a layout clone with nv violations. Same base vehicles; only violations differ."""
    ln = layout["occ"].shape[0]
    rng = random.Random(seed)
    free = list(layout["free"])
    rng.shuffle(free)
    chosen = free[:min(nv, len(free))]
    viol = np.zeros((ln, CA_L), dtype=bool)
    for la, p in chosen:
        viol[la, p] = True
    ca = MultiCA.from_layout(CA_L, ln, layout, viol, rng)
    speeds = []
    for t in range(CA_T):
        ca.step()
        if t >= WARMUP and t % 3 == 0:
            speeds.append(ca.avg_spd())
    return np.mean(speeds) if speeds else -1

def sim_group_levels(gk, edges, label, group_idx, cp=None):
    ln, _ = gk
    ms = max(e[1].get("maxspeed", 30) for e in edges)
    vm = max(2, min(8, int(ms / 10)))
    if cp is None:
        cp = class_pcts(merge_types(edges))
    total_viol = sum(e[1]["cnt"] for e in edges)
    n_edges = len(edges)
    w(f"  {label}: {ln} lanes, {n_edges} edges, {total_viol} viol, vmax={vm}")

    base_seed = group_idx * 100000 + 7919
    layout = build_base_layout(ln, cp, base_seed)
    base_vehicles = len(layout["cls"])
    w(f"    base layout: {base_vehicles} vehicles, {len(layout['free'])} free cells")

    # Simulate all VIOL_LEVELS; sim_with_layout caps internally at free cells
    levels = list(VIOL_LEVELS)
    res = {}
    for nv in levels:
        seed = base_seed + nv * 79 + 1
        spd = sim_with_layout(layout, nv, seed)
        res[nv] = spd
        w(f"    viol={nv:3d}: spd={spd:.2f}")
    return res

def compute_spillback(em, allr, iterations=3):
    drops = {}
    for ek, ed in em.items():
        nv = ed["cnt"]
        pid = ed.get("profile_id", 0)
        gk = ed.get("group_key")
        if gk is None:
            drops[ek] = 0; continue
        lvls = allr.get((gk, pid)) or allr.get((gk, 0))
        if lvls and 0 in lvls:
            base = lvls[0]
            near = min(lvls, key=lambda x: abs(x - nv))
            cur = lvls[near]
            dp = int(((base - cur) / max(base, 0.1) * 100) if base > 0 else 0)
            drops[ek] = max(0, dp)
        else:
            drops[ek] = 0
    sd = sorted(drops.values())
    thr = max(sd[int(len(sd) * 0.85)], 15) if sd else 15
    seeds = {ek for ek, dp in drops.items() if dp >= thr}
    spill = {ek: {"depth": 0, "from": set(), "spill_veh": 0} for ek in em}
    for seed in seeds:
        seen = {seed}
        fringe = [(pek, 1) for pek in em[seed].get("predecessors", [])]
        while fringe:
            ek, d = fringe.pop(0)
            if ek in seen or d > iterations:
                continue
            seen.add(ek)
            s = spill[ek]
            if d > s["depth"]:
                s["depth"] = d
            s["from"].add(seed)
            s["spill_veh"] += max(1, int(drops[seed] // d))
            for pek in em[ek].get("predecessors", []):
                if pek not in seen:
                    fringe.append((pek, d + 1))
    for ek in spill:
        spill[ek]["from"] = list(spill[ek]["from"])
        spill[ek]["spill_veh"] = min(spill[ek]["spill_veh"], 999)
    return spill

def build_map_per_edge(allr, em, grp, spill=None):
    w("Building Folium map (per-edge coloring)...")
    m = folium.Map(location=[12.97, 77.59], zoom_start=12, tiles="openstreetmap")
    fg = {}
    for gk in grp:
        name = f"{gk[1]} ({gk[0]}l)"
        fg[gk] = folium.FeatureGroup(name=name).add_to(m)
    sfg = folium.FeatureGroup(name="Spillback (3-hop)").add_to(m)
    all_drops = []
    for gk, edges in grp.items():
        sample = edges if len(edges) <= 300 else random.sample(edges, 300)
        for ek, ed in sample:
            pid = ed.get("profile_id", 0)
            lvls = allr.get((gk, pid))
            if lvls is None:
                lvls = allr.get((gk, 0))
            if lvls is None:
                continue
            base = lvls[0]
            nv = ed["cnt"]
            op = offence_profile(ed)
            sev = effective_severity(op)
            eff_nv = max(1, int(nv * sev))
            nearest = nearest_level(eff_nv, list(lvls.keys()))
            cur = lvls[nearest]
            dp = max(0, ((base - cur) / max(base, 0.1) * 100) if base > 0 else 0)
            all_drops.append(dp)
            co = "#22c55e" if dp < 15 else ("#f97316" if dp < 35 else "#ef4444")
            mit_nv = nearest_level(int(eff_nv * 0.5), list(lvls.keys()))
            mit_cur = lvls[mit_nv]
            mit_dp = max(0, ((base - mit_cur) / max(base, 0.1) * 100) if base > 0 else 0)
            note = ""
            if nv > 500:
                note = "<br><em>50% enforcement insufficient (road still saturated)</em>" if mit_dp >= dp else ""
            uj = ed.get("u_junction", "?")
            vj = ed.get("v_junction", "?")
            pred_c = len(ed.get("predecessors", []))
            succ_c = len(ed.get("successors", []))
            sb = ""
            if spill and ek in spill and spill[ek]["depth"] > 0:
                s = spill[ek]
                sb = f"<br>Spillback: depth {s['depth']}, {s['spill_veh']} veh from {len(s['from'])} downstream edges"
            op_str = f"S{op.get('standard',0):.0%} J{op.get('junction',0):.0%} M{op.get('multi',0):.0%}"
            popup_text = (
                f"Group: {gk[1]} ({gk[0]}l)<br>"
                f"Profile: {ed.get('profile_id', 'avg')}<br>"
                f"Violations: {nv} (eff {eff_nv}) Sev: {sev:.2f}<br>"
                f"Offence: {op_str}<br>"
                f"Speed drop: {dp:.1f}%<br>"
                f"Mitigated drop: {mit_dp:.1f}%{note}<br>"
                f"Junction: {uj} → {vj}<br>"
                f"Pred: {pred_c} | Succ: {succ_c}{sb}"
            )
            folium.CircleMarker(
                location=[ed["lat"], ed["lng"]],
                radius=4, color=co, fill=True, fill_color=co, fill_opacity=0.7,
                popup=folium.Popup(popup_text, max_width=220),
            ).add_to(fg[gk])
            if spill and ek in spill and spill[ek]["depth"] > 0:
                s = spill[ek]
                sb_co = "#eab308" if s["depth"] == 1 else ("#f97316" if s["depth"] == 2 else "#ef4444")
                folium.CircleMarker(
                    location=[ed["lat"], ed["lng"]],
                    radius=8, color=sb_co, fill=False, weight=2, opacity=0.5,
                    popup=f"Spillback depth {s['depth']}: {s['spill_veh']} veh overflow from {len(s['from'])} edge(s)",
                ).add_to(sfg)
    folium.LayerControl(collapsed=False).add_to(m)
    fp = OUTPUT_DIR / "city_congestion_map.html"
    try:
        m.save(str(fp))
        sz_mb = fp.stat().st_size / 1e6
        w(f"  Saved: {fp} ({sz_mb:.1f} MB)")
    except OSError:
        w("  ERROR: Cannot write - close the file in other apps and retry")
    w(f"  Sampled edges: {len(all_drops):,}  Mean drop: {np.mean(all_drops):.1f}%  Max drop: {max(all_drops):.1f}%")
    return all_drops

def main():
    T0 = datetime.now()
    sec("BENGALURU CITY-SCALE TRAFFIC SIMULATION")
    w(f"  {T0:%Y-%m-%d %H:%M:%S}")
    w(f"  OSMnx={OSMNX_OK} Folium={FOLIUM_OK}")

    df = load_data()

    sec("DOWNLOAD / LOAD BENGALURU GRAPH")
    G = get_bengaluru_graph(df["latitude"].min(), df["latitude"].max(),
                            df["longitude"].min(), df["longitude"].max())
    if G is None:
        w("FATAL: No graph available")
        return
    w(f"  Nodes: {len(G.nodes):,}  Edges: {len(G.edges):,}")

    sec("MAP VIOLATIONS TO EDGES")
    em = map_all_violations(df, G)

    sec("ROAD PROPERTIES")
    add_road_props(em, G)

    sec("EDGE NETWORK (adjacency + junctions)")
    build_edge_network(em, G)
    jtypes = {}
    for ek, ed in em.items():
        for jt in (ed.get("u_junction"), ed.get("v_junction")):
            jtypes[jt] = jtypes.get(jt, 0) + 1
    for jt, c in sorted(jtypes.items(), key=lambda x: -x[1]):
        w(f"  {jt}: {c} edge endpoints")

    sec("OFFENCE PROFILES")
    cat_totals = {"standard":0,"junction":0,"multi":0}
    sev_sum = 0
    for ed in em.values():
        op = offence_profile(ed)
        sev_sum += effective_severity(op)
        for c in cat_totals:
            cat_totals[c] += op[c]
    n = len(em)
    w(f"  Mean severity: {sev_sum/n:.3f}")
    for c in cat_totals:
        w(f"  {c}: {cat_totals[c]/n:.1%}")

    sec("GROUP EDGES")
    grp = group_edges(em)
    w(f"  {len(grp)} road groups")
    for gk, el in sorted(grp.items()):
        w(f"    {gk[1]} ({gk[0]}l): {len(el)} edges")

    sec("SIMULATION PER GROUP (per-edge violation levels)")
    allr = {}
    profile_count = 0
    total_profiles = sum(4 for _ in grp)
    for i, (gk, el) in enumerate(grp.items()):
        w(f"\n  --- Group {i+1}/{len(grp)}: {gk} ---")
        # Cluster edges by vehicle class composition
        centroids, assignments = profile_cluster(el, k=4)
        # Store profile assignment on each edge's data
        for ek, pid in assignments.items():
            if ek in em:
                em[ek]["profile_id"] = pid
        for pid in sorted(centroids):
            label = f"{gk[1]}_{gk[0]}l_p{pid}"
            profile_count += 1
            pct = profile_count / total_profiles * 100
            elapsed = (datetime.now() - T0).total_seconds()
            eta = (elapsed / profile_count) * (total_profiles - profile_count) if profile_count > 0 else 0
            w(f"\n  [{datetime.now():%H:%M:%S}] Profile {profile_count}/{total_profiles} ({pct:.0f}%) | elapsed {elapsed/60:.0f}m {elapsed%60:.0f}s | ETA {eta/60:.0f}m {eta%60:.0f}s | {label}")
            w(f"    Profile {pid}: {centroids[pid]}")
            allr[(gk, pid)] = sim_group_levels(gk, el, label, i, cp=centroids[pid])

    sec("SPILLBACK PROPAGATION (3-hop)")
    spill = compute_spillback(em, allr, iterations=3)
    spill_edges = sum(1 for s in spill.values() if s["depth"] > 0)
    max_depth = max(s["depth"] for s in spill.values())
    w(f"  {spill_edges} edges affected by spillback")
    w(f"  Max spillback depth: {max_depth} hops")

    sec("CONGESTION MAP (per-edge coloring + spillback)")
    sd = build_map_per_edge(allr, em, grp, spill=spill)

    sec("SUMMARY")
    w("  Group baselines (free-flow avg speed):")
    for k in sorted(allr):
        gk, pid = k
        w(f"    {gk[1]} ({gk[0]}l) p{pid}: baseline={allr[k][0]:.2f}")
    w(f"  Spillback: {spill_edges} edges affected (max depth {max_depth})")

    sec("COMPLETE")
    total_elapsed = (datetime.now() - T0).total_seconds()
    w(f"  {datetime.now():%Y-%m-%d %H:%M:%S}")
    w(f"  Total runtime: {total_elapsed/60:.1f} minutes")
    w(f"  Map: {OUTPUT_DIR/'city_congestion_map.html'}")

if __name__ == "__main__":
    main()
