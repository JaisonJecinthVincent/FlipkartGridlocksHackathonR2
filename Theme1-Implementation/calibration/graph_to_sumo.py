"""Export OSMnx graph subgraph to SUMO .net.xml via netconvert.

Since the Bengaluru graph is simplified (cannot use ox.save_graph_xml),
we manually write OSM XML with nodes, ways, and tags that netconvert can consume.
"""

import subprocess
from pathlib import Path

CALIB_DIR = Path(__file__).parent
SUMO_NETS = CALIB_DIR / "sumo_nets"
SUMO_NETS.mkdir(exist_ok=True)

w = lambda *a: print(*a)


def _way_id(u, v, k):
    """Generate a deterministic way ID from edge tuple."""
    return abs(hash((u, v, k))) % (2**31)


def export_corridor_osm(graph, corridor_nodes, corridor_edges, corridor_name):
    """
    Manually write OSM XML from a corridor's subgraph.
    Works with both simplified and unsimplified OSMnx graphs.

    Parameters
    ----------
    graph : networkx.MultiDiGraph
        Full OSMnx graph (simplified is OK).
    corridor_nodes : list
        Node IDs along the corridor path (in order).
    corridor_edges : list of tuples
        (u, v, k) edge tuples for the corridor.
    corridor_name : str
        Name for output files.

    Returns
    -------
    osm_path : Path
        Path to the OSM XML file.
    """
    osm_path = SUMO_NETS / f"{corridor_name}.osm"

    # Collect all nodes reachable from our edges (in case corridor_nodes is incomplete)
    node_set = set(corridor_nodes)
    for u, v, k in corridor_edges:
        node_set.add(u)
        node_set.add(v)
        # Also add predecessor/successor nodes within 1 hop for network context
        for pu, pv, pk in graph.in_edges(u, keys=True):
            node_set.add(pu)
        for su, sv, sk in graph.out_edges(v, keys=True):
            node_set.add(sv)

    with open(osm_path, "w", encoding="utf-8") as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n')
        f.write('<osm version="0.6" generator="graph_to_sumo">\n')

        # Write nodes
        for n in node_set:
            if n not in graph.nodes:
                continue
            nd = graph.nodes[n]
            lat = nd.get("y", nd.get("lat", 12.97))
            lon = nd.get("x", nd.get("lon", 77.59))
            f.write(f'  <node id="{n}" lat="{lat}" lon="{lon}" />\n')

        # Write ways (edges)
        for u, v, k in corridor_edges:
            if (u, v, k) not in graph.edges:
                continue
            ed = graph.edges[(u, v, k)]
            wid = _way_id(u, v, k)
            f.write(f'  <way id="{wid}">\n')
            f.write(f'    <nd ref="{u}" />\n')
            f.write(f'    <nd ref="{v}" />\n')

            # OSM highway tag (critical for netconvert)
            hw = ed.get("highway", "unclassified")
            if isinstance(hw, list):
                hw = hw[0]
            f.write(f'    <tag k="highway" v="{hw}" />\n')

            # Lanes
            ln = ed.get("lanes", "1")
            if isinstance(ln, list):
                ln = ln[0]
            f.write(f'    <tag k="lanes" v="{ln}" />\n')

            # Max speed
            sp = ed.get("maxspeed", "30")
            if isinstance(sp, list):
                sp = sp[0]
            f.write(f'    <tag k="maxspeed" v="{sp}" />\n')

            # One-way
            oneway = ed.get("oneway", "no")
            if oneway in (True, "yes", "true", "1"):
                f.write(f'    <tag k="oneway" v="yes" />\n')

            # Name (if available)
            name = ed.get("name", "")
            if name:
                f.write(f'    <tag k="name" v="{name}" />\n')

            f.write(f'  </way>\n')

        f.write('</osm>\n')

    w(f"  Wrote OSM XML: {osm_path} ({len(node_set)} nodes, {len(corridor_edges)} ways)")
    return osm_path


def osm_to_net(osm_path, corridor_name, extra_opts=None):
    """
    Convert OSM XML to SUMO .net.xml via netconvert.
    """
    net_path = SUMO_NETS / f"{corridor_name}.net.xml"
    cmd = [
        "netconvert",
        "--osm-files", str(osm_path),
        "-o", str(net_path),
        "--geometry.max-segment-length", "50",
        "--junctions.join", "true",
        "--tls.discard-loaded", "true",
        "--tls.discard-simple", "true",
    ]
    if extra_opts:
        cmd.extend(extra_opts)

    w(f"  Running: {' '.join(str(c) for c in cmd[:6])}...")
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if r.returncode != 0:
        w(f"  netconvert ERROR:\n{r.stderr[:2000]}")
        raise RuntimeError(f"netconvert failed for {corridor_name}")
    w(f"  OK: {net_path}")

    # Print edge mapping
    _print_edge_mapping(net_path)
    return net_path


def _print_edge_mapping(net_path):
    """Parse .net.xml and print edge from/to/node info for mapping."""
    import xml.etree.ElementTree as ET
    try:
        tree = ET.parse(net_path)
        root = tree.getroot()
        edges = []
        for edge in root.iter("edge"):
            eid = edge.get("id", "")
            fr = edge.get("from", "")
            to = edge.get("to", "")
            if eid and not eid.startswith(":"):  # skip internal edges
                edges.append((eid, fr, to))
        w(f"  SUMO edges: {len(edges)}")
        for eid, fr, to in edges[:8]:
            w(f"    {eid}: {fr} -> {to}")
        if len(edges) > 8:
            w(f"    ... and {len(edges)-8} more")
    except Exception as e:
        w(f"  (could not parse edge mapping: {e})")


def export_and_convert(graph, corridor_nodes, corridor_edges, corridor_name, extra_opts=None):
    """Export subgraph to OSM XML, then convert to SUMO .net.xml."""
    osm_path = export_corridor_osm(graph, corridor_nodes, corridor_edges, corridor_name)
    return osm_to_net(osm_path, corridor_name, extra_opts)
