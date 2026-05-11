"""
Extract OD demand from TLC data for SUMO simulation.

Outputs:
  - od_baseline.flow.xml  (normal workday trips)
  - od_blizzard.flow.xml  (blizzard day trips)
  - zone_edge_map.csv     (zone ID -> SUMO edge ID mapping)
"""
import pickle, gzip, os
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point, Polygon
import osmnx as ox
import sumolib

PROJ = Path("C:/Users/50804/PycharmProjects/Atlas/atlas_mvp_sumo_real")
TLC_DATA = Path("C:/Users/50804/PycharmProjects/Atlas/atlas_mvp_real/data")
TLC_OUT = Path("C:/Users/50804/PycharmProjects/Atlas/atlas_mvp_real/output")

# ── Bounding box ─────────────────────────────────────────────
NORTH, SOUTH = 40.764, 40.748
EAST, WEST = -73.973, -73.994

# ── Params ───────────────────────────────────────────────────
PEAK_HOUR = 8        # 8-9 AM peak
SCALE_FACTOR = 3.0   # Scale demand for simulation (higher to reach congestion)
SIM_HOURS = 2        # Simulate 2 hours

# ═══════════════════════════════════════════════════════════════

def get_midtown_zones():
    """Return set of TLC zone IDs in midtown area."""
    shp = TLC_DATA / "taxi_zones" / "taxi_zones" / "taxi_zones.shp"
    zones = gpd.read_file(shp).to_crs("EPSG:4326")
    bbox = Polygon([(WEST, SOUTH), (EAST, SOUTH), (EAST, NORTH), (WEST, NORTH)])
    midtown = zones[zones.intersects(bbox)]
    return set(midtown["LocationID"]), midtown


def count_od_pairs(month_files, midtown_ids, date_filter_func):
    """Count trips between zone pairs for given scenario."""
    counts = Counter()
    for fpath in month_files:
        df = pd.read_parquet(fpath)
        df = df[df["tpep_pickup_datetime"].between("2022-01-01", "2022-03-31 23:59")]
        df = df[df["PULocationID"].isin(midtown_ids) &
                df["DOLocationID"].isin(midtown_ids)]
        df["date"] = df["tpep_pickup_datetime"].dt.date.astype(str)
        df["hour"] = df["tpep_pickup_datetime"].dt.hour

        # Filter to peak hour & target dates
        df = df[df["hour"] == PEAK_HOUR]
        df = df[df["date"].apply(date_filter_func)]
        for _, row in df.iterrows():
            counts[(row["PULocationID"], row["DOLocationID"])] += 1
    return counts


def snap_zones_to_sumo(zones_gdf, net):
    """Map each zone centroid to nearest SUMO edge.
    Uses sumolib's built-in lon/lat -> XY conversion."""
    mapping = {}
    edges = list(net.getEdges())
    for _, z in zones_gdf.iterrows():
        p = z.geometry.centroid
        px, py = net.convertLonLat2XY(p.x, p.y)
        best_dist = float("inf")
        best_edge = None
        for e in edges:
            shape = e.getShape()
            for i in range(len(shape) - 1):
                x0, y0 = shape[i]
                x1, y1 = shape[i + 1]
                dx, dy = x1 - x0, y1 - y0
                d2 = dx*dx + dy*dy
                if d2 == 0:
                    dist = ((px - x0)**2 + (py - y0)**2)**0.5
                else:
                    t = max(0.0, min(1.0, ((px - x0)*dx + (py - y0)*dy) / d2))
                    cx, cy = x0 + t*dx, y0 + t*dy
                    dist = ((px - cx)**2 + (py - cy)**2)**0.5
                if dist < best_dist:
                    best_dist = dist
                    best_edge = e.getID()
        mapping[z["LocationID"]] = best_edge
    return mapping


def generate_sumo_flow(od_counts, zone_to_edge, scenario_name):
    """Generate SUMO flow XML from OD counts."""
    # Aggregate to edge-level OD
    edge_od = Counter()
    edge_missing_count = 0
    for (pu, do), cnt in od_counts.items():
        from_e = zone_to_edge.get(pu)
        to_e = zone_to_edge.get(do)
        if from_e and to_e and from_e != to_e:
            edge_od[(from_e, to_e)] += cnt
        else:
            edge_missing_count += cnt

    # Scale and convert to hourly flow rate
    total_raw = sum(od_counts.values())
    total_scaled = sum(edge_od.values())
    print(f"  Missing edges: {edge_missing_count}/{total_raw} trips")
    print(f"  Valid edge pairs: {len(edge_od)}")
    print(f"  Raw total trips: {total_raw}, after edge mapping: {total_scaled}")

    # Write SUMO flow XML
    lines = ['<?xml version="1.0" encoding="UTF-8"?>',
             '<routes xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"',
             ' xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/routes_file.xsd">']

    # Define vehicle type
    if "blizzard" in scenario_name:
        lines.append('  <vType id="car" accel="1.0" decel="2.5" sigma="0.5" '
                     'length="5.0" minGap="3.0" maxSpeed="13.89" '
                     'speedFactor="normc(0.5,0.1,0.3,1.0)" '
                     'speedDev="0.1" />')
    else:
        lines.append('  <vType id="car" accel="2.6" decel="4.5" sigma="0.5" '
                     'length="5.0" minGap="2.5" maxSpeed="13.89" '
                     'speedFactor="normc(1.0,0.1,0.5,1.5)" '
                     'speedDev="0.1" />')

    # Scale: hourly flow rate = count * SCALE_FACTOR / SIM_HOURS
    scale = SCALE_FACTOR / SIM_HOURS
    flow_id = 0
    for (from_e, to_e), cnt in edge_od.items():
        vehs_per_hour = max(1, int(cnt * scale))
        lines.append(f'  <flow id="f{flow_id}" from="{from_e}" to="{to_e}" '
                     f'vehsPerHour="{vehs_per_hour}" type="car"/>')
        flow_id += 1

    lines.append('</routes>')
    out_path = PROJ / "config" / f"od_{scenario_name}.flow.xml"
    out_path.write_text("\n".join(lines))
    print(f"  Saved {flow_id} flows to {out_path}")
    return flow_id


# ═══════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("[1] Loading network and zones...")
    net = sumolib.net.readNet(str(PROJ / "config" / "midtown.net.xml"))
    midtown_ids, midtown_gdf = get_midtown_zones()
    print(f"  Midtown zones: {len(midtown_ids)}")

    print("\n[2] Mapping zones to SUMO edges...")
    zone_to_edge = snap_zones_to_sumo(midtown_gdf, net)
    print(f"  Mapped {len(zone_to_edge)} zones")

    # Save mapping
    pd.DataFrame([
        {"LocationID": k, "edge_id": v} for k, v in zone_to_edge.items()
    ]).to_csv(PROJ / "config" / "zone_edge_map.csv", index=False)

    # Load day labels
    labels = pd.read_csv(TLC_OUT / "day_labels.csv")
    normal_dates = set(labels[(labels["is_blizzard"] == 0) & (labels["is_workday"] == 1)]["date"].values)
    bliz_dates = set(labels[labels["is_blizzard"] == 1]["date"].values)

    month_files = [TLC_DATA / f"yellow_tripdata_2022-{m:02d}.parquet" for m in [1, 2, 3]]

    print("\n[3] Counting baseline (normal workday) OD...")
    normal_od = count_od_pairs(month_files, midtown_ids,
                               lambda d: d in normal_dates)
    print(f"  {sum(normal_od.values()):,} trips, {len(normal_od)} OD pairs")

    print("\n[4] Counting blizzard OD...")
    bliz_od = count_od_pairs(month_files, midtown_ids,
                             lambda d: d in bliz_dates)
    print(f"  {sum(bliz_od.values()):,} trips, {len(bliz_od)} OD pairs")

    print("\n[5] Generating SUMO flow files...")
    generate_sumo_flow(normal_od, zone_to_edge, "baseline")
    generate_sumo_flow(bliz_od, zone_to_edge, "blizzard")

    print("\nDone.")


if __name__ == "__main__":
    main()