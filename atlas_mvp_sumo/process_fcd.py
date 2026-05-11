#!/usr/bin/env python3
"""
Process SUMO FCD output to generate K-Q scatter data for MFD analysis.
15-minute windows -> (K, Q) pairs.
Usage: python process_fcd.py
"""

import xml.etree.ElementTree as ET
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
XML_DIR = os.path.join(SCRIPT_DIR, "xml")
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "output")

WINDOW_S = 300       # 5 minutes
FCD_PERIOD_S = 60    # FCD sampling interval
SIM_END_S = 21600    # 6 hours


def get_total_lane_length(net_path):
    """Sum lengths of non-internal lanes (lane id not starting with ':')."""
    tree = ET.parse(net_path)
    root = tree.getroot()
    total = 0.0
    for lane in root.iter("lane"):
        lid = lane.get("id", "")
        if not lid.startswith(":"):
            total += float(lane.get("length", 0))
    return total  # meters


def process_fcd(fcd_path, total_lane_length_m):
    """Parse FCD XML and return list of (time_bin_start, K, Q)."""
    lane_length_km = total_lane_length_m / 1000.0

    # Accumulators per window
    window_veh_counts = {}     # window_start -> [list of vehicle counts per timestep]
    window_total_speed = {}    # window_start -> sum of all vehicle speeds (m/s)

    for event, elem in ET.iterparse(fcd_path, events=("start", "end")):
        if event == "start" and elem.tag == "timestep":
            t = float(elem.get("time", 0))
            win = int(t // WINDOW_S) * WINDOW_S

            vehicles = list(elem.findall("vehicle"))
            n = len(vehicles)
            speed_sum = sum(float(v.get("speed", 0)) for v in vehicles)

            if win not in window_veh_counts:
                window_veh_counts[win] = []
                window_total_speed[win] = 0.0

            window_veh_counts[win].append(n)
            window_total_speed[win] += speed_sum

            elem.clear()  # free memory

        elif event == "end" and elem.tag == "timestep":
            elem.clear()

    # Compute K, Q for each window
    results = []
    for win in sorted(window_veh_counts.keys()):
        counts = window_veh_counts[win]
        n_avg = sum(counts) / len(counts)  # average vehicle count
        sum_speeds = window_total_speed[win]  # sum of all speeds across all timesteps

        # K = avg vehicle count / total lane length (veh/km/lane)
        K = n_avg / lane_length_km

        # Q = total_distance / total_lane_length / window_duration * 3600
        # total_distance = sum_speeds * FCD_PERIOD_S (meters)
        total_distance_m = sum_speeds * FCD_PERIOD_S
        Q = (total_distance_m / 1000.0) / lane_length_km / WINDOW_S * 3600.0

        results.append((win, K, Q))

    return results


def main():
    net_path = os.path.join(XML_DIR, "grid.net.xml")
    if not os.path.exists(net_path):
        print(f"ERROR: {net_path} not found")
        sys.exit(1)

    total_lane_m = get_total_lane_length(net_path)
    print(f"Total lane length (non-internal): {total_lane_m:.1f} m")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    for scenario in ("baseline", "blizzard"):
        fcd_path = os.path.join(OUTPUT_DIR, f"{scenario}_fcd.xml")
        if not os.path.exists(fcd_path):
            print(f"WARNING: {fcd_path} not found, skipping.")
            continue

        print(f"Processing {scenario} FCD...")
        results = process_fcd(fcd_path, total_lane_m)

        csv_path = os.path.join(OUTPUT_DIR, f"{scenario}_kq.csv")
        with open(csv_path, "w") as f:
            f.write("time_bin_start,K,Q\n")
            for win, K, Q in results:
                f.write(f"{win},{K:.4f},{Q:.4f}\n")

        print(f"  -> {csv_path} ({len(results)} windows)")

    print("Done.")


if __name__ == "__main__":
    main()
