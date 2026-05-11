#!/usr/bin/env python3
"""Generate demand with time-varying flow rates to cover full MFD range."""
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
XML_DIR = os.path.join(SCRIPT_DIR, "xml")

OD_PAIRS = [
    ("B3C3", "C3D3"),
    ("D1D2", "A1A2"),
    ("A0B0", "C0D0"),
    ("A0B0", "C2C3"),
    ("D3D2", "A1A2"),
    ("B3C3", "C0D0"),
    ("D1D2", "C3D3"),
    ("A0B0", "A1A2"),
]

# Time-varying demand: (begin, end, vehsPerHour per flow)
PHASES = [
    (0, 1800, 200),         # free-flow (0.5h — minimal to reduce overlap)
    (1800, 5400, 800),      # near capacity (1h)
    (5400, 9000, 1800),     # over capacity (1h)
    (9000, 14400, 2800),    # heavy congestion (1.5h)
    (14400, 18000, 3200),   # extreme congestion (1h)
    (18000, 21600, 1200),   # recovery (1h)
]

lines = ['<?xml version="1.0" encoding="UTF-8"?>', '<routes>']
lines.append('    <vType id="DEFAULT_VEHTYPE" accel="2.6" decel="4.5" sigma="0.5" length="5" minGap="2.5" maxSpeed="13.89" />')
lines.append('    <vType id="blizzard_car" accel="1.0" decel="2.5" sigma="1.0" length="5" minGap="5.0" maxSpeed="6.94" />')

for i, (fr, to) in enumerate(OD_PAIRS):
    for begin, end, vph in PHASES:
        lines.append(f'    <flow id="flow_{i}_{begin}" from="{fr}" to="{to}" '
                     f'begin="{begin}" end="{end}" vehsPerHour="{vph}" '
                     f'departSpeed="random" departLane="random"/>')

lines.append('</routes>')

os.makedirs(XML_DIR, exist_ok=True)
output_path = os.path.join(XML_DIR, "demand_template.rou.xml")
with open(output_path, "w") as f:
    f.write("\n".join(lines) + "\n")

print(f"Generated {output_path}")
print(f"  {len(OD_PAIRS)} OD × {len(PHASES)} phases = {len(OD_PAIRS) * len(PHASES)} flows")
for b, e, v in PHASES:
    print(f"    {b//3600}h-{e//3600}h: {v} veh/h per OD → {v*len(OD_PAIRS)} total")