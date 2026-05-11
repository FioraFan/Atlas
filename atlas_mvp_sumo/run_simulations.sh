#!/bin/bash
# Batch run script: baseline vs blizzard SUMO simulations
# Usage: bash run_simulations.sh

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Create output directory
mkdir -p output

echo "============================================"
echo "Running baseline simulation (normal day)..."
echo "============================================"
sumo -c config/baseline.sumocfg --no-warnings 2>&1 | tail -5
echo "Baseline done. Output in output/baseline_fcd.xml"

echo ""
echo "============================================"
echo "Running blizzard simulation..."
echo "============================================"
sumo -c config/blizzard.sumocfg --no-warnings 2>&1 | tail -5
echo "Blizzard done. Output in output/blizzard_fcd.xml"

echo ""
echo "============================================"
echo "Both simulations complete."
echo "Run 'python process_output.py' to generate comparison report."
echo "============================================"