#!/usr/bin/env bash
# BANZ_DSV41_SINK_LEAN in the vendor TPC simulator (sim_check.sh in a fresh build image; CTest: sink_lean_holes_sim_*).
# run.sh [lean|control]   NUMERICS: folder with the simulator numerics library. OUT: work folder. CORES, JOBS.
exec bash "$(dirname "${BASH_SOURCE[0]}")/../sim_run.sh" sink_lean_holes "$@"
