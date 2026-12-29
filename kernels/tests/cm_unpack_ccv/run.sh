#!/usr/bin/env bash
# BANZ_DSV41_CM_UNPACK_CCV in the vendor TPC simulator (sim_check.sh in a fresh build image; CTest: cm_unpack_ccv_sim_*).
# run.sh [ccv|control]   NUMERICS: folder with the simulator numerics library. OUT: work folder. CORES, JOBS.
exec bash "$(dirname "${BASH_SOURCE[0]}")/../sim_run.sh" cm_unpack_ccv "$@"
