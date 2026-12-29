#!/usr/bin/env bash
# BANZ_DSV41_PREFIX_STOPS tails at a stop in the vendor TPC simulator (sim_check.sh in a fresh build image; CTest:
# stop_tails_sim_*). run.sh [reset|control]   NUMERICS: folder with the simulator numerics library. OUT: work folder.
exec bash "$(dirname "${BASH_SOURCE[0]}")/../sim_run.sh" stop_tails "$@"
