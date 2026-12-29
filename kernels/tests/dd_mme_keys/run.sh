#!/usr/bin/env bash
# BANZ_DSV41_DD_MME_ATTN key proof in the vendor TPC simulator (sim_check.sh in a fresh build image; CTest:
# dd_mme_keys_sim_*). run.sh [bf16|fp4|control]   NUMERICS: folder with the simulator numerics library. OUT: work
# folder. CORES, JOBS.
exec bash "$(dirname "${BASH_SOURCE[0]}")/../sim_run.sh" dd_mme_keys "$@"
