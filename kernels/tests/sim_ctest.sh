#!/usr/bin/env bash
# The kernel simulator checks (label sim) with every cpu of the box used. A sharded entry counts as many processors as it runs
# cases side by side (PROCESSORS in cmake/sim_kernel_checks.cmake), so ctest -j N means N simulator processes at once:
# a plain "ctest -j6" runs 6 of them, not 48. Run it inside the build image, in the box.
#   sim_ctest.sh <build dir> [ctest arguments]      SIM_PROCS: processors to use (default: the cpus this box may run on)
set -euo pipefail
BUILD="${1:?usage: sim_ctest.sh <build dir> [ctest arguments]}"; shift
cd "$BUILD"
exec ctest -j "${SIM_PROCS:-$(nproc)}" -L sim "$@"
