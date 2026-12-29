#!/usr/bin/env bash
# The HTTP server starts this as its runner. The runner's prints go to the server and to $MG_LOG, where go_mg1.sh reads its switches.
exec /r/runner/banz_decoder_serve "$@" 2> >(tee -a "${MG_LOG:?}" >&2)
