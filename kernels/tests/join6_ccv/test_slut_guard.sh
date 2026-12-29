#!/usr/bin/env bash
# The guard of slut_guard.sh on planted sources, in a fresh folder below the current one (the build entry of sim_check.sh
# runs it before it trusts the guard): a use in code is refused, a name in a line comment is not.
set -euo pipefail
. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/slut_guard.sh"
D="$(mktemp -d ./slut_guard.XXXXXX)"
BAD=0
expect() {  # <refused|passed> <source text>
  local got=passed
  printf '%s\n' "$2" > "$D/planted.c"
  slut_free "$D/planted.c" > /dev/null || got=refused
  [ "$got" = "$1" ] || { echo "GUARD wrong: $got, want $1: $2"; BAD=1; }
}
expect passed  'int a;  // the order the SLUT_LU unpack gives the weights'
expect passed  '// SLUT_LU'
expect refused '#if SLUT_LU'
expect refused 'int a = SLUT_LU;  // a flag in code'
expect refused '#ifdef SLUT_CC_VEC  // SLUT_CC_VEC'
expect refused '/* // */ int a = SLUT_LU;'
expect refused 'const char* a = "//"; int b = SLUT_LU;'
expect refused '/* SLUT_LU, a block comment is not looked through */'
if slut_free "$D/no_such_file.c" > /dev/null 2>&1; then echo "GUARD wrong: a missing file passed"; BAD=1; fi
rm -r "$D"
[ "$BAD" -eq 0 ] && echo "GUARD join6_ccv: 9 of 9 planted sources judged right"
