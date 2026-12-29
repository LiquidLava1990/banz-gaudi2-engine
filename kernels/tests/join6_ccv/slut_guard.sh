# Sourced by sim_check.sh and test_slut_guard.sh: does a SLUT_ flag reach a kernel source? Only code counts: a // comment
# is cut off first. A line that also holds a quote or a block comment mark is judged whole, so a doubt is a refusal.
slut_free() {  # <source>...: 0 when no code line holds a SLUT_ name, else 1 (or a file is not there) and the lines
  local f code bad=0
  for f in "$@"; do
    code="$(sed -E '\,["'\'']|/\*|\*/,!s,//.*$,,' "$f")" || return 1
    if grep -n "SLUT_" <<< "$code" | sed "s|^|${f##*/}:|"; then bad=1; fi
  done
  return "$bad"
}
