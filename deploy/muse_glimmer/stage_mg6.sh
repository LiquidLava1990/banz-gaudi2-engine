#!/usr/bin/env bash
# stage_mg6.sh <build folder> <out folder>: release mg6 = release mg5 with this tree's engine and runner, its two new switches, and this folder's go and back scripts.
# Nothing is built, nothing started; what go_mg6.sh asks for stands at its head. STAGE.txt names every file that is not mg5's. Read only, with sums; cp -a may move it.
# The build folder must be up to date with the committed tree (BUILT_FROM in it names the commit).
set -euo pipefail
S="$(cd "$(dirname "$0")" && pwd)"; C="/opt/banz-work"; B="${1:?build folder}"; O="${2:?out folder}"
OLD="$C/musefive/release/mg5-20261226"
against() {  # each file that is not mg5's, with what became of it
  local f; { ( cd "$OLD" && find . -type f ); ( cd "$O" && find . -type f ); } | LC_ALL=C sort -u | grep -vE '/(STAGE.txt|SHA256SUMS)$' | while read -r f; do
    if [[ ! -e "$O/$f" ]]; then echo "  gone:  ${f#./}"; elif [[ ! -e "$OLD/$f" ]]; then echo "  new:   ${f#./}"; else cmp -s "$OLD/$f" "$O/$f" || echo "  other: ${f#./}"; fi
  done
}
no() { echo "refuse: $*" >&2; exit 1; }
[[ ! -e "$O" ]] || no "$O exists"
[[ -z "$(git -C "$S" status --porcelain)" ]] || no "uncommitted changes"
H="$(cat "$B/BUILT_FROM")"; git -C "$S" diff --quiet "$H" HEAD -- engine tools cmake CMakeLists.txt kernels || no "the build is of $H, whose code is not this one's"
( cd "$OLD" && sha256sum --quiet -c SHA256SUMS ) || no "the sums of $OLD differ"
mkdir -p "$O"; cp -r "$OLD/." "$O/"; chmod -R u+w "$O"
rm "$O"/{go_mg5.sh,back_mg5.sh,mg5.json,STAGE.txt,SHA256SUMS}
for f in "$O"/runner/*; do cp "$B/$(basename "$f")" "$f"; done
cp "$S/"{go_mg6.sh,back_mg6.sh,mg_lib.sh,mg6.json} "$O/"; cp "$S/"{mg_plan.py,mg_prove.py,wire.py,mg_runner.sh} "$O/tools/"
printf "BANZ_CORE_DECODER_WHOLE_WAVES=1\nBANZ_CORE_DRAFTER_SEAT_SIZES=1\n" >> "$O/mg.env"
{ echo "release mg6-20261226: Muse-Glimmer, one copy a card, cards 5, 6 and 7: mg5-20261226 with fewer step sizes beside a long prompt, shorter blocks without drafts, draft calls at 3, 6 and 12 chats, and two draft faults cured"
  echo "engine and runner: musesix ${H:0:12}; go_mg6.sh asks for session mb7 PASS and core_decoder_together_price"
  echo "go, back, plan: musesix $(git -C "$S" rev-parse --short=12 HEAD), deploy/muse_glimmer"
  echo "against mg5-20261226, file by file (all others are byte for byte mg5's):"
  against
  echo "mg5's own notes:"; sed 's/^/  /' "$OLD/STAGE.txt"; } > "$O/STAGE.txt"
chmod a+x "$O/"*.sh "$O/tools/mg_runner.sh" "$O/tools/wire.py"
( cd "$O" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS && sha256sum --quiet -c SHA256SUMS )
chmod -R a-w "$O"; echo "STAGE mg6: $O, $(wc -l < "$O/SHA256SUMS") files"; sed -n '/^against/,/^mg5/p' "$O/STAGE.txt" | grep -E "^  (other|gone|new): "
