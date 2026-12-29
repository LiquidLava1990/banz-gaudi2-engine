#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# CPU only build of the ARC dispatch VM (banz_arc_vm.c) with the real ARC cross compiler. Opens no card, patches no
# firmware. Proves that the object can go into the firmware's code cave: no undefined symbol (no libc, no libgcc),
# only relocations a fixed address link resolves, none of the instructions the firmware builds forbid, fits the cave.
#   BANZ_ARC_TC        folder of arc-elf32-gcc (default: the toolchain of the fw_v12b build)
#   BANZ_ARC_VM_BUILD  keeps the outputs there (default: a scratch folder, removed at the end)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TC="${BANZ_ARC_TC:-/opt/banz-work}"
CC="$TC/arc-elf32-gcc"
CFLAGS=(-mcpu=archs -mlittle-endian -mno-ll64 -fno-delayed-branch -fno-branch-count-reg -mno-sdata
        -O2 -std=c11 -ffreestanding -nostdlib -Wall -Wextra -Wpedantic -Werror)
CAVE_VA=0x40006000
CAVE_MAX=4096
RELOCS_OK='^R_ARC_(32|32_ME|S13_PCREL|S21H_PCREL|S21W_PCREL|S25H_PCREL|S25W_PCREL)$'
OPS_BAD='^(ldd|std|enter_s|leave_s|lp|lpne|mpy[a-z_0-9]*|mac[a-z_0-9]*|vadd2|vsub2)(\.|$)'  # as arc_fw/fw_v17

if [ ! -x "$CC" ]; then
    echo "[ERROR] no ARC compiler at $CC: set BANZ_ARC_TC" >&2
    exit 2
fi
if [ -n "${BANZ_ARC_VM_BUILD:-}" ]; then
    BUILD="$BANZ_ARC_VM_BUILD"
    mkdir -p "$BUILD"
else
    BUILD="$(mktemp -d)"
    trap 'rm -rf "$BUILD"' EXIT
fi

# check_object OBJ: prints what is wrong with it and returns 1, or returns 0.
check_object() {
    local undef relocs ops bad=0
    undef="$("$TC/arc-elf32-nm" -u "$1")"
    relocs="$("$TC/arc-elf32-readelf" -rW "$1")"
    ops="$("$TC/arc-elf32-objdump" -d -M cpu=archs "$1")"
    relocs="$(awk '$3 ~ /^R_ARC_/ {print $3}' <<<"$relocs" | sort -u | { grep -vE "$RELOCS_OK" || true; })"
    ops="$(awk -F'\t' 'NF >= 3 {print $3}' <<<"$ops" | sort -u | { grep -E "$OPS_BAD" || true; })"
    if [ -n "$undef" ]; then echo "undefined symbols:" $undef; bad=1; fi
    if [ -n "$relocs" ]; then echo "unsupported relocations:" $relocs; bad=1; fi
    if [ -n "$ops" ]; then echo "forbidden instructions:" $ops; bad=1; fi
    return "$bad"
}

"$CC" -dumpfullversion | sed 's/^/arc-elf32-gcc /'
echo "flags: ${CFLAGS[*]}"
"$CC" "${CFLAGS[@]}" -ffunction-sections -fdata-sections -c "$HERE/banz_arc_vm.c" -o "$BUILD/banz_arc_vm.o"
"$TC/arc-elf32-size" "$BUILD/banz_arc_vm.o"
if ! why="$(check_object "$BUILD/banz_arc_vm.o")"; then
    echo "[ERROR] banz_arc_vm.o: $why" >&2
    exit 1
fi

# The link at the cave's address leaves no relocation open and shows the bytes the cave has to hold.
cat > "$BUILD/cave.ld" <<LD_EOF
ENTRY(banz_arc_vm_run)
SECTIONS {
  . = ${CAVE_VA};
  .text : {
    KEEP(*(.text.banz_arc_vm_run))
    *(.text .text.*)
  }
  .rodata : { *(.rodata .rodata.*) }
  .data : { *(.data .data.*) }
  .bss (NOLOAD) : { *(.bss .bss.* COMMON) }
}
LD_EOF
"$TC/arc-elf32-ld" -EL -T "$BUILD/cave.ld" "$BUILD/banz_arc_vm.o" -o "$BUILD/banz_arc_vm.elf"
if ! elf_why="$(check_object "$BUILD/banz_arc_vm.elf")"; then
    echo "[ERROR] linked banz_arc_vm.elf: $elf_why" >&2
    exit 1
fi
entry_va="$("$TC/arc-elf32-nm" "$BUILD/banz_arc_vm.elf" | awk '$3 == "banz_arc_vm_run" {print "0x"$1}')"
if [ "$entry_va" != "$CAVE_VA" ]; then
    echo "[ERROR] entry banz_arc_vm_run at ${entry_va:-missing}, expected $CAVE_VA" >&2
    exit 1
fi
bss_sz="$("$TC/arc-elf32-size" "$BUILD/banz_arc_vm.elf" | awk 'NR==2 {print $3}')"
left="$("$TC/arc-elf32-readelf" -rW "$BUILD/banz_arc_vm.elf" | grep -c 'R_ARC_' || true)"
"$TC/arc-elf32-objcopy" -O binary "$BUILD/banz_arc_vm.elf" "$BUILD/banz_arc_vm.bin"
bytes="$(stat -c%s "$BUILD/banz_arc_vm.bin")"
if [ "$left" -ne 0 ] || [ "${bss_sz:-1}" -ne 0 ] || [ "$bytes" -eq 0 ] || [ "$bytes" -gt "$CAVE_MAX" ]; then
    echo "[ERROR] linked VM: $left relocs, bss=$bss_sz, $bytes B for cave of $CAVE_MAX B" >&2
    exit 1
fi

# Planted faults: each of these objects has to be refused, for its own reason.
plant() {
    printf '%s\n' "$2" > "$BUILD/planted.c"
    "$CC" "${CFLAGS[@]}" "${@:4}" -c "$BUILD/planted.c" -o "$BUILD/planted.o"
    if why="$(check_object "$BUILD/planted.o")" || ! grep -q "$3" <<<"$why"; then
        echo "[ERROR] planted fault not caught: $1 (${why:-nothing found})" >&2
        exit 1
    fi
}
plant "libc call" 'void *memset(void *, int, __SIZE_TYPE__); void f(char *p); void f(char *p) { memset(p, 0, 4096); }' 'undefined symbols: U memset'
plant "multiply" 'unsigned f(unsigned a, unsigned b); unsigned f(unsigned a, unsigned b) { return a * b; }' 'forbidden instructions: mpy'
plant "position independent data" 'int g; int f(void); int f(void) { return g; }' 'unsupported relocations: R_ARC_' -fPIC

echo "BANZ_ARC_VM_BUILD PASS cave_bytes=$bytes/$CAVE_MAX undefined=0 unsupported_relocs=0 forbidden_ops=0 planted=3/3"
