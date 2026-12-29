"""tensor_stores.py <kernel .c or .h> ...: the tensor parameters each function writes, by position: direct st_tnsr*
stores (second argument) plus, to a fixpoint, tensors passed to a callee at a position the callee writes. Prints every
function with tensor parameters; `main` is the kernel's answer for kernel_writes.json. Preprocessor branches are all read
(a store under any #if counts as a write: never fewer writes than the ELF has)."""
import re
import sys

FUNC = re.compile(r"^(?:static\s+)?(?:inline\s+)?(?:__attribute__\S*\s+)?(?:const\s+)?\w+\s+(\w+)\s*\(([^)]*)\)\s*\{", re.M)
CALL = re.compile(r"\b(\w+)\s*\(")


def matching(text: str, start: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    for i in range(start, len(text)):
        depth += (text[i] == open_ch) - (text[i] == close_ch)
        if depth == 0:
            return i
    return len(text) - 1


def split_args(s: str) -> list:
    out, depth, cur = [], 0, ""
    for ch in s:
        depth += (ch in "({[") - (ch in ")}]")
        if ch == "," and depth == 0:
            out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    return out + ([cur.strip()] if cur.strip() else [])


def calls(src: str) -> list:
    """(callee, [args]) for every call in a body."""
    found = []
    for m in CALL.finditer(src):
        open_at = m.end() - 1
        close_at = matching(src, open_at, "(", ")")
        found.append((m.group(1), split_args(src[open_at + 1:close_at])))
    return found


def main(paths: list) -> int:
    text = "\n".join(open(p, encoding="utf-8", errors="replace").read() for p in paths)
    funcs = {}
    for m in FUNC.finditer(text):
        params = [p.strip().split()[-1] if p.strip().startswith("tensor") else None for p in m.group(2).split(",")]
        start = m.end() - 1
        funcs.setdefault(m.group(1), (params, text[start:matching(text, start, "{", "}") + 1]))
    writes = {name: set() for name in funcs}
    for name, (params, src) in funcs.items():
        for callee, args in calls(src):
            if callee.startswith(("st_tnsr", "v_")) and "st_tnsr" in callee and len(args) > 1 and args[1] in params:
                writes[name].add(params.index(args[1]))
    changed = True
    while changed:
        changed = False
        for name, (params, src) in funcs.items():
            for callee, args in calls(src):
                for pos in writes.get(callee, ()):
                    if pos < len(args) and args[pos] in params and params.index(args[pos]) not in writes[name]:
                        writes[name].add(params.index(args[pos]))
                        changed = True
    for name, (params, _) in funcs.items():
        if any(params):
            print(f"{name}: tensors {[p for p in params if p]}; writes args {sorted(writes[name])}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
