"""Both models read BANZ_CORE_SUFFIX_INDEX (gap40, release 11): every suffix drafter config a serve path builds in tools/
(banz::spec::SuffixConfig <name>{}, or <name> = S::parse_suffix_cfg(...) for the config handed to the core accept) sets
<name>.child_index from banz::spec::suffix_child_index_from_env(), so the switch acts on DeepSeek and Qwen4 alike. A model without a config
of its own hands the core accept the shared switches (sv::spec_switches(), the first kind of site).  Run: python3 -I tests/test_suffix_index_models.py
"""
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
DECL = re.compile(r"banz::spec::SuffixConfig\s+(\w+)\s*\{\s*\}"
                  r"|([\w.]+)\s*=\s*(?:S|SpecSwitches|::banz::core::serve::SpecSwitches)::parse_suffix_cfg\(")
WANT = "{name}.child_index = banz::spec::suffix_child_index_from_env();"
SHARED = re.compile(r"SpecSwitches spec_switches\(\) \{.*?\n\}", re.S)  # where the shared switches are read
CALL = re.compile(r"spec\.emplace\([^;]*\bsv::spec_switches\([^)]*\)\)")
MODELS = {"banz_dsv41_": "DeepSeek", "banz_qwen4_": "Qwen4"}


def sites() -> list:
    """(file, config name) of every suffix config a non-test tools source builds."""
    out = []
    for f in sorted((ROOT / "tools").glob("banz_*.[ch]pp")):
        text = f.read_text(encoding="utf-8", errors="replace")
        out += [(f, m.group(1) or m.group(2)) for m in DECL.finditer(text)]
    return out


def takes_shared(prefix: str) -> bool:
    """A tools source of the model builds its accept with the shared switches, and those read the index switch."""
    texts = {f.name: f.read_text(encoding="utf-8", errors="replace") for f in (ROOT / "tools").glob("banz_*.[ch]pp")}
    bodies = [m.group(0) for t in texts.values() for m in SHARED.finditer(t)]
    reads = len(bodies) == 1 and WANT.format(name="sw.suffix_cfg") in bodies[0]
    if not reads and len(bodies) == 1 and 'read_spec_switches(' in bodies[0]:
        core_hdr = ROOT / 'engine/include/banz/core/serve/runtime_serve.hpp'
        if core_hdr.exists():
            reads = WANT.format(name='sw.suffix_cfg') in core_hdr.read_text(encoding='utf-8', errors='replace')
    return reads and any(name.startswith(prefix) and CALL.search(t) for name, t in texts.items())


def main() -> int:
    fails, found = [], sites()
    for f, name in found:
        if WANT.format(name=name) not in f.read_text(encoding="utf-8", errors="replace"):
            fails.append(f"{f.name}: SuffixConfig {name} never reads BANZ_CORE_SUFFIX_INDEX ({WANT.format(name=name)})")
    for prefix, model in MODELS.items():
        if not any(f.name.startswith(prefix) for f, _ in found) and not takes_shared(prefix):
            fails.append(f"{model}: no suffix config site found in tools/{prefix}* (the check would prove nothing)")
    for line in fails:
        print(f"FAIL {line}")
    print(f"test_suffix_index_models.py: {len(found)} sites, {len(fails)} failed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
