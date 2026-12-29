"""A form of a method of kind "list" as the text of a launch list (core/player/skeleton.hpp).

The method's part "list" says: units (what the work falls into), buffers (name, bytes, card or chip, filling) and phases of
steps, each step a launch with {expressions} in it. This file lays the launches out unit after unit, a step with a lead so
many units earlier, and names every wait itself: a launch waits for each earlier one that wrote what it reads or still uses
what it writes. So a method file never speaks of waits, and more banks mean more launches in flight by themselves. It also
follows who wrote each byte last: a unit that would read what another unit left there breaks a rule.
"""
import itertools
import re

BYTES = {"bf16": 2, "fp8": 1, "fp32": 4, "i32": 4, "u32": 4, "u16": 2, "u8": 1, "i8": 1}
VECTOR_SLOTS, MATRIX_SLOTS, CHIP = 16, 8, (48 << 20) - 8192
SAFE = {"__builtins__": {}, "min": min, "max": max, "sum": sum, "len": len, "range": range}


class Broken(ValueError):
    """The form breaks a rule; the message says which."""


def ordered_units(rows: list, order: str, most: int) -> list:
    """The work's units: one a group of rows, in this order, a group of more than `most` rows in parts.
    i, n: the unit's and the group's place, group: its number, rank: its place by size, part: its part, rows, first: rows before it."""
    groups = list(enumerate(rows))
    rank = {g: r for r, (g, _) in enumerate(sorted(groups, key=lambda g: -g[1]))}
    if order != "given":
        groups.sort(key=lambda g: g[1], reverse=order == "large")
    units, first = [], 0
    for n, (group, count) in enumerate(groups):
        for part, at in enumerate(range(0, count, most)):
            here = min(most, count - at)
            units.append({"i": len(units), "n": n, "group": group, "rank": rank[group], "part": part, "rows": here, "first": first})
            first += here
    return units


def value(text, names: dict):
    return eval(text, SAFE, names) if isinstance(text, str) else text  # our own method files only  # noqa: S307


def filled(text: str, names: dict) -> str:
    return re.sub(r"\{([^{}]+)\}", lambda m: str(value(m[1], names)), text)


class Launch:
    """One line, the memory it reads and writes, and whom it works for: (group, part), part None for a whole group, None for all."""

    def __init__(self, line: str, written: dict, unit=None):
        self.line, self.matrix, self.unit = line, line.startswith("matrix "), unit
        self.reads, self.writes = self.product() if self.matrix else self.kernel(written)

    @staticmethod
    def span(place: str, size: int) -> tuple:
        name, _, off = place.partition("+")
        return name, int(off or 0), int(off or 0) + size

    def product(self) -> tuple:
        _, shape, kind, out, a, b, c = self.line.split()
        m, k, n, batch = ([int(x) for x in shape.split("x")] + [1])[:4]
        size = BYTES[kind.removesuffix("t")]
        return [self.span(a, m * k * batch * size), self.span(b, k * n * batch * size)], [self.span(c, m * n * batch * BYTES[out])]

    def kernel(self, written: dict) -> tuple:
        words = self.line.split()
        reads, writes = [], []
        for name, tensor in (w.split("=", 1) for w in words[6:]):
            if tensor.count(":") != 2:
                continue
            place, kind, dims = tensor.split(":")
            size = BYTES[kind]
            for d in dims.split("x"):
                size *= int(d)
            reads.append(self.span(place, size))
            if name in written[words[1]]:
                writes.append(self.span(place, size))
        return reads, writes

    def after(self, other: "Launch") -> bool:
        """Whether it must wait for the other one; two products keep their order by themselves."""
        def meet(xs, ys):
            return any(x[0] == y[0] and x[1] < y[2] and y[1] < x[2] for x in xs for y in ys)
        return not (self.matrix and other.matrix) and (meet(self.reads, other.writes) or meet(self.writes, other.reads))


class Memory:
    """Who wrote each byte last, in the order of the list."""

    def __init__(self, launches: list):
        self.made = {w[0] for launch in launches for w in launch.writes}
        self.pieces = {name: [] for name in self.made}  # (from, to, unit), apart from each other

    def write(self, span: tuple, unit) -> None:
        name, at, end = span
        cut = [(x, y, u) for a, b, u in self.pieces[name] for x, y in ((a, min(b, at)), (max(a, end), b)) if x < y]
        self.pieces[name] = [*cut, (at, end, unit)]

    def fault(self, span: tuple, unit) -> str:
        """What is wrong with a read; memory no launch writes holds what it was filled with."""
        name, at, end = span
        if name not in self.made:
            return ""
        found = [(min(b, end) - max(a, at), u) for a, b, u in self.pieces[name] if a < end and at < b]
        if sum(size for size, _ in found) < end - at:
            return f"a read of {name} before its write"
        other = any(None not in (unit, u) and (u[0] != unit[0] or u[1] not in (None, unit[1])) for _, u in found)
        return f"a read of {name} after another unit wrote there" if other else ""


def check_reads(launches: list) -> None:
    """Broken when a launch would read what is not there yet or not its own any more."""
    memory = Memory(launches)
    for launch in launches:
        why = next(filter(None, (memory.fault(r, launch.unit) for r in launch.reads if r not in launch.writes)), "")
        if why:
            raise Broken(why)
        for span in launch.writes:
            memory.write(span, launch.unit)


def with_waits(launches: list) -> list:
    """The lines with their own signal and the fewest slots that cover every launch they have to wait for."""
    ended, lines, turns = {}, [], {True: itertools.cycle(range(MATRIX_SLOTS)), False: itertools.cycle(range(VECTOR_SLOTS))}
    slots = []
    for i, launch in enumerate(launches):
        done, waits = set(), []
        for j in range(i - 1, -1, -1):
            if j not in done and launch.after(launches[j]):
                waits.append(slots[j])
                done |= ended[slots[j]]
        slot = f"{'m' if launch.matrix else ''}{next(turns[launch.matrix])}"
        slots.append(slot)
        ended[slot] = ended.get(slot, set()) | done | {i}
        lines.append(f"{launch.line} @{slot}{'<' + ','.join(dict.fromkeys(waits)) if waits else ''}")
    return lines


def with_more(names: dict, more: dict) -> dict:
    """The names and those of `more`, each worked out from the ones before it."""
    out = dict(names)
    for name, what in more.items():
        out[name] = value(what, out)
    return out


def laid_out(plan: dict, steps: list, units: list, names: dict) -> list:
    """The lines of one phase and whom each is for: at each turn every step for the unit its lead points at."""
    each = [s for s in steps if not s.get("once") and value(s.get("when", "True"), names)]
    whole = with_more(names, plan.get("whole", {}))
    once = [(filled(s["line"], whole), None) for s in steps if s.get("once") and value(s.get("when", "True"), names)]
    leads = [value(s.get("lead", 0), names) for s in each]
    out = []
    for turn in range(-max(leads, default=0), len(units)):
        for step, lead in zip(each, leads):
            if 0 <= turn + lead < len(units):
                here = with_more({**names, **units[turn + lead]}, plan.get("unit", {}))
                if value(step.get("of", "True"), here):
                    out.append((filled(step["line"], here), (here["n"], None if step.get("serves") == "group" else here["part"])))
    return once + out


def text(method, form: dict) -> str:
    """The whole list; Broken when the chip memory does not hold it or a read finds the wrong thing."""
    plan = method.conf["list"]
    names = {**method.facts, **{n: c["values"][0] for n, c in method.choices.items()}, **form}
    units = ordered_units(names["rows"], names.get("order", "given"), names.get("rows_most", 1 << 30))
    names |= {"units": units, "all_rows": sum(names["rows"]), "widest": max(u["rows"] for u in units), "groups": len(names["rows"])}
    names = with_more(names, plan.get("let", {}))
    buffers, chip = [], 0
    for name, size, level, *filling in plan["buffers"]:
        room, where = int(value(size, names)), filled(level, names)
        if room:
            buffers.append(f"buffer {name} {room} {where} {' '.join(filling)}".rstrip())
            chip += (room + 4095) // 4096 * 4096 if where == "chip" else 0
    if chip > CHIP:
        raise Broken("the banks fit on chip")
    written = {k.removeprefix("writes."): v.split(",") for k, v in method.conf["job"].items() if k.startswith("writes.")}
    lines = [ln for phase in plan["phases"] if value(phase.get("when", "True"), names) for ln in laid_out(plan, phase["steps"], units, names)]
    launches = [Launch(ln, written, unit) for ln, unit in lines]
    check_reads(launches)
    return "\n".join(["skeleton 1", *buffers, *with_waits(launches)]) + "\n"
