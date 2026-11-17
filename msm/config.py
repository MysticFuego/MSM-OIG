"""
Island settings, as written in the notebook's ISLANDS cell.

    "Plant": {
        "csv": "Original.csv",            # island mask
        "excel": "Plant.xlsx",            # output file (default: <name>.xlsx)
        "structures": {4: 3, 3: 8, 1: 10},   # count by size, or named (see below)
        "trios": {3: 1, 2: 14, 1: 3},     # your collection, by size: groups of 3 identical monsters
                                          #   (kept side by side) ...
        "individuals": {4: 3, 2: 10, 1: 14},  # ... and every other monster
        "beds": 36,                       # income mode: extras use exactly this many beds
        "catalog": [ {extra}, ... ],      # income mode: optional extras (see Extra)
        "fill": 2,                        # fill mode only: size of the fill squares
        "locked": [ {lock}, ... ],        # pieces pinned to a cell (see Lock)
        "flip_up": False,                 # True if the 'in-game up' arrow points the wrong way
        "back": [4],                      # collection sizes that sit at the back with the extras
                                          #   (default: the 4x4s; [] = every size in front)
    }

Instead of "individuals", "monsters" can give the whole collection by size,
trios included ("monsters": {2: 52}, "trios": {2: 14} = 14 trios + 10 others).

With a catalog the island is in *income mode* (the solver picks extras for the
most income); without one it is in *fill mode* (as many fill squares as fit).

Structures can also be named. Symmetry mirrors shapes (same size), then puts
the same type opposite itself wherever possible:
    "structures": [("Castle", 4, 1), ("Bakery", 3, 2), ("Decoration", 1, 10)]
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

from .grid import parse_cell

SIZES = (1, 2, 3, 4)


@dataclass
class Kind:
    """One type of piece. Pieces of the same kind are interchangeable."""
    name: str
    group: str        # "structure" | "collection" | "extra" | "fill"
    size: int
    count: int = 0    # how many to place (extras/fill: decided by the solver)
    income: float = 0  # extras only (any unit; decimals are kept exactly)
    beds: int = 0
    min: int = 0
    max: int = 0
    back: bool = False  # pulled to the in-game back (structures, and extras by default)


@dataclass
class Lock:
    kind: str
    x: int
    y: int


@dataclass
class Island:
    name: str
    csv: str = "Original.csv"
    structures: dict | list = field(default_factory=dict)
    monsters: dict = field(default_factory=dict)      # whole collection (trios included) ...
    individuals: dict = field(default_factory=dict)   # ... or just the monsters not in a trio
    excel: str | None = None
    beds: int | None = None
    catalog: list = field(default_factory=list)
    fill: int = 2
    locked: list = field(default_factory=list)
    flip_up: bool = False
    trios: dict = field(default_factory=dict)
    back: list | tuple = (4,)  # collection sizes pulled to the back with the extras

    @classmethod
    def from_dict(cls, name: str, d: dict) -> "Island":
        d = dict(d)
        monsters = dict(d.pop("monsters", {}))
        if "beds" in monsters:  # old style: beds inside the monsters dict
            d.setdefault("beds", monsters.pop("beds"))
        unknown = set(d) - {f for f in cls.__dataclass_fields__ if f != "name"}
        if unknown:
            raise ValueError(f"{name}: unknown setting(s) {sorted(unknown)}.")
        return cls(name=name, monsters=monsters, **d)

    @property
    def income_mode(self) -> bool:
        return bool(self.catalog)

    @property
    def excel_path(self) -> str:
        return self.excel or f"{self.name}.xlsx"

    # ------------------------------------------------------------------ #
    def kinds(self, n_open: int) -> list[Kind]:
        """Every piece type on this island, with counts and limits checked."""
        kinds: list[Kind] = []

        if isinstance(self.structures, dict):
            items = [(f"structure {s}x{s}", s, n) for s, n in self.structures.items()]
        else:
            items = [self._structure_item(t) for t in self.structures]
        for name, s, n in items:
            kinds.append(Kind(str(name), "structure", _size(s, name), _count(n, name), back=True))

        if self.monsters and self.individuals:
            raise ValueError(f"{self.name}: give either 'monsters' (every monster, trios included) or"
                             f" 'individuals' (the monsters not in a trio), not both.")
        trios = {_size(s, "trios"): _count(n, "trios") for s, n in self.trios.items()}
        if self.monsters:
            collection = {_size(s, "monsters"): _count(n, "monsters") for s, n in self.monsters.items()}
        else:  # trios + individuals
            collection = {s: 3 * n for s, n in trios.items()}
            for s, n in self.individuals.items():
                s = _size(s, "individuals")
                collection[s] = collection.get(s, 0) + _count(n, "individuals")
        back = {_size(s, "back") for s in self.back}
        for s in sorted(collection, reverse=True):
            kinds.append(Kind(f"collection {s}x{s}", "collection", s, collection[s], back=s in back))

        if self.beds is not None and not self.catalog:
            warnings.warn(f"{self.name}: 'beds' is ignored without a 'catalog' (fill mode).", stacklevel=3)
        if self.catalog:
            for e in self.catalog:
                if not isinstance(e, dict) or "name" not in e or "size" not in e:
                    raise ValueError(f"{self.name}: catalog entry {e!r} needs at least 'name' and 'size'.")
                unknown = set(e) - _EXTRA_KEYS
                if unknown:
                    raise ValueError(f"{self.name}: catalog entry {e['name']!r} has unknown key(s) {sorted(unknown)};"
                                     f" allowed: {sorted(_EXTRA_KEYS)}.")
                name, s = str(e["name"]), _size(e["size"], e["name"])
                lo = _count(e.get("min", 0), name)
                hi = e.get("max")
                hi = n_open // (s * s) if hi is None else _count(hi, name)
                beds = _count(e.get("beds", 1), name)
                if self.beds is not None and beds > 0:
                    hi = min(hi, self.beds // beds)
                if hi < lo:
                    raise ValueError(f"{self.name}: {name} needs min {lo} but at most {hi} fit the limits/beds.")
                kinds.append(Kind(name, "extra", s, income=_number(e.get("income", 0), name),
                                  beds=beds, min=lo, max=hi, back=bool(e.get("back", True))))
        else:
            kinds.append(Kind(f"fill {self.fill}x{self.fill}", "fill", _size(self.fill, "fill")))

        for s, n in trios.items():
            if 3 * n > collection.get(s, 0):
                raise ValueError(f"{self.name}: {n} trios of {s}x{s} need {3 * n} monsters of that size,"
                                 f" but 'monsters' has {collection.get(s, 0)}.")

        names = [k.name for k in kinds]
        dupes = {n for n in names if names.count(n) > 1}
        if dupes:
            raise ValueError(f"{self.name}: duplicate piece names {sorted(dupes)}.")
        return [k for k in kinds if k.count > 0 or k.group in ("extra", "fill")]

    def locks(self, kinds: list[Kind]) -> list[Lock]:
        """
        Locked pieces: {"what": <name>, "at": "N3"} with <name> a structure
        type, an extra's name, or "structure"/"collection" plus "size".
        "at" is the piece's top-left cell, as in the Excel output.
        """
        by_name = {k.name: k for k in kinds}
        out = []
        for d in self.locked:
            if not isinstance(d, dict) or "what" not in d or "at" not in d:
                raise ValueError(f"{self.name}: locked entry {d!r} needs 'what' and 'at',"
                                 f" e.g. {{'what': 'Wubbox', 'at': 'R10'}}.")
            unknown = set(d) - {"what", "at", "size"}
            if unknown:
                raise ValueError(f"{self.name}: locked entry {d!r} has unknown key(s) {sorted(unknown)}.")
            if not isinstance(d["at"], str):
                raise ValueError(f"{self.name}: locked {d['what']!r}: 'at' must be a cell name like 'N3', got {d['at']!r}.")
            what = str(d["what"])
            if what in ("structure", "collection"):
                if "size" not in d:
                    raise ValueError(f"{self.name}: locked {what!r} needs a 'size' (1-4).")
                s = _size(d["size"], f"{self.name}: locked {what}")
                what = f"{what} {s}x{s}"
                if what not in by_name and what.startswith("structure "):
                    # named structures: a size-only lock means the one type of that size
                    named = [k.name for k in kinds if k.group == "structure" and k.size == s]
                    if len(named) == 1:
                        what = named[0]
                    elif named:
                        raise ValueError(f"{self.name}: several {s}x{s} structure types ({', '.join(named)});"
                                         f" lock one by name, e.g. {{'what': {named[0]!r}, 'at': {d['at']!r}}}.")
            if what not in by_name:
                have = sorted(k.name for k in kinds if k.group in ("structure", "extra")) + \
                    sorted({f"collection size {k.size}" for k in kinds if k.group == "collection"})
                size = f" size {d['size']}" if "size" in d else ""
                raise ValueError(f"{self.name}: locked piece {d['what']!r}{size} is not on this island."
                                 f" Pieces here: {', '.join(have)}.")
            if by_name[what].group == "fill":
                raise ValueError(f"{self.name}: fill squares can't be locked (the solver puts them wherever"
                                 f" room is left); lock a structure, an extra or a collection monster instead.")
            if "size" in d and _size(d["size"], f"{self.name}: locked {what}") != by_name[what].size:
                raise ValueError(f"{self.name}: locked {what} is {by_name[what].size}x{by_name[what].size}, not size {d['size']}.")
            x, y = parse_cell(d["at"])
            out.append(Lock(what, x, y))
        return out

    def _structure_item(self, t):
        """("Castle", 4, 1), ("Castle", 4) or {"name": ..., "size": ..., "count": ...}."""
        if isinstance(t, dict):
            if "name" not in t or "size" not in t:
                raise ValueError(f"{self.name}: structure {t!r} needs 'name' and 'size'.")
            unknown = set(t) - {"name", "size", "count"}
            if unknown:
                raise ValueError(f"{self.name}: structure {t['name']!r} has unknown key(s) {sorted(unknown)};"
                                 f" allowed: count, name, size.")
            return t["name"], t["size"], t.get("count", 1)
        t = tuple(t)
        if len(t) == 2:
            return t[0], t[1], 1
        if len(t) != 3:
            raise ValueError(f"{self.name}: structure {t!r} should be (name, size) or (name, size, count).")
        return t


_EXTRA_KEYS = {"name", "size", "income", "beds", "min", "max", "back"}


def _number(x, label):
    try:
        x = float(x)
    except (TypeError, ValueError):
        raise ValueError(f"{label}: income must be a number, got {x!r}.") from None
    return int(x) if x.is_integer() else x


def _whole(x):
    """x as an int if it is a whole number (2, 2.0 or "2"; not 2.5, None or True), else None."""
    if isinstance(x, bool):
        return None
    if isinstance(x, str):
        return int(x) if x.strip().isdigit() else None
    try:
        n = int(x)
    except (TypeError, ValueError):
        return None
    return n if n == x else None


def _size(s, label) -> int:
    n = _whole(s)
    if n not in SIZES:
        raise ValueError(f"{label}: size must be 1-4, got {s!r}.")
    return n


def _count(n, label) -> int:
    c = _whole(n)
    if c is None or c < 0:
        raise ValueError(f"{label}: counts must be whole numbers >= 0, got {n!r}.")
    return c
