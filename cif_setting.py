"""Read CIF files without silent wrong readings of the space group setting or the elements.

Standard library, numpy and ASE only. This file is the same in atoms-kit and mlip-kit.

`read_cif(path, index)` does what `ase.io.cif.read_cif` does, with three additions:

1. A data block that lists its symmetry operations is read exactly as ASE reads it.
2. A block without that list is read with the setting the file states: `:1` or `:2`, `:H` or
   `:R` after the symbol, the items for setting, IT coordinate system code and Hall symbol,
   or a symbol that names a cell choice. ASE takes the number before the symbol and the
   first setting of it, which is the wrong origin for 24 space groups and the wrong axes for
   the rhombohedral ones. When the file does not say which setting applies and the group has
   more than one, when the symbol names an axis setting that ASE would replace by the
   standard one, or when the cell of a monoclinic group has another unique axis than b, the
   file is refused with `CifRefused`. An operation item that holds only '?' or '.' is no list. A stated cell choice of a monoclinic
   group is read when ASE has it (the item for setting, `:1` `:2` `:b1` `:b2` on the symbol, code `b1` `b2`),
   else refused; a plain code `b` names the unique axis only. A file whose only symmetry statement is a Hall symbol is refused when the symbol cannot be
   read or matches no setting of ASE. When the file states `_cell_formula_units_Z`
   and a formula sum, the atom count per element has to agree with them.
3. An element symbol written in capitals (`SI`), which ASE reads as its first letter (S),
   is refused. A label that is only an atom name (`OW`, `CA1` next to `Si1`) is not,
   unless a formula sum names other elements than the labels read as. A file with
   only labels that can mean two elements (`HO1`: H or Ho) is read when its formula sum names the
   elements that ASE reads, else refused.
"""
from __future__ import annotations

import re
from functools import lru_cache

import numpy as np

SYMOP_TAG = "_space_group_symop_operation_xyz"
R_GROUPS = frozenset({146, 148, 155, 160, 161, 166, 167})
MONO_GROUPS = range(3, 16)
ORTHO_GROUPS = range(16, 75)
MONO_NO_CELL_CHOICE = frozenset({3, 4, 6, 10, 11})     # primitive cells: b1, b2 and b3 are one setting
MAX_Z_ELEMENT = 94                                     # heavier elements are not read as a caps symbol
ASE_NUMBER_TAGS = ("_space_group.it_number", "_space_group_it_number", "_symmetry_int_tables_number")
SYMBOL_TAGS = ("_space_group_name_h-m_alt", "_symmetry_space_group_name_h-m", "_space_group.name_h-m_alt",
               "_space_group.name_h-m_full", "_space_group_name_h-m_full")
HALL_TAGS = ("_space_group.name_hall", "_space_group_name_hall", "_symmetry_space_group_name_hall")
CODE_TAGS = ("_space_group.it_coordinate_system_code", "_space_group_it_coordinate_system_code",
             "_symmetry_it_coordinate_system_code")
SYSTEM_TAGS = ("_space_group_crystal_system", "_space_group.crystal_system", "_symmetry_cell_setting")
SITESYM_TAGS = ("_space_group_symop_operation_xyz", "_space_group_symop.operation_xyz",
                "_symmetry_equiv_pos_as_xyz")
SETTING_TAG = "_symmetry_space_group_setting"
LISTING = "list the symmetry operations (_space_group_symop_operation_xyz) in the file"


class CifRefused(ValueError):
    """A CIF file that is refused, with one sentence that says what to change."""


# ── the space group table of ASE ────────────────────────────────────────────

def _key(text) -> str:
    return re.sub(r"[^a-z0-9/\-]", "", str(text).lower())


@lru_cache(maxsize=None)
def _table() -> tuple:
    """((number, setting, symbol), ...) of the space group data of ASE."""
    from ase.spacegroup.spacegroup import format_symbol, get_datafile
    with open(get_datafile(), encoding="utf-8") as handle:
        text = handle.read()
    rows = re.findall(r"^(\d+)[ \t]+(\S[^\n]*)\n[ \t]+setting[ \t]+(\d+)", text, re.M)
    return tuple((int(no), int(setting), format_symbol(sym)) for no, sym, setting in rows)


def _symbol_of(no: int, setting: int = 1) -> str:
    for n, s, sym in _table():
        if n == no and s == setting:
            return sym
    return str(no)


def _settings_of(no: int) -> list:
    return [s for n, s, _ in _table() if n == no]


def _kind(no: int) -> str:
    """rhomb (R groups), mono (monoclinic), origin (two origin choices, among them 5 orthorhombic
    groups), ortho (the other orthorhombic groups) or plain."""
    if no in R_GROUPS:
        return "rhomb"
    if no in MONO_GROUPS:
        return "mono"
    if len(_settings_of(no)) == 2:
        return "origin"
    return "ortho" if no in ORTHO_GROUPS else "plain"


@lru_cache(maxsize=None)
def _ase_ops(no: int, setting: int):
    """Symmetry operations of ASE as a set of (rotation, translation in 1/12) tuples."""
    from ase.spacegroup import Spacegroup
    rot, trans = Spacegroup(no, setting).get_op()
    out = set()
    for r, t in zip(rot, trans):
        t12 = np.asarray(t, float) * 12
        if np.abs(t12 - np.rint(t12)).max() > 1e-6:
            return None
        out.add((tuple(int(x) for x in np.asarray(r).ravel()), tuple(int(x) % 12 for x in np.rint(t12))))
    return frozenset(out)


# ── names of the space groups ───────────────────────────────────────────────

_PERMUTATIONS = ((0, 1, 2), (1, 0, 2), (2, 0, 1), (2, 1, 0), (1, 2, 0), (0, 2, 1))   # abc ba-c cab -cba bca a-cb


def _relabel(token: str, perm: tuple) -> str:
    """The letter of a glide plane or a face centre after the axes are renamed."""
    if token in ("a", "b", "c"):
        return "abc"[perm.index("abc".index(token))]
    return token


def _expand_e(lattice: str, tokens: list) -> set:
    """Keys of a symbol; the double glide plane e stands for either of its two glide letters."""
    keys = {""}
    for j, tok in enumerate(tokens):
        options = [c for c in "abc" if c != "abc"[j]] if tok == "e" else [tok]
        keys = {k + o for k in keys for o in options}
    return {_key(lattice) + k for k in keys}


@lru_cache(maxsize=None)
def _names() -> tuple:
    """(std, nonstd, mono): std[number] = keys of the names in the standard setting,
    nonstd[number] = keys of the names of the other axis settings of an orthorhombic group,
    mono[number] = {key: setting} of the monoclinic names that ASE has."""
    std, nonstd, mono = {}, {}, {}
    for no, setting, sym in _table():
        lattice, *tokens = sym.lower().split()
        if no in MONO_GROUPS:
            short = _key(lattice + "".join(tokens))
            padded = _key(lattice + "1" + "".join(tokens) + "1")
            for k in (short, padded):
                mono.setdefault(no, {}).setdefault(k, setting)
            std.setdefault(no, set()).update((short, padded))
            continue
        std.setdefault(no, set()).update(_expand_e(lattice, tokens))
        if no in ORTHO_GROUPS:
            for perm in _PERMUTATIONS[1:]:
                new_tokens = [_relabel(tokens[perm[j]], perm) for j in range(3)]
                new_lattice = _relabel(lattice, perm) if lattice in "abc" else lattice
                nonstd.setdefault(no, set()).update(_expand_e(new_lattice, new_tokens))
    for no in nonstd:
        nonstd[no] -= std[no]
    return std, nonstd, mono


def _split_symbol(text) -> tuple:
    """(symbol without the setting suffix, suffix in lower case or None)."""
    t = " ".join(str(text).replace("_", "").strip(" '\"").split())
    match = re.fullmatch(r"(.*?)\s*:\s*(\S+)", t)
    if match:
        return match.group(1), match.group(2).lower()
    match = re.fullmatch(r"(R\s.*\S)\s+([HR])", t)
    if match:
        return match.group(1), match.group(2).lower()
    return t, None


def _mono_axis(base: str) -> tuple:
    """(unique axis a, b or c, symbol key without padding) of a monoclinic symbol."""
    tokens = base.split()
    if len(tokens) == 4 and [t for t in tokens[1:] if t != "1"] and sum(t == "1" for t in tokens[1:]) == 2:
        axis = "abc"[[t == "1" for t in tokens[1:]].index(False)]
        return axis, _key(tokens[0] + "".join(t for t in tokens[1:] if t != "1"))
    key = _key(base)
    if len(tokens) == 1:
        match = re.fullmatch(r"([a-z])11(.+)", key)
        if match:
            return "c", match.group(1) + match.group(2)
        match = re.fullmatch(r"([a-z])(.+)11", key)
        if match and not match.group(2).endswith("1"):
            return "a", match.group(1) + match.group(2)
    return "b", key


def _symbol_state(no: int, base: str):
    """What the symbol says about the setting of group `no`: ('set', n), ('bad', why) or None."""
    std, nonstd, mono = _names()
    key = _key(base)
    kind = _kind(no)
    if kind == "mono":
        axis, short = _mono_axis(base)
        if axis != "b":
            return "bad", f"the unique axis {axis}"
        if short in mono.get(no, {}) or key in mono.get(no, {}):
            return "set", mono[no].get(short, mono[no].get(key))
        return "bad", "another cell choice"
    if no in ORTHO_GROUPS and key not in std.get(no, ()) and key in nonstd.get(no, ()):
        return "bad", "another axis setting"
    return None


def _numbers_of_symbol(base: str) -> list:
    std, nonstd, _ = _names()
    key = _key(base)
    found = sorted(no for no, keys in std.items() if key in keys)
    if not found:
        found = sorted(no for no, keys in nonstd.items() if key in keys)
    return found


# ── Hall symbols ────────────────────────────────────────────────────────────

_CENTRING = {"P": [], "A": [(0, 6, 6)], "B": [(6, 0, 6)], "C": [(6, 6, 0)], "I": [(6, 6, 6)],
             "R": [(8, 4, 4), (4, 8, 8)], "S": [(4, 4, 8), (8, 8, 4)], "T": [(4, 8, 4), (8, 4, 8)],
             "F": [(0, 6, 6), (6, 0, 6), (6, 6, 0)]}
_TRANSLATION = {"a": (6, 0, 0), "b": (0, 6, 0), "c": (0, 0, 6), "n": (6, 6, 6),
                "u": (3, 0, 0), "v": (0, 3, 0), "w": (0, 0, 3), "d": (3, 3, 3)}
_ROT_Z = {1: [[1, 0, 0], [0, 1, 0], [0, 0, 1]], 2: [[-1, 0, 0], [0, -1, 0], [0, 0, 1]],
          3: [[0, -1, 0], [1, -1, 0], [0, 0, 1]], 4: [[0, -1, 0], [1, 0, 0], [0, 0, 1]],
          6: [[1, -1, 0], [1, 0, 0], [0, 0, 1]]}
_DIAGONAL_Z = {"'": [[0, -1, 0], [-1, 0, 0], [0, 0, -1]], '"': [[0, 1, 0], [1, 0, 0], [0, 0, -1]]}
_TO_AXIS = {"z": np.eye(3, dtype=int), "x": np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]]),
            "y": np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]])}


def hall_operations(text: str) -> frozenset:
    """All symmetry operations of a Hall symbol as (rotation, translation in 1/12) tuples.
    Raises ValueError for a symbol that is not valid."""
    s = text.strip()
    shift = np.zeros(3, dtype=int)
    match = re.search(r"\(\s*(-?\d+)\s+(-?\d+)\s+(-?\d+)\s*\)", s)
    if match:
        shift = np.array([int(g) for g in match.groups()])
        s = s[:match.start()]
    tokens = s.split()
    if not tokens or tokens[0].lstrip("-").upper() not in _CENTRING:
        raise ValueError(f"not a Hall symbol: {text!r}")
    eye = np.eye(3, dtype=int)
    gens = [(eye, np.array(t)) for t in _CENTRING[tokens[0].lstrip("-").upper()]]
    if tokens[0].startswith("-"):
        gens.append((-eye, np.zeros(3, dtype=int)))
    previous_n, first_axis = None, None
    for idx, token in enumerate(tokens[1:]):
        match = re.fullmatch(r"(-?)([1-6])([1-5]?)([xyz'\"*]?)([abcnuvwd]*)([1-5]?)", token)
        if not match:
            raise ValueError(f"not a Hall symbol: {text!r}")
        negative, n, screw1, axis, letters, screw2 = match.groups()
        n, screw = int(n), screw1 or screw2
        if not axis and n != 1:
            if idx == 0:
                axis = "z"
            elif n == 2 and previous_n in (3, 6) and idx == 1:
                axis = "'"
            else:
                axis = "*" if n == 3 else "x"
        axis_name = None
        if n == 1:
            rot = eye
        elif axis in ("x", "y", "z"):
            rot, axis_name = _TO_AXIS[axis] @ np.array(_ROT_Z[n]) @ _TO_AXIS[axis].T, axis
        elif axis == "*":
            rot = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
        else:
            base = _TO_AXIS[first_axis if first_axis in ("x", "y", "z") else "z"]
            rot = base @ np.array(_DIAGONAL_Z[axis]) @ base.T
        trans = np.zeros(3, dtype=int)
        for letter in letters:
            trans = trans + np.array(_TRANSLATION[letter])
        if screw:
            if axis_name is None:
                raise ValueError(f"not a Hall symbol: {text!r}")
            trans = trans + np.array([12 * int(screw) // n if c == axis_name else 0 for c in "xyz"])
        gens.append((-rot if negative else rot, trans % 12))
        if idx == 0:
            first_axis = axis
        previous_n = n
    ops = {(tuple(eye.ravel()), (0, 0, 0))}
    frontier = list(ops)
    while frontier:
        fresh = []
        for rot1, trans1 in frontier:
            for rot2, trans2 in gens:
                rot = rot2 @ np.array(rot1).reshape(3, 3)
                trans = (rot2 @ np.array(trans1) + trans2) % 12
                key = (tuple(int(x) for x in rot.ravel()), tuple(int(x) for x in trans))
                if key not in ops:
                    ops.add(key)
                    fresh.append(key)
        frontier = fresh
        if len(ops) > 400:
            raise ValueError(f"not a Hall symbol: {text!r}")
    out = set()
    for rot1, trans1 in ops:
        rot = np.array(rot1).reshape(3, 3)
        trans = (np.array(trans1) + (eye - rot) @ shift) % 12
        out.add((rot1, tuple(int(x) for x in trans)))
    return frozenset(out)


def _hall_match(ops, numbers) -> list:
    """[(number, setting)] of ASE whose operations are those of the Hall symbol."""
    found = []
    for no, setting, _ in _table():
        if (numbers is None or no in numbers) and _ase_ops(no, setting) == ops:
            found.append((no, setting))
    return found


# ── what a block states ─────────────────────────────────────────────────────

def _first(block, tags):
    for tag in tags:
        if tag in block:
            return block[tag]
    return None


def _text(value) -> str:
    if isinstance(value, (list, tuple)):
        value = value[0] if value else ""
    return str(value).strip()


def _number_of(block):
    value = _first(block, ASE_NUMBER_TAGS)
    try:
        no = int(_text(value)) if value is not None else None
    except ValueError:
        return None
    return no if no is not None and 1 <= no <= 230 else None


def _has_operations(block) -> bool:
    """True when the block lists symmetry operations. The values '?' and '.' are no list."""
    value = _first(block, SITESYM_TAGS)
    values = value if isinstance(value, (list, tuple)) else [value]
    return any(isinstance(v, str) and v.strip() not in ("", "?", ".") for v in values)


def _without_placeholder(block):
    """The block without an operation item that holds only '?' or '.', which ASE reads as a list."""
    from ase.io.cif import CIFBlock
    if not any(tag in block for tag in SITESYM_TAGS):
        return block
    return CIFBlock(block.name, {k: v for k, v in block._tags.items() if k not in SITESYM_TAGS})


def _cell_axes(block):
    """'hex' or 'rhomb' when the cell shows the axes of an R group, else None."""
    par = block.get_cellpar()
    try:
        a, b, c, alpha, beta, gamma = (float(x) for x in par)
    except (TypeError, ValueError):
        return None
    same = lambda x, y: abs(x - y) <= 2e-3 * max(abs(x), abs(y))     # noqa: E731
    near = lambda x, y: abs(x - y) <= 0.1                             # noqa: E731
    if same(a, b) and near(alpha, 90) and near(beta, 90) and near(gamma, 120):
        return "hex"
    if same(a, b) and same(b, c) and near(alpha, beta) and near(beta, gamma) and not near(alpha, 90):
        return "rhomb"
    return None


def _mono_state(no: int, text: str, what: str, digits: bool):
    """What a cell choice written as b, b1, b2, b3 (also 1 and 2 when `digits`) says about the setting of
    the monoclinic group `no`: ('set', n), ('bad', why) or None. A plain b names the unique axis only. For a group
    without cell choices it is the one setting, for the others it says nothing about the cell choice."""
    c = text.strip().strip("'\"").lower()
    free = no in MONO_NO_CELL_CHOICE
    if c == "b":
        return ("set", 1) if free else None
    match = re.fullmatch(r"(b?)([123])" if digits else r"(b)([123])", c)
    if not match:
        return "bad", f"the {what} '{c}'"
    letter, n = match.group(1), int(match.group(2))
    if free:
        if letter or n == 1:
            return "set", 1
    elif n in _settings_of(no):
        return "set", n
    return "bad", f"the {what} '{c}', which is no setting of this group with the unique axis b in ASE"


def _code_state(no: int, kind: str, code: str):
    c = code.strip().strip("'\"").lower()
    if kind == "mono":
        return _mono_state(no, c, "coordinate system code", False)
    if kind == "rhomb":
        return ("set", 1 if c == "h" else 2) if c in ("h", "r") else None
    match = re.fullmatch(r"([12]?)(abc|ba-c|cab|-cba|bca|a-cb)?", c) if no in ORTHO_GROUPS else None
    if match and match.group(2) not in (None, "abc"):
        return "bad", f"the coordinate system code '{c}'"
    if kind == "origin":
        origin = match.group(1) if match else c
        return ("set", int(origin)) if origin in ("1", "2") else None
    return ("set", 1) if match and match.group(2) == "abc" else None


def _statements(block, no, symbol):
    """[(source text, ('set', n) or ('bad', why))] for the setting of group `no`."""
    kind = _kind(no)
    out = []
    base, suffix = _split_symbol(symbol) if symbol else (None, None)
    if suffix is not None and kind == "origin" and suffix in ("1", "2"):
        out.append((f"the symbol '{symbol}'", ("set", int(suffix))))
    if suffix is not None and kind == "rhomb" and suffix in ("h", "r"):
        out.append((f"the symbol '{symbol}'", ("set", 1 if suffix == "h" else 2)))
    if suffix is not None and kind == "mono":
        out.append((f"the suffix of the symbol '{symbol}'", _mono_state(no, suffix, "setting", True)))
    if base and (suffix is None or no in MONO_GROUPS or no in ORTHO_GROUPS):
        state = _symbol_state(no, base)
        if state:
            out.append((f"the symbol '{symbol}'" if suffix is None else
                        f"the cell choice named in the symbol '{symbol}'", state))
    code = _first(block, CODE_TAGS)
    if code is not None:
        state = _code_state(no, kind, _text(code))
        if state:
            out.append((f"the coordinate system code '{_text(code)}'", state))
    hall = _first(block, HALL_TAGS)
    if hall is not None:
        try:
            ops = hall_operations(_text(hall))
        except ValueError:
            ops = None
        if ops is not None:
            found = _hall_match(ops, {no})
            out.append((f"the Hall symbol '{_text(hall)}'",
                        ("set", found[0][1]) if found else ("bad", "this Hall symbol")))
    if SETTING_TAG in block:
        text = _text(block[SETTING_TAG])
        if kind == "mono":
            state = _mono_state(no, text, "setting", True)
        else:
            number = int(text) if re.fullmatch(r"\d+", text) else None
            state = ("set", number) if number in _settings_of(no) else ("bad", f"the setting '{text}', which ASE "
                                                                         f"does not have for this group")
        if state:
            out.append(("the item _symmetry_space_group_setting", state))
    system = _text(_first(block, SYSTEM_TAGS)).lower() if _first(block, SYSTEM_TAGS) is not None else ""
    if kind == "rhomb" and system in ("hexagonal", "rhombohedral"):
        out.append((f"the crystal system '{system}'", ("set", 1 if system == "hexagonal" else 2)))
    return out


def _check_unique_axis(block, no: int, standard: str) -> None:
    """Raises CifRefused when the cell of a monoclinic group is not one of unique axis b."""
    try:
        alpha, gamma = float(block.get_cellpar()[3]), float(block.get_cellpar()[5])
    except (TypeError, ValueError, IndexError):
        return
    off = [name for name, value in (("alpha", alpha), ("gamma", gamma)) if abs(value - 90) > 0.1]
    if off:
        raise CifRefused(f"the space group {standard} ({no}) is read with the unique axis b, but the cell has "
                         f"{' and '.join(off)} different from 90 degrees, which is another unique axis; "
                         f"give the structure with the unique axis b (beta is the angle that differs "
                         f"from 90) or {LISTING}")


def _setting_of(block, no: int, symbol):
    """The ASE setting of group `no` that the file states. Raises CifRefused."""
    kind = _kind(no)
    standard = _symbol_of(no)
    found = _statements(block, no, symbol)
    for source, (state, value) in found:
        if state == "bad":
            raise CifRefused(
                f"{source} names a setting of space group {no} ({standard}) that this reader does not use "
                f"({value}), and it would read the standard setting instead; give the structure in the "
                f"standard setting or {LISTING}")
    if kind == "mono":
        _check_unique_axis(block, no, standard)
    settings = sorted({value for _, (_, value) in found})
    if len(settings) > 1:
        raise CifRefused(f"the file states two different settings of space group {no} ({standard}) "
                         f"({'; '.join(source for source, _ in found)}); keep one or {LISTING}")
    axes = _cell_axes(block) if kind == "rhomb" else None
    if settings:
        if kind == "rhomb" and axes and axes != ("hex", "rhomb")[settings[0] - 1]:
            raise CifRefused(f"the file states {('hexagonal', 'rhombohedral')[settings[0] - 1]} axes for space "
                             f"group {no} ({standard}), but its cell has {('hexagonal', 'rhombohedral')[2 - settings[0]]} "
                             f"axes; correct one of them or {LISTING}")
        return settings[0]
    if kind == "origin":
        raise CifRefused(f"the space group {standard} ({no}) has two origin choices and the file does not say "
                         f"which one applies; add :1 or :2 to the symbol (for example '{standard} :2') "
                         f"or {LISTING}")
    if kind == "rhomb":
        if axes is None:
            raise CifRefused(f"the space group {standard} ({no}) is read with hexagonal or with rhombohedral axes "
                             f"and the cell does not show which; add :H or :R to the symbol (for example "
                             f"'{standard} :H') or {LISTING}")
        return 1 if axes == "hex" else 2
    return 1


def _fixed_block(block):
    """The block with the setting of its space group written out, or the block itself.
    Raises CifRefused. Blocks with a list of operations come back unchanged."""
    from ase.io.cif import CIFBlock
    if _has_operations(block):
        return block
    block = _without_placeholder(block)
    no = _number_of(block)
    symbol = _first(block, SYMBOL_TAGS)
    symbol = _text(symbol) if symbol is not None else None
    base = _split_symbol(symbol)[0] if symbol else None
    if no is None and base:
        numbers = _numbers_of_symbol(base)
        if not numbers:
            return block
        no = numbers[0]
        if len(numbers) > 1:
            return block
    if no is None:
        hall = _first(block, HALL_TAGS)
        if hall is None:
            return block
        try:
            found = _hall_match(hall_operations(_text(hall)), None)
        except ValueError:
            found = None
        if not found:
            raise CifRefused(f"the only symmetry statement of the file is the Hall symbol '{_text(hall)}', which this "
                             f"reader cannot read or which is no setting of a space group that ASE has; give the "
                             f"space group number and symbol with its setting or {LISTING}")
        no = found[0][0]
    setting = _setting_of(block, no, symbol)
    if _kind(no) in ("plain", "ortho") and _number_of(block) == no:
        return block
    tags = {k: v for k, v in block._tags.items() if k not in ASE_NUMBER_TAGS}
    tags["_symmetry_int_tables_number"] = no
    tags[SETTING_TAG] = setting
    return CIFBlock(block.name, tags)


# ── formula and elements ────────────────────────────────────────────────────

def _formula_counts(text):
    """{element: count} of a formula sum, or None when it cannot be read."""
    if not isinstance(text, str) or not re.fullmatch(r"\s*(?:[A-Z][a-z]?\s*\d*\.?\d*\s*)+", text):
        return None
    counts = {}
    for element, number in re.findall(r"([A-Z][a-z]?)\s*(\d*\.?\d*)", text):
        counts[element] = counts.get(element, 0.0) + (float(number) if number else 1.0)
    merged = {}
    for k, v in counts.items():
        k = "H" if k == "D" else k
        merged[k] = merged.get(k, 0.0) + v
    return merged


def _check_formula(block, atoms) -> None:
    """Raises CifRefused when the atoms do not fit Z times the formula sum."""
    z = block.get("_cell_formula_units_z")
    counts = _formula_counts(block.get("_chemical_formula_sum"))
    if isinstance(z, bool) or not isinstance(z, (int, float)) or z <= 0 or not counts:
        return
    occupancy = block.get("_atom_site_occupancy")
    if occupancy is not None:
        values = occupancy if isinstance(occupancy, list) else [occupancy]
        if any(not isinstance(v, (int, float)) or abs(v - 1) > 1e-3 for v in values):
            return
    have = {}
    for symbol in atoms.get_chemical_symbols():
        have[symbol] = have.get(symbol, 0) + 1
    want = {k: v * z for k, v in counts.items()}
    if any(abs(have.get(k, 0) - want.get(k, 0)) > 1e-3 * max(1.0, want.get(k, 0)) for k in set(have) | set(want)):
        fmt = lambda d: " ".join(f"{k} {v:g}" for k, v in sorted(d.items()))     # noqa: E731
        raise CifRefused(f"the file lists no symmetry operations and the atoms do not fit Z and the formula "
                         f"sum (found {fmt(have)}, expected {fmt(want)}); check the space group setting or "
                         f"{LISTING}")


def _check_elements(block) -> None:
    """Raises CifRefused for an element symbol in capitals that ASE reads as its first letter.
    A file with only atom labels can mean either; its formula sum decides when it has one."""
    from ase.data import atomic_numbers
    if "_atom_site_type_symbol" in block:
        column, what, lenient = block["_atom_site_type_symbol"], "type symbol", False
    elif "_atom_site_label" in block:
        column, what, lenient = block["_atom_site_label"], "atom label", True
    else:
        return
    column = column if isinstance(column, list) else [column]
    runs = []
    for label in column:
        match = re.search(r"[A-Z][a-z]?", label) if isinstance(label, str) else None
        runs.append((label, match.group(0), re.match(r"[A-Za-z]*", label[match.start():]).group(0))
                    if match else None)
    if lenient and any(r and len(r[2]) > 1 and r[2][1].islower() and r[2][:2] in atomic_numbers
                       for r in runs):
        formula = _formula_counts(block.get("_chemical_formula_sum"))
        if not formula or set(formula) == {("H" if r[1] == "D" else r[1]) for r in runs if r}:
            return
    for item in runs:
        if not item:
            continue
        label, read, run = item
        if len(run) > 1 and run[1].isupper():
            wanted = run[0] + run[1].lower()
            if wanted in atomic_numbers and atomic_numbers[wanted] <= MAX_Z_ELEMENT:
                if not lenient:
                    raise CifRefused(f"the {what} '{label}' would be read as '{read}', not '{wanted}'; write element "
                                     f"symbols with a capital first letter and a small second letter ('{wanted}')")
                formula = _formula_counts(block.get("_chemical_formula_sum"))
                read_set = {("H" if r[1] == "D" else r[1]) for r in runs if r}
                if formula and set(formula) == read_set:
                    return
                decided = (f"the formula sum names {' '.join(sorted(formula))}, but the labels read as "
                           f"{' '.join(sorted(read_set))}" if formula else "the file has no formula sum that decides")
                raise CifRefused(f"the atom label '{label}' can be the element '{read}' or '{wanted}', and {decided}; "
                                 f"add _atom_site_type_symbol with the element symbols (for example 'Si', 'O')")


# ── reading ─────────────────────────────────────────────────────────────────

def read_cif(path, index=-1, **kwargs):
    """Like `ase.io.cif.read_cif(path, index)`, with the checks of this module.
    `index` is an integer (one Atoms) or a slice (a list). Raises CifRefused."""
    from ase.io.cif import parse_cif
    images = []
    with open(path, "rb") as handle:
        for block in parse_cif(handle):
            if not block.has_structure():
                continue
            _check_elements(block)
            fixed = _fixed_block(block)
            atoms = fixed.get_atoms(False, False, True, kwargs.get("fractional_occupancies", True))
            if fixed is not block or not _has_operations(block):
                _check_formula(block, atoms)
            images.append(atoms)
    if isinstance(index, slice):
        return images[index]
    return images[index]
