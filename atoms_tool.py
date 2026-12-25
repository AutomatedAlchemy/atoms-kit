"""atoms-kit helper for the engine python, outside run folders.

    atoms_tool.py resolve JSON          lattice of {"element", "structure", "a", "c"} or {"cif"}
    atoms_tool.py info FILE [GRAINS]    atoms, box, species, grains, smallest distance, density
    atoms_tool.py convert SRC OUT       between extxyz, LAMMPS data, CIF, POSCAR, xyz

Each command prints one JSON object on stdout. main.py starts it; it is not meant to be
called by hand.
"""
import json
import os
import sys

try:
    import numpy as np

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import atoms_core as core
except ImportError as _exc:          # the engine python lacks a package: one JSON line
    print(json.dumps({"error": f"{type(_exc).__name__}: {_exc}"}))
    sys.exit(2)

LMP_EXT = (".lmp", ".data")
POSCAR_NAMES = ("POSCAR", "CONTCAR")


def fmt_of(path: str) -> str:
    base = os.path.basename(path)
    low = base.lower()
    if low.endswith(".extxyz"):
        return "extxyz"
    if low.endswith(".xyz"):
        return "xyz"
    if low.endswith(LMP_EXT) or low.startswith("data."):
        return "lmp"
    if low.endswith(".cif"):
        return "cif"
    if base in POSCAR_NAMES or low.endswith((".vasp", ".poscar")) or low.startswith("poscar"):
        return "poscar"
    raise ValueError(f"{path}: unknown format; use .extxyz, .xyz, .lmp/.data, .cif, POSCAR or .vasp")


def read_any(path: str) -> dict:
    """{pos, species (list), box (3,) or None, grain_id or None, layer or None}."""
    fmt = fmt_of(path)
    if fmt in ("extxyz", "xyz"):
        try:
            d = core.read_extxyz(path)
            box = np.diag(d["cell"]).tolist() if "cell" in d else None
            if "cell" in d and np.abs(d["cell"] - np.diag(np.diag(d["cell"]))).max() > 1e-9:
                box = None
            return {"pos": d["pos"], "species": d["species"], "box": box,
                    "grain_id": d.get("grain_id"), "layer": d.get("layer"),
                    "pbc": [t in ("T", "True", "true", "1") for t in d["pbc"].split()] if fmt == "extxyz" else None,
                    "pbc_tested": bool(d.get("pbc_tested")) if fmt == "extxyz" else False}
        except (KeyError, ValueError, IndexError):
            pass
    if fmt == "lmp":
        d = core.read_lmp(path)
        return {"pos": d["pos"], "species": d["species"], "box": d["box"],
                "grain_id": None, "layer": None}
    if fmt == "cif":
        from cif_setting import read_cif

        atoms = read_cif(path, index=-1)
    else:
        from ase.io import read

        atoms = read(path, format={"poscar": "vasp", "xyz": "xyz", "extxyz": "extxyz"}.get(fmt, fmt))
    cell = atoms.cell[:]
    box = None
    if atoms.cell.rank == 3 and np.abs(cell - np.diag(np.diag(cell))).max() < 1e-9:
        box = np.diag(cell).tolist()
    arrays = atoms.arrays
    return {"pos": atoms.get_positions(), "species": atoms.get_chemical_symbols(), "box": box,
            "grain_id": arrays.get("grain_id"), "layer": arrays.get("layer"),
            "cell": cell if atoms.cell.rank == 3 else None}


def cmd_resolve(spec: dict) -> dict:
    if spec.get("block"):
        return core.lattice_from_block(spec["block"])
    if spec.get("cif"):
        return core.lattice_from_cif(spec["cif"])
    return core.lattice_from_element(spec["element"], spec.get("structure"), spec.get("a"), spec.get("c"))


def cmd_info(path: str, grains_path=None) -> dict:
    d = read_any(path)
    pos = np.asarray(d["pos"], dtype=float)
    species = list(d["species"])
    counts = {}
    for s in species:
        counts[s] = counts.get(s, 0) + 1
    out = {"file": path, "n_atoms": len(pos), "box_A": d["box"], "species": counts,
           "min_distance_A": core.min_distance(pos) if len(pos) > 1 else None}
    if d["box"]:
        vol = float(np.prod(d["box"]))
        out["number_density_A3"] = len(pos) / vol if vol > 0 else None
    if d.get("grain_id") is not None:
        gid = np.asarray(d["grain_id"])
        ids, n = np.unique(gid, return_counts=True)
        out["grain_atoms"] = {str(int(i)): int(c) for i, c in zip(ids, n)}
    if grains_path and os.path.isfile(grains_path):
        with open(grains_path, encoding="utf-8") as fh:
            desc = json.load(fh)
        cell, basis, _ = core.lattice_arrays(desc["lattice"])
        n0 = len(basis) / abs(np.linalg.det(cell))
        out["density_ratio"] = core.density_ratio(pos, desc["box_A"], n0,
                                                  core.nearest_neighbour_distance(cell, basis))
        out["density_ratio_plain"] = len(pos) / (n0 * float(np.prod(desc["box_A"])))
    return out


def cmd_convert(src: str, dst: str) -> dict:
    d = read_any(src)
    pos = np.asarray(d["pos"], dtype=float)
    species = list(d["species"])
    names = sorted(set(species))
    sp = np.array([names.index(s) for s in species], dtype=np.int64)
    box = d["box"]
    fmt = fmt_of(dst)
    kept = []
    pbc = d.get("pbc") if d.get("pbc") and len(d["pbc"]) == 3 else (False, False, False)
    pbc_tested = bool(d.get("pbc_tested"))
    warning = None
    if box is None and fmt in ("extxyz", "lmp"):
        pbc = (False, False, False)             # a box made up here is not periodic
        pbc_tested = False
        if len(pos):
            if pos.min() < -1e-6:
                raise ValueError(f"{src} has no orthogonal box and negative coordinates; "
                                 f"cannot write {fmt} with a box from 0")
            box = [float(v) for v in pos.max(axis=0) + 1e-3]
        else:
            box = [0.0, 0.0, 0.0]
    if fmt == "extxyz":
        gid = d.get("grain_id")
        layer = d.get("layer")
        if gid is not None:
            gid = np.asarray(gid, dtype=np.int64)
            layer = np.asarray(layer, dtype=np.int64) if layer is not None else np.zeros(len(pos), np.int64)
            text = core.extxyz_text(pos, names, sp, gid, layer, box, pbc=pbc, pbc_tested=pbc_tested)
            kept = ["grain_id", "layer"]
        else:
            text = core.extxyz_text(pos, names, sp, np.full(len(pos), -1, np.int64),
                                    np.full(len(pos), -1, np.int64), box, pbc=pbc,
                                    pbc_tested=pbc_tested)
            kept = []
        _write(dst, text)
    elif fmt == "xyz":
        lines = [str(len(pos)), f"converted by atoms-kit from {os.path.basename(src)}"]
        lines += ["%s %.7f %.7f %.7f" % (s, x, y, z) for s, (x, y, z) in zip(species, pos)]
        _write(dst, "\n".join(lines) + "\n")
    elif fmt == "lmp":
        _write(dst, core.lmp_text(pos, names, sp, box, title=f"converted by atoms-kit from {os.path.basename(src)}"))
    else:
        from ase import Atoms
        from ase.io import write

        if d.get("cell") is not None:
            cell = d["cell"]
        elif box is not None:
            cell = np.diag(box)
        else:
            raise ValueError(f"{src} has no cell; {fmt} needs one")
        atoms = Atoms(symbols=species, positions=pos, cell=cell, pbc=True)
        write(dst, atoms, format="vasp" if fmt == "poscar" else "cif")
        if fmt_of(src) in ("extxyz", "xyz", "lmp"):
            gid = None if d.get("grain_id") is None else np.asarray(d["grain_id"])
            # convert writes grain_id -1 for a foreign file, so only real grain ids count as a kit build;
            # a foreign file can have a grain_id column of text
            kit_build = gid is not None and np.issubdtype(gid.dtype, np.integer) and bool(np.any(gid >= 0))
            # the F flags are the builder's verdict only when the file says the builder tested them
            warning = _seam_warning(src, fmt, pos, box, pbc=d.get("pbc"),
                                    from_atoms_kit=kit_build and pbc_tested)
    out = {"src": src, "dst": dst, "format": fmt, "n_atoms": len(pos), "kept": kept}
    if warning:
        out["warning"] = warning
    return out


def _wrapped(pos, box):
    box = np.asarray(box, dtype=float)
    wrapped = np.mod(np.asarray(pos, dtype=float), box)
    wrapped[wrapped >= box] = 0.0                  # -1e-17 wraps to the edge itself
    return wrapped


def _periodic_min_distance(pos, box) -> float:
    """Smallest distance between two atoms when the orthogonal box is repeated in all three
    directions. The atoms are wrapped into the box first, as a reader of CIF or POSCAR does."""
    from scipy.spatial import cKDTree

    box = np.asarray(box, dtype=float)
    wrapped = _wrapped(pos, box)
    d, _ = cKDTree(wrapped, boxsize=box).query(wrapped, k=2)
    return float(d[:, 1].min())


def _seam_warning(src, fmt, pos, box, pbc=None, from_atoms_kit=False):
    """Text when the structure read as periodic in its box has atoms closer than 0.95 times
    the closest pair inside the box, so the periodic cell that CIF and POSCAR write is wrong
    at the faces. Atoms outside 0..box (a structure centred on the origin) count at their
    wrapped place. Also a text when the source is an atoms-kit file (it has real grain ids, 0 or more)
    whose pbc flags say F on some axis: its builder found the structure not periodic there. That
    text names the distances only when the faces are where the closest pair is.
    None otherwise."""
    if box is None or len(pos) == 0 or min(box) <= 0:
        return None
    flagged = " ".join("xyz"[a] for a in range(3) if not pbc[a]) if from_atoms_kit and pbc is not None and len(pbc) == 3 else ""
    name, writes = os.path.basename(src), "CIF" if fmt == "cif" else "POSCAR"
    if len(pos) < 2:
        if not flagged:
            return None
        return (f"{name} is marked not periodic in {flagged} (pbc flag F). {writes} can only describe a "
                f"periodic cell, so the converted file is periodic in all three directions.")
    inside = core.min_distance(pos)
    seam = _periodic_min_distance(pos, box)
    close = seam < 0.95 * inside
    if not close and not flagged:
        return None
    lead = f"{name} is marked not periodic in {flagged} (pbc flag F)" if flagged else f"{name} is not periodic"
    if close:
        dist = (f": with periodic images, atoms are as close as {seam:.2f} A (across the box faces), "
                f"and the closest pair inside the box is {inside:.2f} A. ")
    else:
        # the flag alone: the closest pair is inside the box, so the number above is not a distance across the faces
        reach = 2.0 * inside
        across = core.seam_distance(_wrapped(pos, box), box, [0, 1, 2], reach)
        found = f"the smallest distance across the box faces is {across:.2f} A" if across is not None \
            else f"no pair across the box faces is closer than {reach:.2f} A"
        dist = f": {found}, and the closest pair inside the box is {inside:.2f} A. "
    return (f"{lead}{dist}{writes} can only describe a periodic cell, so the converted file "
            f"{'has atoms that close at its faces' if close else 'is periodic in all three directions'}.")


def _write(path, text):
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _where(argv) -> str:
    """'FILE: ' for the file a command reads, '' for resolve of an element."""
    if argv[0] in ("info", "convert") and len(argv) > 1:
        return f"{argv[1]}: "
    if argv[0] == "resolve" and len(argv) > 1 and '"cif"' in argv[1]:
        try:
            return f"{json.loads(argv[1])['cif']}: "
        except (ValueError, KeyError, TypeError):
            return ""
    return ""


def main(argv):
    cmd = argv[0]
    try:
        if cmd == "resolve":
            out = cmd_resolve(json.loads(argv[1]))
        elif cmd == "info":
            out = cmd_info(argv[1], argv[2] if len(argv) > 2 else None)
        elif cmd == "convert":
            out = cmd_convert(argv[1], argv[2])
        else:
            raise ValueError(f"unknown command {cmd}")
    except ValueError as exc:
        print(json.dumps({"error": f"{_where(argv)}{exc}"}))
        return 2
    except Exception as exc:  # noqa: BLE001 - any reader failure becomes one line for main.py
        detail = str(exc) or "the file could not be read in this format"
        print(json.dumps({"error": f"{_where(argv)}{type(exc).__name__}: {detail}"}))
        return 2
    print(json.dumps(out, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
