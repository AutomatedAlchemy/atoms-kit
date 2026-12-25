"""atoms-kit numerical core. Runs under the engine python (numpy, scipy; ase and spglib
for lattices). main.py never imports this module.

Conventions: lengths in Å, the beam travels along +z, z = 0 is the entrance
surface. A quaternion is (w, x, y, z), unit length, w >= 0, and is the active rotation
crystal -> lab: r_lab = R(q) r_crystal. A lattice cell is a 3x3 array whose rows are the
lattice vectors a1, a2, a3 in the crystal frame, in the lower-triangular form (a1 along x,
a2 in the xy plane). A crystal position is (n + b) @ cell for an integer vector n and a
fractional basis position b; its lab position is R(q) @ that + origin.
"""
from __future__ import annotations

import io
import itertools
import math
import warnings

import numpy as np



def _spglib_dataset(cell, basis, numbers):
    """spglib.get_symmetry_dataset without the DeprecationWarning spglib 2.x prints about
    its old error handling (the callers check for None)."""
    import spglib

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return spglib.get_symmetry_dataset((cell, basis, numbers), symprec=1e-3)

EPS = 1e-6                     # Å; half-open intervals [lo - EPS, hi - EPS)
UNMEASURED_DEG = 180.0         # orientation_back_deg when a grain with atoms cannot be measured
STRUCTURES = ("fcc", "bcc", "hcp", "diamond")
DESC_VERSION = 1

# bicrystal rotation axis in the lab frame -> (unit vector, boundary type). The boundary
# plane is normal to x. A rotation axis in that plane (z, the beam) makes a tilt boundary;
# the axis along the plane normal (x) makes a twist boundary.
BICRYSTAL_AXES = {"z": ([0.0, 0.0, 1.0], "tilt"), "x": ([1.0, 0.0, 0.0], "twist")}


# ── quaternions ────────────────────────────────────────────────────────────

def quat_normalise(q) -> np.ndarray:
    q = np.asarray(q, dtype=float).reshape(4)
    n = float(np.sqrt(np.sum(q * q)))
    if not n > 0:
        raise ValueError(f"quaternion {list(q)} has zero length")
    q = q / n
    if q[0] < 0:
        q = -q
    return q


def quat_to_matrix(q) -> np.ndarray:
    w, x, y, z = quat_normalise(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def matrix_to_quat(R) -> np.ndarray:
    """Quaternion of a proper rotation matrix (Shepperd's method), w >= 0."""
    R = np.asarray(R, dtype=float)
    t = np.trace(R)
    if t > 0:
        s = 2.0 * math.sqrt(1.0 + t)
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = 2.0 * math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    return quat_normalise(q)


def quat_mul(a, b) -> np.ndarray:
    """Hamilton product a ∘ b (apply b first, then a)."""
    w1, x1, y1, z1 = np.asarray(a, dtype=float)
    w2, x2, y2, z2 = np.asarray(b, dtype=float)
    return quat_normalise([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def random_quats(seed_seq, n: int) -> np.ndarray:
    """n quaternions uniform on SO(3): four normal numbers, normalised, w >= 0."""
    rng = np.random.default_rng(seed_seq)
    out = []
    for _ in range(n):
        out.append(quat_normalise(rng.normal(size=4)))
    return np.array(out).reshape(n, 4)


def rotation_angle_deg(M) -> float:
    c = (np.trace(np.asarray(M, dtype=float)) - 1.0) / 2.0
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def rotate(R, pos) -> np.ndarray:
    """R @ p for each row p, as explicit sums (no BLAS: the result does not depend on
    the thread count)."""
    pos = np.asarray(pos, dtype=float)
    x, y, z = pos[:, 0], pos[:, 1], pos[:, 2]
    return np.stack([R[0, 0] * x + R[0, 1] * y + R[0, 2] * z,
                     R[1, 0] * x + R[1, 1] * y + R[1, 2] * z,
                     R[2, 0] * x + R[2, 1] * y + R[2, 2] * z], axis=1)


# ── lattices ───────────────────────────────────────────────────────────────

LAUE = [(2, "-1"), (15, "2/m"), (74, "mmm"), (88, "4/m"), (142, "4/mmm"), (148, "-3"),
        (167, "-3m"), (176, "6/m"), (194, "6/mmm"), (206, "m-3"), (230, "m-3m")]


def laue_group(number: int) -> str:
    for last, name in LAUE:
        if number <= last:
            return name
    raise ValueError(f"space group {number} out of range")


def cell_to_cellpar(cell) -> list:
    """[a, b, c, alpha, beta, gamma] (Å, degrees) of a cell whose rows are a1, a2, a3."""
    cell = np.asarray(cell, dtype=float)
    lengths = [float(np.linalg.norm(v)) for v in cell]

    def angle(i, j):
        c = float(cell[i] @ cell[j]) / (lengths[i] * lengths[j])
        return math.degrees(math.acos(max(-1.0, min(1.0, c))))

    return lengths + [angle(1, 2), angle(0, 2), angle(0, 1)]


def cellpar_to_cell(par) -> np.ndarray:
    """Lower-triangular cell: a1 along x, a2 in the xy plane."""
    a, b, c, al, be, ga = (float(v) for v in par)
    ca, cb, cg = (math.cos(math.radians(v)) for v in (al, be, ga))
    sg = math.sin(math.radians(ga))
    ca, cb, cg = (0.0 if abs(x) < 1e-12 else x for x in (ca, cb, cg))
    x3 = c * cb
    y3 = c * (ca - cb * cg) / sg
    z3 = math.sqrt(max(c * c - x3 * x3 - y3 * y3, 0.0))
    return np.array([[a, 0.0, 0.0], [b * cg, b * sg, 0.0], [x3, y3, z3]])


def standard_cell(cell) -> np.ndarray:
    """The same cell as lattice parameters, rewritten in the lower-triangular form."""
    return cellpar_to_cell(cell_to_cellpar(cell))


CUBIC_BASIS = {
    "fcc": [[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]],
    "bcc": [[0, 0, 0], [.5, .5, .5]],
    "diamond": [[0, 0, 0], [.25, .25, .25], [0, .5, .5], [.25, .75, .75],
                [.5, 0, .5], [.75, .25, .75], [.5, .5, 0], [.75, .75, .25]],
}


def _lattice_dict(cell, basis, species, **extra) -> dict:
    from ase.data import atomic_numbers

    cell = np.asarray(cell, dtype=float)
    basis = np.mod(np.asarray(basis, dtype=float), 1.0)
    basis[np.abs(basis - 1.0) < 1e-9] = 0.0
    numbers = [atomic_numbers[s] for s in species]
    data = _spglib_dataset(cell, basis, numbers)
    number = int(data.number) if data is not None else 1
    counts = {}
    for s in species:
        counts[s] = counts.get(s, 0) + 1
    g = 0
    for v in counts.values():
        g = math.gcd(g, v)
    formula = "".join(f"{s}{counts[s] // g if counts[s] // g > 1 else ''}" for s in sorted(counts))
    lat = {
        "element": species[0] if len(set(species)) == 1 else None,
        "structure": None, "a_A": None, "c_A": None, "cif": None,
        "cell_A": [[float(v) for v in row] for row in cell],
        "basis_frac": [[float(v) for v in row] for row in basis],
        "species": list(species),
        "formula": formula,
        "cellpar": [float(v) for v in cell_to_cellpar(cell)],
        "spacegroup": number,
        "laue_group": laue_group(number),
    }
    lat.update(extra)
    arrays = lattice_arrays(lat)
    lat["number_density_A3"] = float(len(basis) / abs(np.linalg.det(cell)))
    lat["d_nn_A"] = float(nearest_neighbour_distance(*arrays[:2]))
    return lat


def lattice_from_element(element: str, structure=None, a=None, c=None) -> dict:
    """Conventional cell of an element. Without a the value is ASE's reference state."""
    from ase.data import atomic_numbers, reference_states

    if element not in atomic_numbers:
        raise ValueError(f"unknown element {element!r}")
    ref = reference_states[atomic_numbers[element]] or {}
    structure = structure or ref.get("symmetry")
    if structure not in STRUCTURES:
        raise ValueError(f"{element}: structure {structure!r} is not one of {', '.join(STRUCTURES)}; "
                         f"give --structure")
    source = "given"
    if a is None:
        if ref.get("symmetry") != structure or "a" not in ref:
            raise ValueError(f"ASE has no reference lattice constant for {structure} {element}; give --a")
        a = float(ref["a"])
        source = "ASE reference state"
    if structure == "hcp":
        if c is None:
            ca = ref.get("c/a") if ref.get("symmetry") == "hcp" else None
            c = a * (ca if ca else math.sqrt(8.0 / 3.0))
        cell = cellpar_to_cell([a, a, c, 90, 90, 120])
        basis = [[0, 0, 0], [1 / 3, 2 / 3, 0.5]]           # the basis of ase.build.bulk
    else:
        if c is not None:
            raise ValueError("--c applies to hcp only")
        cell = np.eye(3) * a
        basis = CUBIC_BASIS[structure]
    return _lattice_dict(cell, basis, [element] * len(basis),
                         element=element, structure=structure, a_A=float(a),
                         c_A=float(c) if structure == "hcp" else None, a_source=source)


def lattice_from_cif(path: str) -> dict:
    """Lattice of the last structure in a CIF. cif_setting.CifRefused (a ValueError) says what
    to add to a file that does not state its space group setting or writes SI for Si."""
    try:
        from cif_setting import read_cif
    except ImportError:                      # the kit folder is not on sys.path (tests load this file by path)
        import os
        import sys

        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from cif_setting import read_cif

    atoms = read_cif(str(path), index=-1)
    cell = standard_cell(atoms.cell[:])
    lat = _lattice_dict(cell, atoms.get_scaled_positions(wrap=True), atoms.get_chemical_symbols(),
                        cif=str(path).rsplit("/", 1)[-1], a_source="CIF")
    lat["a_A"] = lat["cellpar"][0]
    return lat


def lattice_from_block(block: dict) -> dict:
    """Full lattice record from the 'lattice' block of a grains.json (for --from)."""
    cell, basis, species = lattice_arrays(block)
    extra = {k: block.get(k) for k in ("element", "structure", "a_A", "c_A", "cif")}
    extra["a_source"] = "parent run"
    return _lattice_dict(cell, basis, species, **extra)


def lattice_arrays(lat: dict):
    cell = np.asarray(lat["cell_A"], dtype=float)
    basis = np.asarray(lat["basis_frac"], dtype=float).reshape(-1, 3)
    species = list(lat["species"])
    return cell, basis, species


def _cluster(cell, basis, n: int):
    rng = np.arange(-n, n + 1)
    nn = np.stack(np.meshgrid(rng, rng, rng, indexing="ij"), axis=-1).reshape(-1, 3)
    pts = (nn[:, None, :] + basis[None, :, :]).reshape(-1, 3) @ cell
    return pts


def nearest_neighbour_distance(cell, basis) -> float:
    pts = _cluster(cell, basis, 2)
    centres = basis @ cell
    d = np.linalg.norm(pts[None, :, :] - centres[:, None, :], axis=2)
    d = d[d > 1e-8]
    return float(d.min())


def site_labels(species) -> np.ndarray:
    """Species index of each basis site (index into the sorted species names, the same
    numbering as the per-atom species of build())."""
    names = sorted(set(species))
    return np.array([names.index(s) for s in species], dtype=np.int64)


def neighbour_vectors(cell, basis, d_nn: float, labels=None):
    """Distinct interatomic vectors of the perfect crystal (crystal frame) up to a cutoff
    that starts at 1.2 d_nn and grows until the vectors span 3D.

    labels: an int per basis site (species index); default all 0. Each vector carries
    the pair label (label of the start site) * K + (label of the end site), K the number
    of labels, so that vectors between different species are told apart.
    Returns (vectors (m, 3), pair labels (m,), cutoff)."""
    basis = np.asarray(basis, dtype=float).reshape(-1, 3)
    labels = np.zeros(len(basis), np.int64) if labels is None else np.asarray(labels, np.int64)
    K = int(labels.max()) + 1
    centres = basis @ cell
    cutoff = 1.2 * d_nn
    for _ in range(8):
        n = int(math.ceil(cutoff / min(np.linalg.norm(cell, axis=1)))) + 1
        pts = _cluster(cell, basis, n)
        pt_lab = np.tile(labels, len(pts) // len(basis))
        vecs = (pts[None, :, :] - centres[:, None, :]).reshape(-1, 3)
        lab = (labels[:, None] * K + pt_lab[None, :]).reshape(-1)
        length = np.linalg.norm(vecs, axis=1)
        m = (length > 1e-8) & (length <= cutoff)
        rows = np.unique(np.column_stack([lab[m], np.round(vecs[m], 6)]), axis=0)
        vecs, lab = rows[:, 1:], rows[:, 0].astype(np.int64)
        if len(vecs) >= 3 and np.linalg.matrix_rank(vecs, tol=1e-6) == 3:
            return vecs, lab, cutoff
        cutoff *= 1.2
    raise ValueError("could not find neighbour vectors that span 3D")


LABEL_SPACING_A = 1.0e4        # label offset in the 4th coordinate of labelled vector searches


def _lift(vecs, labels) -> np.ndarray:
    """(x, y, z, label * LABEL_SPACING_A): a nearest-neighbour search in 4D then only
    pairs vectors with equal labels."""
    return np.column_stack([vecs, np.asarray(labels, dtype=float) * LABEL_SPACING_A])


def vector_set_rotations(lat: dict, C, CL) -> list:
    """Proper rotations (Cartesian, crystal frame) that map the labelled neighbour-vector
    set (C, CL) onto itself: the orientations that a measurement from these vectors
    cannot tell apart. Candidates are S and -S for every operation S of the space group's
    point group (spglib); for a crystal with one species this is the proper part of the
    Laue group, for a polar compound with species labels it is the crystal's own proper
    point group."""
    from ase.data import atomic_numbers
    from scipy.spatial import cKDTree

    cell, basis, species = lattice_arrays(lat)
    data = _spglib_dataset(cell, basis, [atomic_numbers[s] for s in species])
    rots = [np.eye(3, dtype=int)] if data is None else list(data.rotations)
    A = cell.T
    Ainv = np.linalg.inv(A)
    tree = cKDTree(_lift(C, CL))
    ops, seen = [], set()
    for W in rots:
        for sign in (1.0, -1.0):
            S = sign * (A @ W @ Ainv)
            if np.linalg.det(S) < 0:
                continue
            key = tuple(np.round(S, 6).ravel())
            if key in seen:
                continue
            seen.add(key)
            d, _ = tree.query(_lift(C @ S.T, CL))
            if np.all(d < 1e-3):
                ops.append(S)
    return ops or [np.eye(3)]


def point_group_cartesian(lat: dict) -> list:
    """Proper rotations of the crystal's point group as Cartesian matrices (crystal frame)."""
    from ase.data import atomic_numbers

    cell, basis, species = lattice_arrays(lat)
    numbers = [atomic_numbers[s] for s in species]
    data = _spglib_dataset(cell, basis, numbers)
    ops = [np.eye(3)]
    if data is not None:
        A = cell.T
        Ainv = np.linalg.inv(A)
        seen = set()
        for W in data.rotations:
            S = A @ W @ Ainv
            if np.linalg.det(S) < 0:
                continue
            key = tuple(np.round(S, 6).ravel())
            if key in seen:
                continue
            seen.add(key)
            ops.append(S)
    return ops


# ── orientations from user options ─────────────────────────────────────────

def zone_rotation(cell, zone, xdir=None):
    """Rotation that puts the crystal direction [uvw] along lab +z and the direction
    xdir (or a chosen one) along lab +x.

    Without xdir the shortest lattice direction normal to the zone is taken; ties go to
    fewer non-zero indices, then to the larger indices in h, k, l order (so [100] wins
    over [110] in a hexagonal cell and over [-100]). When no lattice direction up to
    index 6 is normal to the zone (low-symmetry cells), the shortest direction not
    parallel to it is used. An xdir that is not normal to the zone is projected onto
    the plane normal to it.
    Returns (R, xdir, x_axis): xdir the integer direction given or chosen; x_axis
    {"uvw": crystal direction along lab +x, largest |index| 1, "projected": bool}."""
    cell = np.asarray(cell, dtype=float)
    z_c = np.asarray(zone, dtype=float) @ cell
    if np.linalg.norm(z_c) < 1e-9:
        raise ValueError("--zone must not be 0 0 0")
    z_c = z_c / np.linalg.norm(z_c)
    if xdir is None:
        best = None
        rng = range(-6, 7)
        for h in rng:
            for k in rng:
                for l in rng:
                    if h == k == l == 0:
                        continue
                    v = np.array([h, k, l], dtype=float) @ cell
                    lv = float(np.linalg.norm(v))
                    off = abs(float(v @ z_c)) > 1e-6 * lv
                    if np.linalg.norm(np.cross(v, z_c)) < 1e-6 * lv:
                        continue                      # parallel to the zone
                    nnz = (h != 0) + (k != 0) + (l != 0)
                    key = (off, round(lv, 6), nnz, -h, -k, -l)
                    if best is None or key < best[0]:
                        best = (key, [h, k, l])
        xdir = best[1]
    if not np.any(np.asarray(xdir, dtype=float)):
        raise ValueError("--x must not be 0 0 0")
    x_raw = np.asarray(xdir, dtype=float) @ cell
    x_c = x_raw - (x_raw @ z_c) * z_c
    if np.linalg.norm(x_c) < 1e-6 * np.linalg.norm(x_raw):
        raise ValueError(f"--x {list(xdir)} is parallel to the zone axis")
    projected = bool(abs(float(x_raw @ z_c)) > 1e-6 * np.linalg.norm(x_raw))
    x_c = x_c / np.linalg.norm(x_c)
    y_c = np.cross(z_c, x_c)
    R = np.stack([x_c, y_c, z_c])      # rows: crystal vectors that go to lab x, y, z
    uvw = x_c @ np.linalg.inv(cell)
    uvw = uvw / np.abs(uvw).max()
    x_axis = {"uvw": [float(round(v, 6)) + 0.0 for v in uvw], "projected": projected}
    return R, [int(v) if float(v).is_integer() else float(v) for v in xdir], x_axis


def rotz_quat(deg: float) -> np.ndarray:
    h = math.radians(deg) / 2.0
    return quat_normalise([math.cos(h), 0.0, 0.0, math.sin(h)])


def axis_quat(axis, deg: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    h = math.radians(deg) / 2.0
    return np.concatenate([[math.cos(h)], math.sin(h) * axis])


def single_orientation(lat: dict, spec: dict):
    """Quaternion for one grain from {"quat"} | {"zone", "x"} | {"rotate_z"} | {} (identity).
    Returns (quat, x_direction or None, x_axis or None); see zone_rotation."""
    if spec.get("quat") is not None:
        return quat_normalise(spec["quat"]), None, None
    if spec.get("zone") is not None:
        cell, _, _ = lattice_arrays(lat)
        R, xdir, x_axis = zone_rotation(cell, spec["zone"], spec.get("x"))
        return matrix_to_quat(R), xdir, x_axis
    if spec.get("rotate_z") is not None:
        return rotz_quat(float(spec["rotate_z"])), None, None
    return np.array([1.0, 0.0, 0.0, 0.0]), None, None


# ── filling a region ───────────────────────────────────────────────────────

def fill_region(cell, basis, R, origin, bbox_lo, bbox_hi, keep, chunk=400_000):
    """Lattice positions (lab frame) of a rotated crystal inside a region.

    cell, basis: the lattice (crystal frame). R: crystal -> lab matrix. origin: lab
    position of the lattice point n = 0. bbox_lo, bbox_hi: lab box that contains the
    region (only limits the enumeration). keep(p) -> bool mask: the region predicate.
    Returns (positions (n, 3), basis index (n,)).
    """
    cell = np.asarray(cell, dtype=float)
    basis = np.asarray(basis, dtype=float).reshape(-1, 3)
    R = np.asarray(R, dtype=float)
    origin = np.asarray(origin, dtype=float)
    lo = np.asarray(bbox_lo, dtype=float) - 1e-3
    hi = np.asarray(bbox_hi, dtype=float) + 1e-3
    # crystal fraction of a lab point p: f = M (p - origin), M = inv(cell^T) R^T
    M = np.linalg.inv(cell.T) @ R.T
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])
                        for z in (lo[2], hi[2])]) - origin
    frac = corners @ M.T
    nlo = np.floor(frac.min(axis=0)).astype(int) - 1
    nhi = np.ceil(frac.max(axis=0)).astype(int) + 1
    n1 = np.arange(nlo[1], nhi[1] + 1)
    n2 = np.arange(nlo[2], nhi[2] + 1)
    plane = len(n1) * len(n2)
    step = max(1, chunk // max(plane, 1))
    out_pos, out_b = [], []
    for start in range(nlo[0], nhi[0] + 1, step):
        n0 = np.arange(start, min(start + step, nhi[0] + 1))
        g0, g1, g2 = np.meshgrid(n0, n1, n2, indexing="ij")
        nn = np.stack([g0.ravel(), g1.ravel(), g2.ravel()], axis=1).astype(float)
        for bi, b in enumerate(basis):
            f = nn + b
            c = np.stack([f[:, 0] * cell[0, j] + f[:, 1] * cell[1, j] + f[:, 2] * cell[2, j]
                          for j in range(3)], axis=1)
            p = rotate(R, c) + origin
            m = np.all((p >= lo) & (p <= hi), axis=1)
            p = p[m]
            if len(p):
                m = keep(p)
                p = p[m]
            if len(p):
                out_pos.append(p)
                out_b.append(np.full(len(p), bi, dtype=np.int64))
    if not out_pos:
        return np.zeros((0, 3)), np.zeros(0, dtype=np.int64)
    return np.concatenate(out_pos), np.concatenate(out_b)


def in_halfopen(v, lo, hi):
    return (v >= lo - EPS) & (v < hi - EPS)


def voronoi_bbox(seeds, k, lo, hi):
    """Bounding box of the Voronoi cell of seed k inside the box [lo, hi] (2D or 3D),
    from linear programs over the half-spaces of the cell."""
    from scipy.optimize import linprog

    seeds = np.asarray(seeds, dtype=float)
    dim = seeds.shape[1]
    lo = np.asarray(lo, dtype=float)[:dim]
    hi = np.asarray(hi, dtype=float)[:dim]
    others = [j for j in range(len(seeds)) if j != k]
    if not others:
        return lo.copy(), hi.copy()
    sk = seeds[k]
    A = np.array([seeds[j] - sk for j in others])
    b = np.array([(seeds[j] @ seeds[j] - sk @ sk) / 2.0 for j in others])
    bounds = list(zip(lo, hi))
    blo, bhi = lo.copy(), hi.copy()
    for i in range(dim):
        c = np.zeros(dim)
        c[i] = 1.0
        r1 = linprog(c, A_ub=A, b_ub=b, bounds=bounds, method="highs")
        r2 = linprog(-c, A_ub=A, b_ub=b, bounds=bounds, method="highs")
        if r1.status == 0:
            blo[i] = max(lo[i], r1.x[i] - 1e-6)
        if r2.status == 0:
            bhi[i] = min(hi[i], r2.x[i] + 1e-6)
    return blo, bhi


def nearest_seed(points, seeds) -> np.ndarray:
    """Index of the nearest seed for each point (ties: the lower index)."""
    points = np.asarray(points, dtype=float)
    seeds = np.asarray(seeds, dtype=float)
    best = np.zeros(len(points), dtype=np.int64)
    bestd = np.full(len(points), np.inf)
    for j, s in enumerate(seeds):
        d = np.zeros(len(points))
        for a in range(seeds.shape[1]):
            d += (points[:, a] - s[a]) ** 2
        better = d < bestd
        best[better] = j
        bestd[better] = d[better]
    return best


# ── descriptions (grains.json) ─────────────────────────────────────────────

def _lattice_block(lat: dict) -> dict:
    keys = ("element", "formula", "structure", "a_A", "c_A", "cif", "cell_A", "basis_frac", "species")
    return {k: lat.get(k) for k in keys}


def _origin(rng, cell, R) -> list:
    f = rng.random(3)
    return [float(v) for v in rotate(R, (f @ cell)[None, :])[0]]


def make_description(p: dict) -> dict:
    """grains.json (without atom counts) from the job parameters.

    p: kind, box_A, lattice, seed, min_dist_A, and per kind: quat (single),
    quat0/theta_deg/axis/boundary_x_A (bicrystal), layers/thickness_A/grains/orientations
    (layered), grains/orientations (voronoi3d), scan (optional).
    """
    kind = p["kind"]
    box = [float(v) for v in p["box_A"]]
    lat = p["lattice"]
    cell, basis, species = lattice_arrays(lat)
    seed = p.get("seed")
    s = int(seed) if seed is not None else 0
    desc = {"version": DESC_VERSION, "kind": kind, "box_A": box, "lattice": _lattice_block(lat),
            "frame": "crystal_to_lab", "quat_order": "wxyz", "beam": [0, 0, 1],
            "assignment": "nearest_seed_xyz" if kind == "voronoi3d" else "nearest_seed_xy_per_layer"}
    grains, layers = [], []
    if kind == "single":
        q = quat_normalise(p["quat"])
        shift = p.get("shift_A") or [0.0, 0.0, 0.0]
        grains.append({"grain_id": 0, "layer": 0, "cell": 0, "seed_A": [box[0] / 2, box[1] / 2],
                       "quat": [float(v) for v in q], "origin_A": [float(v) for v in shift],
                       "n_atoms": 0})
        layers.append({"layer": 0, "z0_A": 0.0, "z1_A": box[2], "grains": [0]})
    elif kind == "bicrystal":
        q0 = quat_normalise(p["quat0"]) if p.get("quat0") else random_quats(s, 1)[0]
        if p["axis"] not in BICRYSTAL_AXES:
            raise ValueError(f"bicrystal axis {p['axis']!r}: use 'z' or 'x'")
        axis, boundary_type = BICRYSTAL_AXES[p["axis"]]
        qrot = axis_quat(axis, float(p["theta_deg"]))
        q1 = quat_mul(qrot, q0)
        bx = float(p.get("boundary_x_A") if p.get("boundary_x_A") is not None else box[0] / 2)
        if not 0 < bx < box[0]:
            raise ValueError(f"--boundary-x {bx} is outside the box 0..{box[0]}")
        d = min(bx, box[0] - bx) / 2.0
        rng = np.random.default_rng([s, 2])
        for gid, (q, sx) in enumerate([(q0, bx - d), (q1, bx + d)]):
            R = quat_to_matrix(q)
            grains.append({"grain_id": gid, "layer": 0, "cell": gid, "seed_A": [sx, box[1] / 2],
                           "quat": [float(v) for v in q], "origin_A": _origin(rng, cell, R),
                           "n_atoms": 0})
        layers.append({"layer": 0, "z0_A": 0.0, "z1_A": box[2], "grains": [0, 1]})
        desc["boundary_x_A"] = bx
        desc["theta_deg"] = float(p["theta_deg"])
        desc["axis"] = p["axis"]
        desc["rotation_axis_lab"] = list(axis)
        desc["boundary_normal"] = [1.0, 0.0, 0.0]
        desc["boundary_type"] = boundary_type
    elif kind == "layered":
        L = int(p["layers"])
        n = int(p["grains"])
        thick = [float(t) for t in p["thickness_A"]]
        if len(thick) == 1:
            thick = thick * L
        if len(thick) != L:
            raise ValueError(f"{len(thick)} thickness values for {L} layers")
        quats = (np.asarray(p["orientations"], dtype=float) if p.get("orientations")
                 else random_quats(s, L * n))
        if len(quats) != L * n:
            raise ValueError(f"{len(quats)} orientations for {L * n} grains")
        rng_xy = np.random.default_rng([s, 0])
        rng_o = np.random.default_rng([s, 2])
        z0 = 0.0
        for li in range(L):
            ids = []
            xy = rng_xy.random((n, 2)) * np.array(box[:2])
            for c in range(n):
                gid = li * n + c
                q = quat_normalise(quats[gid])
                grains.append({"grain_id": gid, "layer": li, "cell": c,
                               "seed_A": [float(xy[c, 0]), float(xy[c, 1])],
                               "quat": [float(v) for v in q],
                               "origin_A": _origin(rng_o, cell, quat_to_matrix(q)), "n_atoms": 0})
                ids.append(gid)
            layers.append({"layer": li, "z0_A": z0, "z1_A": z0 + thick[li], "grains": ids})
            z0 += thick[li]
        if abs(z0 - box[2]) > 1e-6:
            raise ValueError("box z does not equal the sum of the layer thicknesses")
    elif kind == "voronoi3d":
        n = int(p["grains"])
        quats = (np.asarray(p["orientations"], dtype=float) if p.get("orientations")
                 else random_quats(s, n))
        if len(quats) != n:
            raise ValueError(f"{len(quats)} orientations for {n} grains")
        xyz = np.random.default_rng([s, 0]).random((n, 3)) * np.array(box)
        rng_o = np.random.default_rng([s, 2])
        for gid in range(n):
            q = quat_normalise(quats[gid])
            grains.append({"grain_id": gid, "layer": 0, "cell": gid,
                           "seed_A": [float(v) for v in xyz[gid]],
                           "quat": [float(v) for v in q],
                           "origin_A": _origin(rng_o, cell, quat_to_matrix(q)), "n_atoms": 0})
        layers.append({"layer": 0, "z0_A": 0.0, "z1_A": box[2], "grains": list(range(n))})
    else:
        raise ValueError(f"unknown kind {kind!r}")
    desc["layers"] = layers
    desc["grains"] = grains
    desc["min_dist_A"] = float(p["min_dist_A"])
    desc["seed"] = seed
    if p.get("scan"):
        desc["scan"] = p["scan"]
    return desc


# ── building ───────────────────────────────────────────────────────────────

def region_keep(box, z0, z1, seeds, k, three_d):
    """The predicate of fill_region for grain k of a layer: inside the box and the layer
    (half-open) and, with several seeds, nearest to seed k."""
    def keep(p):
        m = (in_halfopen(p[:, 0], 0.0, box[0]) & in_halfopen(p[:, 1], 0.0, box[1])
             & in_halfopen(p[:, 2], z0, z1))
        if len(seeds) > 1:
            pts = p if three_d else p[:, :2]
            m &= nearest_seed(pts, seeds) == k
        return m
    return keep


def build(desc: dict, log=None) -> dict:
    """Atoms of a description. Returns pos (N, 3), species (list per atom as an index into
    species_names), grain_id, layer, removed (count of atoms the boundary cut removed),
    boundary_removed_frac (removed / (kept + removed)), density_ratio_removed (the removed
    atoms counted like density_ratio: window-weighted sum over n0 times the window volume),
    and fills desc grains n_atoms."""
    box = np.asarray(desc["box_A"], dtype=float)
    cell, basis, species = lattice_arrays(desc["lattice"])
    names = sorted(set(species))
    sp_index = np.array([names.index(s) for s in species], dtype=np.int64)
    by_id = {g["grain_id"]: g for g in desc["grains"]}
    three_d = desc["kind"] == "voronoi3d"
    all_pos, all_sp, all_gid, all_layer = [], [], [], []
    for lay in desc["layers"]:
        ids = list(lay["grains"])
        z0, z1 = float(lay["z0_A"]), float(lay["z1_A"])
        seeds = np.array([by_id[i]["seed_A"] for i in ids], dtype=float)
        lo3 = np.array([0.0, 0.0, z0])
        hi3 = np.array([box[0], box[1], z1])
        for k, gid in enumerate(ids):
            g = by_id[gid]
            R = quat_to_matrix(g["quat"])
            if len(ids) == 1:
                blo, bhi = lo3, hi3
            elif three_d:
                blo, bhi = voronoi_bbox(seeds, k, lo3, hi3)
            else:
                b2lo, b2hi = voronoi_bbox(seeds[:, :2], k, lo3[:2], hi3[:2])
                blo = np.array([b2lo[0], b2lo[1], z0])
                bhi = np.array([b2hi[0], b2hi[1], z1])

            keep = region_keep(box, z0, z1, seeds, k, three_d)
            pos, bi = fill_region(cell, basis, R, g["origin_A"], blo, bhi, keep)
            all_pos.append(pos)
            all_sp.append(sp_index[bi])
            all_gid.append(np.full(len(pos), gid, dtype=np.int64))
            all_layer.append(np.full(len(pos), int(lay["layer"]), dtype=np.int64))
            if log:
                log(f"grain {gid} (layer {lay['layer']}): {len(pos)} atoms")
    pos = np.concatenate(all_pos) if all_pos else np.zeros((0, 3))
    sp = np.concatenate(all_sp) if all_sp else np.zeros(0, dtype=np.int64)
    gid = np.concatenate(all_gid) if all_gid else np.zeros(0, dtype=np.int64)
    layer = np.concatenate(all_layer) if all_layer else np.zeros(0, dtype=np.int64)
    drop = boundary_removals(pos, gid, float(desc["min_dist_A"]))
    keep_mask = np.ones(len(pos), dtype=bool)
    keep_mask[drop] = False
    removed_pos = pos[~keep_mask]
    pos, sp, gid, layer = pos[keep_mask], sp[keep_mask], gid[keep_mask], layer[keep_mask]
    order = np.lexsort((pos[:, 0], pos[:, 1], pos[:, 2], gid))
    pos, sp, gid, layer = pos[order], sp[order], gid[order], layer[order]
    counts = np.bincount(gid, minlength=len(by_id)) if len(gid) else np.zeros(len(by_id), int)
    for g in desc["grains"]:
        g["n_atoms"] = int(counts[g["grain_id"]]) if g["grain_id"] < len(counts) else 0
    n_removed = int(len(drop))
    n_total = len(pos) + n_removed
    # the removed atoms weighted with the density window, in the units of density_ratio,
    # so that the density check can add them back where they were
    n0 = len(basis) / abs(np.linalg.det(cell))
    removed_ratio = density_ratio(removed_pos, box, n0, nearest_neighbour_distance(cell, basis))
    return {"pos": pos, "species": sp, "species_names": names, "grain_id": gid, "layer": layer,
            "removed": n_removed,
            "boundary_removed_frac": float(n_removed / n_total) if n_total else 0.0,
            "density_ratio_removed": removed_ratio}


def boundary_removals(pos, gid, min_dist: float) -> np.ndarray:
    """Indices to remove: of each pair of atoms of different grains closer than min_dist,
    the atom of the grain with the larger grain_id.

    Grains are handled in ascending grain_id: an atom of grain g goes when it is closer
    than min_dist to a kept atom of a grain with a smaller id. A pair whose smaller-id
    atom was removed already removes nothing. The result depends only on grain ids and
    positions, not on thread count or the order of the pair list."""
    from scipy.spatial import cKDTree

    if len(pos) < 2 or min_dist <= 0:
        return np.zeros(0, dtype=np.int64)
    pairs = cKDTree(pos).query_pairs(r=min_dist, output_type="ndarray")
    if len(pairs) == 0:
        return np.zeros(0, dtype=np.int64)
    i, j = pairs[:, 0], pairs[:, 1]
    d = np.sqrt(np.sum((pos[i] - pos[j]) ** 2, axis=1))
    m = (gid[i] != gid[j]) & (d < min_dist)
    i, j = i[m], j[m]
    low = np.where(gid[i] < gid[j], i, j)       # atom of the smaller grain id
    high = np.where(gid[i] < gid[j], j, i)
    removed = np.zeros(len(pos), dtype=bool)
    order = np.argsort(gid[high], kind="stable")
    low, high = low[order], high[order]
    ghigh = gid[high]
    for g in np.unique(ghigh):
        sel = ghigh == g
        hit = high[sel][~removed[low[sel]]]
        removed[hit] = True
    return np.flatnonzero(removed)


# ── measurements and checks ────────────────────────────────────────────────

def min_distance(pos) -> float:
    from scipy.spatial import cKDTree

    if len(pos) < 2:
        return float("nan")
    d, _ = cKDTree(pos).query(pos, k=2)
    return float(d[:, 1].min())


AXIS_NAMES = "xyz"
SEAM_FRACTION = 0.95        # an axis is periodic from this share of d_nn across its faces


def seam_distance(pos, box, axes, reach: float, grain_id=None, same=None):
    """Smallest distance between an atom and a periodic image of an atom when the orthogonal
    box (3,) is repeated along `axes` (a list of 0, 1, 2; all combinations of shifts).
    Only pairs closer than `reach` are searched. With grain_id (an integer per atom), same=True
    looks at pairs of one grain only and same=False at pairs of two different grains.
    None for no atoms, no axes, or when no pair is closer than `reach` (the distance is then
    more than `reach`, and this function does not know by how much)."""
    from scipy.spatial import cKDTree

    pos = np.asarray(pos, dtype=float)
    box = np.asarray(box, dtype=float)
    axes = list(axes)
    if len(pos) == 0 or not axes:
        return None
    gid = None if grain_id is None or same is None else np.asarray(grain_id)
    best = float(reach)
    found_any = False
    for shifts in itertools.product((-1, 0, 1), repeat=len(axes)):
        if not any(shifts):
            continue
        image = np.ones(len(pos), dtype=bool)       # atoms whose copy lands near a face
        near = np.ones(len(pos), dtype=bool)        # atoms that copy can touch
        shift = np.zeros(3)
        for a, k in zip(axes, shifts):
            if k == 1:                              # copy at +L: next to the upper face
                image &= pos[:, a] < reach
                near &= pos[:, a] > box[a] - reach
            elif k == -1:
                image &= pos[:, a] > box[a] - reach
                near &= pos[:, a] < reach
            shift[a] = k * box[a]
        if not image.any() or not near.any():
            continue
        if gid is None:
            d, _ = cKDTree(pos[image] + shift).query(pos[near], k=1, distance_upper_bound=best)
            if np.isfinite(d).any():
                best, found_any = min(best, float(d[np.isfinite(d)].min())), True
            continue
        im_idx, near_idx = np.flatnonzero(image), np.flatnonzero(near)
        found = cKDTree(pos[near_idx]).sparse_distance_matrix(
            cKDTree(pos[im_idx] + shift), max_distance=best, output_type="ndarray")
        if len(found):
            same_grain = gid[near_idx[found["i"]]] == gid[im_idx[found["j"]]]
            d = found["v"][same_grain if same else ~same_grain]
            if len(d):
                best, found_any = min(best, float(d.min())), True
    return best if found_any else None


def translation_maps_crystal(cell, basis, species, f, tol_A: float) -> bool:
    """True when moving the infinite crystal by the crystal fraction f (a vector in units of the
    cell rows) puts every site onto a site of the same species, up to tol_A."""
    basis = np.asarray(basis, dtype=float).reshape(-1, 3)
    cell = np.asarray(cell, dtype=float)
    species = list(species)
    for i in range(len(basis)):
        d = basis[i] + np.asarray(f, dtype=float) - basis          # to every site, in fractions
        d -= np.round(d)
        miss = np.linalg.norm(d @ cell, axis=1)
        ok = [j for j in range(len(basis)) if species[j] == species[i]]
        if not (miss[ok] <= tol_A).any():
            return False
    return True


def grain_layout_continues(desc: dict) -> list:
    """Per axis: does the arrangement of the grains repeat when the box is repeated along that
    axis? One grain: yes. Bicrystal: the boundary plane is normal to x and the two grains meet
    again across the x faces, so x no, y and z yes. Layered: x and y when a layer has one grain,
    z when there is one layer. Voronoi3d with more than one grain: no."""
    kind = desc["kind"]
    if len(desc["grains"]) == 1:
        return [True, True, True]
    if kind == "bicrystal":
        return [False, True, True]
    if kind == "layered":
        one = len(desc["layers"][0]["grains"]) == 1
        return [one, one, len(desc["layers"]) == 1]
    return [False, False, False]


def missing_atoms_at_faces(desc: dict, pos, grain_id, species, axes) -> dict:
    """Per axis of `axes` (0, 1, 2): how many atoms the structure lacks at the box faces, as a
    periodic box would need them. For each grain, the ideal lattice sites just outside a face
    (within one d_nn) are moved by the box edge to the other face. Each of them needs an atom of
    the same grain and species within 0.05 d_nn there, or, in a structure of several grains, an
    atom of another grain within min_dist + 0.05 d_nn (the atom was removed at a grain
    boundary). Sites within 0.05 d_nn of a box edge on the other axes are left out: the crystal
    can end there by a hair. Returns {axis: number of sites without an atom}."""
    from scipy.spatial import cKDTree

    pos = np.asarray(pos, dtype=float)
    grain_id = np.asarray(grain_id)
    species = np.asarray(species)
    box = np.asarray(desc["box_A"], dtype=float)
    cell, basis, spec = lattice_arrays(desc["lattice"])
    names = sorted(set(spec))
    sp_index = np.array([names.index(x) for x in spec], dtype=np.int64)
    d_nn = nearest_neighbour_distance(cell, basis)
    tol = (1.0 - SEAM_FRACTION) * d_nn
    reach = d_nn
    by_id = {g["grain_id"]: g for g in desc["grains"]}
    three_d = desc["kind"] == "voronoi3d"
    several = len(desc["grains"]) > 1
    everything = cKDTree(pos) if several and len(pos) else None
    out = {a: 0 for a in axes}
    for lay in desc["layers"]:
        ids = list(lay["grains"])
        z0, z1 = float(lay["z0_A"]), float(lay["z1_A"])
        seeds = np.array([by_id[i]["seed_A"] for i in ids], dtype=float)
        lo3 = np.array([0.0, 0.0, z0])
        hi3 = np.array([box[0], box[1], z1])
        for k, gid in enumerate(ids):
            R = quat_to_matrix(by_id[gid]["quat"])
            own = {}
            region = region_keep(box, z0, z1, seeds, k, three_d)
            for a in axes:
                lat_axes = [b for b in range(3) if b != a]
                for side in (+1, -1):
                    lo, hi = lo3.copy(), hi3.copy()
                    if side > 0:
                        lo[a], hi[a] = hi3[a] - EPS, hi3[a] + reach
                    else:
                        lo[a], hi[a] = lo3[a] - reach, lo3[a] - EPS

                    def keep(p, a=a, lo=lo, hi=hi, lat_axes=lat_axes):
                        m = (p[:, a] >= lo[a]) & (p[:, a] < hi[a])
                        for b in lat_axes:
                            m &= in_halfopen(p[:, b], lo3[b], hi3[b])
                        return m

                    sites, bi = fill_region(cell, basis, R, by_id[gid]["origin_A"], lo, hi, keep)
                    if not len(sites):
                        continue
                    image = sites.copy()
                    image[:, a] -= side * box[a]
                    inner = np.ones(len(image), dtype=bool)
                    for b in lat_axes:
                        inner &= (image[:, b] >= lo3[b] + tol) & (image[:, b] < hi3[b] - tol)
                    image, bi = image[inner], bi[inner]
                    if len(image) and several:
                        probe = image.copy()                  # on the edge, a float may fall out
                        probe[:, a] = np.clip(probe[:, a], lo3[a], hi3[a] - 1e-3)
                        mine = region(probe)
                        image, bi = image[mine], bi[mine]
                    for spi in np.unique(bi) if len(image) else []:
                        pts = image[bi == spi]
                        el = int(sp_index[spi])               # sites of one element share a tree
                        if el not in own:
                            sel = (grain_id == gid) & (species == el)
                            own[el] = cKDTree(pos[sel]) if sel.any() else None
                        d = np.full(len(pts), np.inf) if own[el] is None else own[el].query(pts)[0]
                        gone = d > tol
                        if gone.any() and everything is not None:
                            near = everything.query_ball_point(pts[gone], float(desc["min_dist_A"]) + tol)
                            excused = [bool(np.any(grain_id[n] != gid)) for n in near]
                            gone[np.flatnonzero(gone)[excused]] = False
                        out[a] += int(gone.sum())
    return out


def crystal_continuity(desc: dict, pos=None, grain_id=None, species=None) -> list:
    """Per axis: does the structure continue across the box faces on that axis? Three entries:
    None for yes, "grains" when the arrangement of the grains does not repeat (see
    grain_layout_continues), "crystal" when a grain does not: moving its crystal by the box edge
    must put each site onto a site of the same species (within 5 % of d_nn), "atoms" when atoms
    are missing at the faces (missing_atoms_at_faces). The last test runs only when pos,
    grain_id and species (the atoms of the build) are given."""
    box = np.asarray(desc["box_A"], dtype=float)
    cell, basis, species_of_site = lattice_arrays(desc["lattice"])
    tol = (1.0 - SEAM_FRACTION) * nearest_neighbour_distance(cell, basis)
    inv = np.linalg.inv(cell.T)
    out = ["grains" if not ok else None for ok in grain_layout_continues(desc)]
    for g in desc["grains"]:
        R = quat_to_matrix(g["quat"])
        for a in range(3):
            if out[a] is None:
                t = np.zeros(3)
                t[a] = box[a]
                if not translation_maps_crystal(cell, basis, species_of_site, inv @ (R.T @ t), tol):
                    out[a] = "crystal"
    if pos is not None:
        todo = [a for a in range(3) if out[a] is None]
        for a, n in missing_atoms_at_faces(desc, pos, grain_id, species, todo).items():
            if n:
                out[a] = "atoms"
    return out


def periodicity(pos, box, min_dist: float, d_nn: float, breaks=None, grain_id=None) -> dict:
    """Which axes of the box can be read as periodic. An axis counts as periodic when the
    smallest distance across its two faces, with all periodic axes repeated together, is at
    least 0.95 d_nn (the crystal's nearest-neighbour distance) and at least min_dist - 1e-3,
    and when `breaks` (per axis: None, or why the crystal does not continue there, see
    crystal_continuity) is None for it. breaks=None leaves out that test.
    With grain_id (per atom), 0.95 d_nn holds for pairs of one grain only: two atoms of
    different grains across a face need min_dist - 1e-3, as they do inside the box.
    Returns pbc (3 bools), periodic (all three), seam_distance_A per axis (that axis alone),
    min_seam_distance_A (all three axes repeated: what a box periodic in every direction
    would see), nn_distance_A, seam_search_radius_A (only with atoms: a distance of None
    means no pair across the faces is closer than this, so the distance is more than it), distance_limit_A (and distance_limit_other_grain_A with
    grain_id), continues (per axis, when `breaks` is given), break_reason (the axes where it
    does not, with the reason) and note (one line, ASCII)."""
    limit = max(SEAM_FRACTION * float(d_nn), float(min_dist) - 1e-3)
    limit_other = float(min_dist) - 1e-3
    reach = 2.0 * max(float(d_nn), float(min_dist))
    breaks_given = breaks is not None
    breaks = list(breaks) if breaks_given else [None, None, None]
    grains = grain_id is not None and len(np.unique(grain_id)) > 1

    def too_close(axes):
        """The smallest distance over all pairs, and whether a pair is below its limit."""
        low = seam_distance(pos, box, axes, reach)
        if low is None or not grains:
            return low, low is not None and low < limit
        same = seam_distance(pos, box, axes, reach, grain_id, True)
        other = seam_distance(pos, box, axes, reach, grain_id, False)
        return low, (same is not None and same < limit) or (other is not None and other < limit_other)

    single = [too_close([a]) for a in range(3)]
    close = [s[1] for s in single]
    single = [s[0] for s in single]
    has_atoms = len(pos) > 0                # a distance of None with atoms: nothing within reach
    axes = [a for a in range(3) if has_atoms and not close[a] and breaks[a] is None]
    while axes:
        joint, joint_close = too_close(axes)
        if joint is None or not joint_close:
            break
        # a corner image is too close: drop the axis with the smallest distance
        axes.remove(min(axes, key=lambda a: float("inf") if single[a] is None else single[a]))
    pbc = [a in axes for a in range(3)]
    out = {"pbc": pbc, "periodic": all(pbc),
           "seam_distance_A": {AXIS_NAMES[a]: single[a] for a in range(3)},
           "min_seam_distance_A": seam_distance(pos, box, [0, 1, 2], reach),
           "nn_distance_A": float(d_nn), "distance_limit_A": limit,
           "distance_too_small": {AXIS_NAMES[a]: bool(close[a]) for a in range(3)}}
    if has_atoms:
        out["seam_search_radius_A"] = reach
    if grains:
        out["distance_limit_other_grain_A"] = limit_other
    if breaks_given:
        out["continues"] = {AXIS_NAMES[a]: breaks[a] is None for a in range(3)}
        out["break_reason"] = {AXIS_NAMES[a]: breaks[a] for a in range(3) if breaks[a]}
    out["note"] = periodicity_note(out)
    return out


def periodicity_note(per: dict) -> str:
    """One line for the screen and the comment line of structure.lmp. Plain ASCII."""
    no = " ".join(AXIS_NAMES[a] for a in range(3) if not per["pbc"][a])
    dist = per.get("min_seam_distance_A")
    if dist is not None:
        dist_text = f"{dist:.2f} A"
    elif per.get("seam_search_radius_A") is not None:
        dist_text = f"more than {per['seam_search_radius_A']:.2f} A"
    else:
        dist_text = "no atoms"
    if per["periodic"]:
        return f"periodic in x y z, smallest distance across the faces {dist_text}"
    boundary = " ".join("p" if p else "s" for p in per["pbc"])
    breaks = per.get("break_reason") or {}
    seam = per.get("seam_distance_A") or {}
    limit = per.get("distance_limit_A", 0.0)
    small = per.get("distance_too_small") or {
        a: seam.get(a) is not None and seam[a] < limit for a in AXIS_NAMES}
    close = [a for a in AXIS_NAMES if a in no and (a not in breaks or small.get(a))]
    if dist_text == "no atoms":
        why = "the structure has no atoms"
    elif close or not breaks:
        why = (f"across the faces atoms are as close as {dist_text} "
               f"(nearest neighbours {per['nn_distance_A']:.2f} A)")
    else:
        why = f"smallest distance across the faces {dist_text}"
    for reason, text in (("crystal", "the crystal"), ("grains", "the grains")):
        broken = " ".join(a for a in AXIS_NAMES if breaks.get(a) == reason and a not in close)
        if broken:
            why += f"; {text} do{'es' if reason == 'crystal' else ''} not continue across the {broken} faces"
    missing = " ".join(a for a in AXIS_NAMES if breaks.get(a) == "atoms" and a not in close)
    if missing:
        why += f"; atoms are missing at the {missing} faces"
    return f"NOT periodic in {no}: {why}. LAMMPS: boundary {boundary} (s = shrink-wrapped)"


def kabsch(src, dst) -> np.ndarray:
    """Rotation T that minimises sum |T src_i - dst_i|^2 (Kabsch, Acta Cryst. A 32, 922, 1976)."""
    H = np.asarray(src).T @ np.asarray(dst)
    U, _, Vt = np.linalg.svd(H)
    d = 1.0 if np.linalg.det(Vt.T @ U.T) > 0 else -1.0
    return Vt.T @ np.diag([1.0, 1.0, d]) @ U.T


def _triad(u, v) -> np.ndarray:
    """Columns: orthonormal right-handed frame built from u and v (u first)."""
    e1 = u / np.linalg.norm(u)
    e3 = np.cross(u, v)
    e3 = e3 / np.linalg.norm(e3)
    return np.stack([e1, np.cross(e3, e1), e3], axis=1)


def _refine(V, VL, C, CL, T, d_nn: float, rounds: int = 3):
    """Kabsch refinement of T: match each measured vector to the nearest rotated crystal
    vector with the same label, refit, repeat. Returns (T or None, matched count, rms)."""
    from scipy.spatial import cKDTree

    n_used, rms = 0, float("inf")
    for _ in range(rounds):
        dist, j = cKDTree(_lift(C @ T.T, CL)).query(_lift(V, VL))
        ok = dist < 0.25 * d_nn
        n_used = int(ok.sum())
        if n_used < 3 or np.linalg.matrix_rank(V[ok], tol=1e-3) < 3:
            return None, n_used, rms
        T = kabsch(C[j[ok]], V[ok])
    dist, _ = cKDTree(_lift(C @ T.T, CL)).query(_lift(V, VL))
    ok = dist < 0.25 * d_nn
    n_used = int(ok.sum())
    rms = float(np.sqrt(np.mean(dist[ok] ** 2))) if n_used else float("inf")
    return T, n_used, rms


def index_rotation(V, VL, C, CL, d_nn: float):
    """Rotation T (crystal -> lab) that maps the crystal neighbour vectors C (pair labels
    CL) onto the measured vectors V (pair labels VL), found without any stated
    orientation.

    Two short, non-collinear measured vectors m1, m2 are paired with every crystal pair
    (c1, c2) of the same labels, the same lengths and the same angle; each pairing gives
    a candidate rotation, scored by the number of measured vectors it matches. The best
    candidates are refined (Kabsch), and the one that matches most vectors with the
    smallest rms residual wins. Returns None when no candidate exists."""
    from scipy.spatial import cKDTree

    V = np.asarray(V, dtype=float)
    VL = np.asarray(VL, dtype=np.int64)
    tol = 0.05 * d_nn
    Clen = np.linalg.norm(C, axis=1)
    L = np.linalg.norm(V, axis=1)
    # only vectors whose length is a crystal neighbour length of the same label
    same = VL[:, None] == CL[None, :]
    fits = np.min(np.where(same, np.abs(L[:, None] - Clen[None, :]), np.inf), axis=1) < tol
    V, VL, L = V[fits], VL[fits], L[fits]
    if len(V) < 3:
        return None
    pick = np.unique(np.linspace(0, len(V) - 1, min(len(V), 400)).astype(int))
    sample = _lift(V[pick], VL[pick])
    cands = []
    # three starting vectors spread over the list, so one bad atom cannot decide
    for start in np.unique(np.linspace(0, len(V) - 1, 3).astype(int)):
        m1 = V[start]
        m2, l2 = None, None
        for i in np.argsort(L, kind="stable"):
            if np.linalg.norm(np.cross(m1, V[i])) > 0.3 * L[start] * L[i]:
                m2, l2 = V[i], VL[i]
                break
        if m2 is None:
            continue
        cos_m = float(m1 @ m2) / (np.linalg.norm(m1) * np.linalg.norm(m2))
        c1s = np.flatnonzero((np.abs(Clen - np.linalg.norm(m1)) < tol) & (CL == VL[start]))
        c2s = np.flatnonzero((np.abs(Clen - np.linalg.norm(m2)) < tol) & (CL == l2))
        Tm = _triad(m1, m2)
        for i in c1s:
            for j in c2s:
                cos_c = float(C[i] @ C[j]) / (Clen[i] * Clen[j])
                if abs(cos_c - cos_m) > 0.03 or np.linalg.norm(np.cross(C[i], C[j])) < 1e-6:
                    continue
                T = Tm @ _triad(C[i], C[j]).T
                d, _ = cKDTree(_lift(C @ T.T, CL)).query(sample)
                cands.append((int(np.sum(d < 0.15 * d_nn)), len(cands), T))
    if not cands:
        return None
    cands.sort(key=lambda t: (-t[0], t[1]))
    best, best_key = None, None
    for score, _, T in cands[:12]:
        T, n_used, rms = _refine(V, VL, C, CL, T, d_nn)
        if T is None:
            continue
        key = (-n_used, round(rms, 6))
        if best_key is None or key < best_key:
            best, best_key = T, key
    return best


def measure_orientations(pos, gid, lat: dict, stated: dict, max_atoms: int = 600,
                         tree=None, species=None) -> dict:
    """Orientation of each grain measured from the atom positions alone.

    For atoms well inside a grain (no atom of another grain within 1.5 cutoffs) the
    vectors to neighbours of the same grain are collected, each labelled by the species
    of its two atoms. A first rotation is indexed from these vectors alone
    (index_rotation; the stated orientation is not used), then each vector is matched
    to the nearest rotated crystal neighbour vector with the same label and the rotation
    is refitted (Kabsch), three times. Only after the fit is the result compared with
    the stated quaternion: the misorientation is the smallest rotation angle over the
    proper rotations that leave the labelled neighbour-vector set unchanged
    (vector_set_rotations).
    species: per atom the index into the sorted species names (build()'s numbering);
    None treats all atoms as one species.
    stated: {grain_id: quat}. Returns {grain_id: {quat, misorientation_deg, n_vectors}}.
    """
    from scipy.spatial import cKDTree

    cell, basis, lat_species = lattice_arrays(lat)
    d_nn = nearest_neighbour_distance(cell, basis)
    if species is None:
        site_lab = np.zeros(len(basis), np.int64)
        atom_lab = np.zeros(len(pos), np.int64)
    else:
        site_lab = site_labels(lat_species)
        atom_lab = np.asarray(species, dtype=np.int64)
    K = int(site_lab.max()) + 1
    C, CL, cutoff = neighbour_vectors(cell, basis, d_nn, site_lab)
    ops = vector_set_rotations(lat, C, CL)
    tree = tree or cKDTree(pos)
    out = {}
    for g, q in sorted(stated.items()):
        idx = np.flatnonzero(gid == g)
        if len(idx) == 0:
            out[g] = {"quat": None, "misorientation_deg": None, "n_vectors": 0}
            continue
        cand = idx[np.unique(np.linspace(0, len(idx) - 1, min(len(idx), 2 * max_atoms)).astype(int))]
        # well inside: the nearest atom of another grain is more than 1.5 cutoffs away
        k_far = int(min(len(pos), max(8, 1.5 * len(C) * (1.5 * cutoff / d_nn) ** 3)))
        dist, nb = tree.query(pos[cand], k=k_far, distance_upper_bound=1.5 * cutoff)
        gid_ext = np.append(gid, g)
        inside = cand[np.all(gid_ext[nb] == g, axis=1)]
        if len(inside) < 20:
            inside = cand
        inside = inside[np.unique(np.linspace(0, len(inside) - 1, min(len(inside), max_atoms)).astype(int))]
        dist, nb = tree.query(pos[inside], k=min(len(pos), len(C) + 2),
                              distance_upper_bound=cutoff + 0.05 * d_nn)
        ok = (nb < len(pos)) & (dist > 1e-8)
        ok &= gid_ext[np.where(nb < len(pos), nb, len(pos))] == g
        if not ok.any():
            out[g] = {"quat": None, "misorientation_deg": None, "n_vectors": 0}
            continue
        src = np.repeat(inside[:, None], nb.shape[1], axis=1)[ok]
        V = pos[nb[ok]] - pos[src]
        VL = atom_lab[src] * K + atom_lab[nb[ok]]
        R = quat_to_matrix(q)
        T = index_rotation(V, VL, C, CL, d_nn)
        n_used = 0
        if T is not None:
            T, n_used, _ = _refine(V, VL, C, CL, T, d_nn)
        if T is None:
            out[g] = {"quat": None, "misorientation_deg": None, "n_vectors": n_used}
            continue
        angle = min(rotation_angle_deg(T.T @ R @ S) for S in ops)
        out[g] = {"quat": [float(v) for v in matrix_to_quat(T)], "misorientation_deg": float(angle),
                  "n_vectors": n_used}
    return out


def misorientation_deg(qa, qb, lat: dict) -> float:
    """Smallest rotation angle between two orientations over the point group."""
    Ra, Rb = quat_to_matrix(qa), quat_to_matrix(qb)
    return float(min(rotation_angle_deg(Ra.T @ Rb @ S) for S in point_group_cartesian(lat)))


DENSITY_RAMP_DNN = 3.0         # ramp width of the density window, in nearest-neighbour distances


def _ramp(t):
    t = np.clip(t, 0.0, 1.0)
    return np.sin(0.5 * np.pi * t) ** 2


def density_ratio(pos, box, n0: float, d_nn: float) -> float:
    """Atoms per crystal number density and volume, counted with a smooth window.

    Each atom is weighted by w(x) w(y) w(z), where w rises from 0 at a box face to 1 at
    the distance r = 3 d_nn (sin² ramp; r at most half the edge). The ratio is the
    weight sum over n0 times the window's integral, prod(L - r). A plain count N/(n0 V)
    depends on where the lattice planes meet the faces: an edge that is not a whole
    number of plane spacings holds one plane more, up to d/L per axis (6 % for Au in a
    40 Å box). The smooth window removes most of that surface term (measured on fcc,
    hcp, wurtzite and monoclinic cells in random orientations: at most 0.4 % for edges
    from 16 Å on, 0.8 % at 12 Å, 0.1 % from 30 Å on; several % below 10 Å), so the
    ratio measures missing and extra atoms inside the box."""
    pos = np.asarray(pos, dtype=float).reshape(-1, 3)
    box = np.asarray(box, dtype=float)
    w = np.ones(len(pos))
    volume = 1.0
    for a in range(3):
        r = min(DENSITY_RAMP_DNN * d_nn, box[a] / 2.0)
        x = pos[:, a]
        w *= _ramp(x / r) * _ramp((box[a] - x) / r)
        volume *= box[a] - r
    return float(w.sum() / (n0 * volume))


def evaluate(pos, gid, desc: dict, n_requested: int, species=None) -> dict:
    """The four check values of a structure against its description. species: per atom
    the index into the sorted species names (needed for compounds; see
    measure_orientations)."""
    from scipy.spatial import cKDTree

    lat = desc["lattice"]
    cell, basis, _ = lattice_arrays(lat)
    n0 = len(basis) / abs(np.linalg.det(cell))
    box = np.asarray(desc["box_A"], dtype=float)
    tree = cKDTree(pos) if len(pos) else None
    if len(pos) >= 2:
        d, _ = tree.query(pos, k=2)
        dmin = float(d[:, 1].min())
    else:
        dmin = float("nan")
    density = density_ratio(pos, box, n0, nearest_neighbour_distance(cell, basis))
    density_raw = float(len(pos) / (n0 * float(np.prod(box))))
    present = sorted(int(g) for g in np.unique(gid))
    stated = {g["grain_id"]: g["quat"] for g in desc["grains"]}
    orient = (measure_orientations(pos, gid, lat, stated, tree=tree, species=species)
              if len(pos) else {})
    values = [o["misorientation_deg"] for o in orient.values() if o["misorientation_deg"] is not None]
    missing = [g for g, o in orient.items() if o["misorientation_deg"] is None and g in present]
    if missing:
        values.append(UNMEASURED_DEG)          # a grain with atoms but no measurement fails
    return {
        "min_distance_A": dmin,
        "density_ratio": density,
        "density_ratio_plain": density_raw,
        "n_grains": len(present),
        "n_grains_requested": int(n_requested),
        "orientation_back_deg": max(values) if values else None,
        "orientation_unmeasured": missing,
        "orientations": {str(g): o for g, o in orient.items()},
    }


# ── files ──────────────────────────────────────────────────────────────────

PBC_TESTED_KEY = "atoms_kit_pbc_tested"


def extxyz_text(pos, species_names, sp, gid, layer, box, pbc=(False, False, False),
                pbc_tested=False) -> str:
    """Extended XYZ: cell = box, pbc per axis (default false), species, pos, grain_id, layer.
    pbc_tested=True adds the key atoms_kit_pbc_tested=T to the comment line: the pbc flags
    are the result of `periodicity`. Without it they are only a default (older versions wrote
    F F F into every file) and a reader must not take an F for a verdict."""
    Lx, Ly, Lz = (float(v) for v in box)
    flags = " ".join("T" if p else "F" for p in pbc)
    mark = f" {PBC_TESTED_KEY}=T" if pbc_tested else ""
    head = (f'{len(pos)}\nLattice="{Lx:.7f} 0.0 0.0 0.0 {Ly:.7f} 0.0 0.0 0.0 {Lz:.7f}" '
            f'Properties=species:S:1:pos:R:3:grain_id:I:1:layer:I:1 pbc="{flags}"{mark}\n')
    names = np.asarray(species_names, dtype=object)[sp]
    lines = ["%s %.7f %.7f %.7f %d %d" % row for row in
             zip(names, pos[:, 0], pos[:, 1], pos[:, 2], gid.tolist(), layer.tolist())]
    return head + "\n".join(lines) + ("\n" if lines else "")


def lmp_title(builder: str, note: str, limit: int = 240) -> str:
    """Comment line of a LAMMPS data file: the builder, how atom ids are numbered and the
    periodicity note. LAMMPS reads at most 255 characters of its first line; when the full
    line is longer than `limit`, the note alone is used so that its LAMMPS setting is kept."""
    title = f"atoms-kit {builder}, atom id = extxyz index + 1. {note}"
    return title if len(title) <= limit else note


def lmp_text(pos, species_names, sp, box, title="atoms-kit structure") -> str:
    """LAMMPS data file, atom_style atomic. Types by element symbol in alphabetical order
    (species_names must be sorted); atom id = index + 1."""
    from ase.data import atomic_masses, atomic_numbers

    Lx, Ly, Lz = (float(v) for v in box)
    out = io.StringIO()
    out.write(f"# {title}\n\n{len(pos)} atoms\n{len(species_names)} atom types\n\n")
    out.write(f"0.0 {Lx:.7f} xlo xhi\n0.0 {Ly:.7f} ylo yhi\n0.0 {Lz:.7f} zlo zhi\n\nMasses\n\n")
    for t, s in enumerate(species_names, start=1):
        out.write(f"{t} {float(atomic_masses[atomic_numbers[s]]):.6f} # {s}\n")
    out.write("\nAtoms # atomic\n\n")
    ids = np.arange(1, len(pos) + 1)
    types = np.asarray(sp) + 1
    lines = ["%d %d %.7f %.7f %.7f" % row for row in
             zip(ids.tolist(), types.tolist(), pos[:, 0], pos[:, 1], pos[:, 2])]
    out.write("\n".join(lines) + ("\n" if lines else ""))
    return out.getvalue()


def read_extxyz(path) -> dict:
    """Read one frame of extended XYZ with the Lattice and Properties keys."""
    import re
    import shlex

    with open(path, encoding="utf-8") as fh:
        n = int(fh.readline().split()[0])
        comment = fh.readline()
        rows = [fh.readline().split() for _ in range(n)]
    kv = {}
    for m in re.finditer(r'(\w+)=("[^"]*"|\S+)', comment):
        kv[m.group(1)] = m.group(2).strip('"')
    props = kv.get("Properties", "species:S:1:pos:R:3").split(":")
    cols, c = {}, 0
    for i in range(0, len(props), 3):
        name, kind, width = props[i], props[i + 1], int(props[i + 2])
        cols[name] = (c, kind, width)
        c += width
    out = {"n": n}
    for name, (start, kind, width) in cols.items():
        vals = [r[start:start + width] for r in rows]
        if kind == "S":
            out[name] = [v[0] for v in vals]
        elif kind == "R":
            arr = np.array(vals, dtype=float)
            out[name] = arr if width > 1 else arr[:, 0]
        elif kind == "I":
            arr = np.array(vals, dtype=np.int64)
            out[name] = arr if width > 1 else arr[:, 0]
        else:
            out[name] = [v[0] in ("T", "True", "1") for v in vals]
    if "Lattice" in kv:
        out["cell"] = np.array(shlex.split(kv["Lattice"]), dtype=float).reshape(3, 3)
    out["pbc"] = kv.get("pbc", "F F F")
    out["pbc_tested"] = kv.get(PBC_TESTED_KEY) in ("T", "True", "true", "1")
    return out


def read_lmp(path) -> dict:
    """Read a LAMMPS data file with atom_style atomic (orthogonal box). Species come from
    the '# El' comments of the Masses section."""
    with open(path, encoding="utf-8") as fh:
        lines = fh.read().splitlines()
    n = None
    box = [0.0, 0.0, 0.0]
    lo = [0.0, 0.0, 0.0]
    masses = {}
    section = None
    atoms = []
    for line in lines[1:]:
        body = line.split("#")[0].strip()
        if not line.strip():
            continue
        head = body.split()
        if body.endswith("atoms") and len(head) == 2:
            n = int(head[0])
        elif len(head) == 4 and head[2:] in (["xlo", "xhi"], ["ylo", "yhi"], ["zlo", "zhi"]):
            a = "xyz".index(head[2][0])
            lo[a] = float(head[0])
            box[a] = float(head[1]) - float(head[0])
        elif head and head[0] in ("Masses", "Atoms", "Velocities"):
            section = head[0]
        elif section == "Masses" and head:
            el = line.split("#")[1].strip() if "#" in line else None
            masses[int(head[0])] = el
        elif section == "Atoms" and head:
            atoms.append([float(v) for v in head[:5]])
    arr = np.array(atoms, dtype=float).reshape(-1, 5)
    order = np.argsort(arr[:, 0], kind="stable")
    arr = arr[order]
    types = arr[:, 1].astype(int)
    if n is not None and n != len(arr):
        raise ValueError(f"{path}: header says {n} atoms, found {len(arr)}")
    return {"id": arr[:, 0].astype(np.int64), "type": types,
            "pos": arr[:, 2:5] - np.array(lo), "box": box, "lo": lo,
            "species": [masses.get(t) or f"X{t}" for t in types], "type_species": masses}
