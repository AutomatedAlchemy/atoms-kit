#!/usr/bin/env python3
"""atoms-kit: atomic structures with a known orientation for every grain.

Builds single crystals, bicrystals and polycrystals (layered 2D Voronoi or 3D Voronoi)
from an element or a CIF file. Each build is a run folder (simrun) with structure.extxyz,
structure.lmp, grains.json and truth.json; em-kit and lammps-kit read these runs.

This file is standard library only, Python 3.9+. The work happens in worker.py and
atoms_core.py under the engine python `atoms-python` (numpy, scipy, ase, spglib).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve()
SCRIPT_DIR = SCRIPT_PATH.parent
KIT_VERSION = "0.2.0"
PACKAGE = "atoms_kit"
SKILL_NAME = "atoms-kit"
SKILL_DIR = Path.home() / ".claude" / "skills" / SKILL_NAME
SKILL_FILE = SKILL_DIR / "SKILL.md"
VENV_DIR = Path.home() / ".local" / "share" / "atoms-kit" / "venv"
ENGINE_REQUIREMENTS = SCRIPT_DIR / "requirements-engine.txt"

METADATA = {
    "name": "atoms-kit",
    "capability": "simulation",
    "domain": "atomistic",
    "desktop_file": "atoms-kit.desktop",
    "icon": "applications-science",
    "desc": "Atomic structures with a known orientation for every grain: crystal blocks from an "
            "element or a CIF, oriented single crystals, tilt/twist bicrystals, layered and 3D "
            "Voronoi polycrystals; writes extxyz with grain_id/layer, LAMMPS data, grains.json and "
            "truth.json, and checks distances, density and each grain's orientation.",
    "terminal": True,
    "args": [],
    "tags": ["CLI"],
    "alias": "atoms-kit",
    "skill_name": SKILL_NAME,
}

CMD = "atoms-kit"

SKILL_MD_CONTENT = f'''---
name: {SKILL_NAME}
description: Build atomic structures with a known orientation for every grain - a crystal block of an element (fcc, bcc, hcp, diamond) or from a CIF file (also fetched by reference through cifsearch), one grain in a given orientation (quaternion, zone axis along the beam, rotation about z), a twist or tilt bicrystal, a layered polycrystal (2D Voronoi grains per layer, the em-kit specimen with a scan grid) or a 3D Voronoi polycrystal. Writes structure.extxyz (grain_id and layer per atom), a LAMMPS data file, grains.json and truth.json, and checks the smallest distance, the density, the grain count and each grain's orientation measured back from the atoms. Also reports which grains lie under a beam position and converts between extxyz, LAMMPS data, CIF, POSCAR and xyz. Use when the user asks "build a gold polycrystal", "make a bicrystal with a 2 degree tilt", "Au along [112]", "a specimen for em-kit", "which grain is under this scan position", "convert this extxyz to LAMMPS data"; German "Polykristall bauen", "Bikristall mit 2 Grad Verdrehung", "Gold in [112]-Orientierung", "Probe für em-kit bauen", "welches Korn liegt unter diesem Rasterpunkt", "Struktur in LAMMPS-Daten umwandeln", "Kristallblock aus einer CIF bauen", "Korngrenze bauen", "Einkristall orientieren". NOT for relaxing structures or MD (lammps-kit), NOT for diffraction (em-kit), NOT for finding a CIF (cifsearch), NOT for surface slabs with vacuum, nanoparticles, molecules, amorphous structures, dislocations or vacancies (ASE or Atomsk).
---

# atoms-kit - atomic structures with known grain orientations

The commands below use the `atoms-kit` alias (`python3 main.py --install` creates it in
the interactive shell). Without the alias, run `python3 main.py` from the kit's folder.
Lengths are in Å. The beam runs along +z, z = 0 is the entrance
surface. A quaternion is (w, x, y, z), crystal -> lab, w >= 0.

What it can't build:

- Surface slabs with vacuum, nanoparticles and molecules (use ASE).
- Dislocations, vacancies and other point defects (use Atomsk). Grain boundaries are the only
  defects this kit makes.
- Amorphous structures (melt and quench a crystal in a molecular dynamics run).
- Bicrystals and polycrystals of a compound. They take one element (use Atomsk).
- Random alloys. If a CIF puts two elements on one site, only one of them is built, and a site
  that is partly empty is filled completely. All checks still pass.
- Periodic polycrystals (see Outputs and checks).

A CIF that lists its symmetry operations (`x, y, z` and so on) is read as written. Without that
list the kit uses the setting the file states: `:1` or `:2` after the symbol, `:H` or `:R` for an
R group, or the items for setting, IT coordinate system code and Hall symbol. It refuses the file
when the setting is open: two origin choices without `:1` or `:2`, an R group whose cell is neither
hexagonal nor rhombohedral, a symbol for a non-standard axis setting (`P c m n`), a symbol that is
no name of the numbered group, two different numbers, or a Hall symbol it cannot read. It also
compares the atoms with `_cell_formula_units_Z` and the formula sum. An element symbol in
capitals (`SI`) is refused, because ASE would read it as sulphur. A file with only atom labels is
refused when a label such as `HO1` can mean two elements and the formula sum does not decide.
Each message says what to add. This holds for `from-cif`, `--cif`, `info` and `convert`.

## Commands

```bash
{CMD} doctor
{CMD} setup-venv
{CMD} bulk --element Au --size 4 4 4
{CMD} bulk --element Mg --size 4 4 3
{CMD} bulk --element Fe --a 2.8665 --box 28.665 28.665 28.665
{CMD} from-cif my_structure.cif --size 3 3 2
{CMD} from-cif my_structure.cif --box 20.83 22.22 20.85 --zone 1 0 0
{CMD} orient --element Au --zone 1 1 2 --box 60.58 61.24 39.97
{CMD} orient --element Au --rotate-z 17 --box 40 40 20.4
{CMD} orient --element Au --quat 0.9659258 0 0.2588190 0 --box 40 40.8 40
{CMD} orient --from last --zone 1 1 0 --x 0 0 1 --box 40.79 40.38 40.38
{CMD} bicrystal --element Au --box 224 224 100 --theta 2 --axis z --seed 1
{CMD} bicrystal --element Au --box 122.38 61.2 61.19 --theta 10 --axis x --quat0 1 0 0 0
# the next specimen follows arXiv:2612.06060, Table S2 (12 grains, 10 nm per layer, 10 A step)
{CMD} polycrystal --mode layered --element Au --layers 2 --thickness-nm 10 --grains 12 --scan 16x16 --step 10 --margin 48 --seed 1
{CMD} polycrystal --mode layered --element Au --layers 3 --thickness-nm 5 8 5 --grains 6 --side 150 --seed 2
{CMD} polycrystal --mode voronoi3d --element Au --box 100 100 100 --grains 8 --seed 1
{CMD} info last
{CMD} info last --at 50 50
{CMD} convert last -o ./structure.cif
{CMD} runs
{CMD} status last
{CMD} collect last
```

`from-cif REF|PATH`: REF such as `cod:1559964` is fetched with cifsearch
(`cifsearch get REF -o DIR --json`, network; needs `ATOMS_KIT_CIFSEARCH` or `cifsearch`
on PATH); PATH is a local CIF file and needs neither.

`setup-venv` creates the engine python (numpy, scipy, ase, spglib) at
`~/.local/share/atoms-kit/venv`. The engine is `ATOMS_KIT_PYTHON` if set, else that venv.
`doctor` says which one it found.

Options of every builder: `--min-dist auto|Å` (default auto = min(2.0, 0.7 × nearest-
neighbour distance)), `--no-lmp` (skip structure.lmp), `--yes` (needed above 5 million
atoms; the estimated count is printed first), `--json`, `--name NAME`, `--detach`.
`--a` sets the lattice constant; without it the value is ASE's reference state and
the result says which value was used. `--structure fcc|bcc|hcp|diamond`, `--c` for hcp.

- `bulk` keeps the crystal's own axes. `--size NX NY NZ` gives the box
  NX·a1x × NY·a2y × NZ·a3z (for hexagonal cells the orthogonal box of that size).
- Single grains start their lattice at the box corner. Any box edge works: the density
  check weights atoms near the faces down (see Outputs and checks), so a box edge that
  is not a whole number of plane spacings does not fail it.
- `orient` fills `--box` with one grain: `--quat W X Y Z`, or `--zone U V W` (the
  direction [uvw] along +z) with `--x H K L` (direction along +x; without it the
  shortest lattice direction normal to the zone is used and reported), or
  `--rotate-z DEG`. An `--x` that is not normal to the zone is projected onto the
  plane normal to it, and the result names the projected direction. `--shift X Y Z`
  moves the lattice origin (default 0 0 0).
  The lattice comes from `--element`, `--cif PATH` or `--from RUN` (an atoms-kit run).
- `bicrystal`: grain 0 left of x = `--boundary-x` (default Lx/2) with q0, grain 1 right
  with q1 = q_rot ∘ q0, q_rot = θ about lab `--axis`. The boundary plane is
  normal to x. `--axis z` (the beam, in the plane) makes a tilt boundary, seen edge-on.
  `--axis x` (the plane normal) makes a twist boundary. The old names `twist`/`tilt`
  are refused. grains.json records `axis`, `rotation_axis_lab`, `boundary_normal` and
  `boundary_type`; truth.json has a `boundary` block. q0 is
  `--quat0`, else random from `--seed` (default 0). The seed also sets the lattice shifts.
- `polycrystal --mode layered`: `--layers L`, `--thickness-nm` one value for all
  layers or one per layer, `--grains N` per layer, `--side A` or `--box LX LY`.
  `--scan NYxNX --step S --margin M` sets the lateral box to (N-1)·S + 2·M and writes
  the scan block to grains.json. `--orientations FILE` (JSON list of quaternions or
  text, one `w x y z` per line, grain_id order) replaces the random orientations.
  Without it the orientations are the quaternions of the contract drawn from
  `numpy.random.default_rng(seed)`, in grain_id order.
- `polycrystal --mode voronoi3d`: `--box LX LY LZ`, `--grains N`, `--seed S`.
- `info RUN|FILE [--at X Y]`: atoms, box, grains with orientation and atom count,
  smallest distance, density. `--at` lists the grains under that beam position from
  entrance to exit (nearest seed in xy per layer; for voronoi3d along the beam line).
  A position outside the box is refused.
- `convert SRC -o FILE`: extxyz, LAMMPS data (.lmp/.data), CIF, POSCAR/.vasp, xyz by
  file name. grain_id and layer survive only in extxyz.
- RUN is a run folder, a name, a unique prefix or `last`; `KIT:RUN` names another kit's run.

## Outputs and checks

Run folders: `~/atoms-kit/runs/<command>-N/` (env `ATOMS_KIT_RUNS`). Roles in
result.json: `structure_extxyz`, `structure_lmp`, `grains_json`, `truth_json`.
Polycrystals are cut at the box faces and are not periodic, and neither is a bicrystal along x or a block whose box is not a whole number of crystal periods: result.json `periodicity` has the periodic axes and the smallest distance across the faces, a structure that is not periodic needs a non-periodic boundary (`boundary s s s` in LAMMPS), not `p p p`, and `convert` to CIF or POSCAR warns.
Checks: `min_distance_A` (fail below min_dist - 0.001), `density_ratio` (atoms per
crystal number density and box volume, each atom weighted by a window that falls from
1 to 0 over 3 nearest-neighbour distances at every box face; fail outside 0.97-1.01,
warn below 0.985), `n_grains` (grains with atoms = requested), `orientation_back_deg`
(each grain's orientation fitted from its neighbour vectors, labelled by species pair,
at most 0.5°). With more than one grain the min-distance cut removes atoms at the grain
boundaries (1.7-2.5 % for the polycrystals above). The builder counts them:
`boundary_removed_frac` = removed / (kept + removed), and it counts the removed atoms with
the same window (`density_ratio_removed`). The density check then compares
`density_ratio + density_ratio_removed`; result.json keeps the value of the kept atoms
(`density_ratio_uncorrected`) and the plain one (`density_ratio_plain`). A fifth check,
`boundary_removed_frac`, warns above 0.05 and fails above 0.20; the share grows as grains
get smaller. One grain has no such check and no correction. `collect` exits 3 when a check fails.

## Runs

`runs`, `status [RUN]`, `wait RUN`, `cancel RUN`, `resume RUN`, `collect RUN` come from
simrun. Builds run in the foreground and take seconds (0.7 million atoms: about 10 s).
'''


def _skill_text() -> str:
    return SKILL_MD_CONTENT


def _skill_status() -> str:
    if not SKILL_FILE.is_file():
        return "absent"
    return "current" if SKILL_FILE.read_text(encoding="utf-8") == _skill_text() else "stale"


if "--advertise" in sys.argv:
    print(json.dumps([{**METADATA, "skill_status": _skill_status()}]))
    sys.exit(0)

import argparse  # noqa: E402
import importlib.util  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402


def _load_simrun():
    name = f"{PACKAGE}.simrun"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, SCRIPT_DIR / "simrun.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


simrun = _load_simrun()
SimrunError = simrun.SimrunError


def venv_python() -> Path:
    return VENV_DIR / "bin" / "python"


def engine_source():
    """(python, where) of the engine: ATOMS_KIT_PYTHON, else the tool-owned venv, else (None, None)."""
    env = os.environ.get("ATOMS_KIT_PYTHON")
    if env:
        return env, "ATOMS_KIT_PYTHON"
    py = venv_python()
    if py.is_file():
        return str(py), f"venv {VENV_DIR}"
    return None, None


def _engine_cmd():
    return engine_source()[0]


KIT = simrun.Kit(
    "atoms-kit", PACKAGE, KIT_VERSION, SCRIPT_DIR,
    engines=[simrun.Engine("atoms-python", _engine_cmd,
                           check_argv=["-c", "import numpy, scipy, ase, spglib"])],
    setup_hint=f"{CMD} setup-venv (or set ATOMS_KIT_PYTHON to a python with numpy, scipy, ase and spglib)",
    cmd=CMD,
)
simrun.load_package(KIT)

MAX_ATOMS_WITHOUT_YES = 5_000_000
WORKER_FILES = ("worker.py", "atoms_core.py", "cif_setting.py")


# ── engine helper ───────────────────────────────────────────────────────────

def engine_tool(*argv, timeout=600) -> dict:
    """Run atoms_tool.py under the engine python and return its JSON answer."""
    cmd = simrun.engine_argv(KIT, "atoms-python") + [str(SCRIPT_DIR / "atoms_tool.py")] + [str(a) for a in argv]
    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", "1")
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                              stdin=subprocess.DEVNULL, env=env)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise SimrunError(f"atoms-python failed: {exc}") from None
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    try:
        data = json.loads(lines[-1]) if lines else None
    except ValueError:
        data = None
    if not isinstance(data, dict):
        err = [ln for ln in proc.stderr.splitlines() if ln.strip()]
        raise SimrunError(f"atoms-python failed (exit {proc.returncode}): "
                          f"{err[-1].strip() if err else 'no output'}. {KIT.setup_hint}")
    if "error" in data:
        msg = str(data["error"])
        if "ModuleNotFoundError" in msg or "ImportError" in msg:
            msg += f". {KIT.setup_hint}"
        raise SimrunError(msg)
    return data


def resolve_lattice(args) -> dict:
    if getattr(args, "cif_path", None):
        return engine_tool("resolve", json.dumps({"cif": str(args.cif_path)}))
    if getattr(args, "from_", None):
        _, parent = simrun.resolve_run(args.from_, KIT, allow_failed=args.allow_failed_parent)
        grains = parent / "grains.json"
        if not grains.is_file():
            raise SimrunError(f"--from {args.from_}: {parent.name} has no grains.json")
        block = read_grains(grains).get("lattice")
        if not isinstance(block, dict):
            raise SimrunError(f"{grains}: not a valid grains.json (no lattice block)")
        return engine_tool("resolve", json.dumps({"block": block}))
    if not getattr(args, "element", None):
        raise SimrunError("give --element (or --cif / --from where the command takes them)")
    spec = {"element": args.element, "structure": getattr(args, "structure", None),
            "a": getattr(args, "a", None), "c": getattr(args, "c", None)}
    return engine_tool("resolve", json.dumps(spec))


# ── cifsearch ───────────────────────────────────────────────────────────────

def cifsearch_cmd() -> list:
    """argv prefix of cifsearch: ATOMS_KIT_CIFSEARCH (its main.py, or an executable), else
    `cifsearch` on PATH. Only `from-cif REF` needs it."""
    env = os.environ.get("ATOMS_KIT_CIFSEARCH")
    if env:
        main_py = Path(env).expanduser()
        if not main_py.is_file():
            raise SimrunError(f"cifsearch not found at {main_py} (ATOMS_KIT_CIFSEARCH); "
                              "give a local CIF path instead")
        if main_py.suffix != ".py":
            return [str(main_py)]
        python = os.environ.get("ATOMS_KIT_CIFSEARCH_PYTHON")
        if not python:
            venv_py = main_py.parent / ".venv" / "bin" / "python3"
            python = str(venv_py) if venv_py.is_file() else sys.executable
        if not Path(python).is_file():
            raise SimrunError(f"cifsearch python {python} not found; give a local CIF path instead")
        return [python, str(main_py)]
    found = shutil.which("cifsearch")
    if not found:
        raise SimrunError("cifsearch not found: put `cifsearch` on PATH or set ATOMS_KIT_CIFSEARCH "
                          "to its main.py (only a cifsearch reference such as cod:1559964 needs it; "
                          "a local CIF path does not)")
    return [found]


def fetch_cif(ref: str, out_dir: Path) -> Path:
    """`cifsearch get REF -o DIR --json`; returns the CIF in DIR."""
    cmd = cifsearch_cmd() + ["get", ref, "-o", str(out_dir), "--json"]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise SimrunError(f"cifsearch get {ref} failed: {exc}") from None
    if proc.returncode != 0:
        raise SimrunError(f"cifsearch get {ref} failed: {(proc.stderr or proc.stdout).strip()[-1000:]}")
    found = sorted(out_dir.glob("*.cif"))
    if found:
        return found[0]
    try:
        path = Path(json.loads(proc.stdout)["path"])
    except (ValueError, KeyError, TypeError):
        path = None
    if path is None or not path.is_file():
        raise SimrunError(f"cifsearch get {ref} did not leave a CIF in {out_dir}")
    return path


def looks_like_ref(text: str) -> bool:
    return not Path(text).expanduser().exists() and (text.isdigit() or (
        ":" in text and "/" not in text and text.split(":", 1)[0].isalpha()))


# ── shared parameters ───────────────────────────────────────────────────────

def min_dist_of(args, lat) -> float:
    if args.min_dist in (None, "auto"):
        return min(2.0, 0.7 * float(lat["d_nn_A"]))
    try:
        value = float(args.min_dist)
    except ValueError:
        raise SimrunError(f"--min-dist {args.min_dist!r}: give auto or a distance in Å") from None
    if value < 0:
        raise SimrunError("--min-dist must not be negative")
    return value


def box_from_size(lat, size) -> list:
    cell = lat["cell_A"]
    if any(int(n) < 1 for n in size):
        raise SimrunError("--size needs three positive integers")
    return [int(size[0]) * cell[0][0], int(size[1]) * cell[1][1], int(size[2]) * cell[2][2]]


def check_box(box) -> list:
    box = [float(v) for v in box]
    if any(not (v > 0 and math.isfinite(v)) for v in box):
        raise SimrunError(f"box {box}: every edge must be a positive finite number")
    return box


FLOAT_OPTIONS = ("box", "a", "c", "theta", "quat", "quat0", "shift", "boundary_x", "at", "step",
                 "margin", "side", "thickness_nm", "rotate_z")


def validate_args(args) -> None:
    """Checks on the command line that need no lattice; they run before any run folder
    exists, so a bad value never leaves a failed run behind."""
    for name in FLOAT_OPTIONS:
        value = getattr(args, name, None)
        if value is None:
            continue
        for v in (value if isinstance(value, (list, tuple)) else [value]):
            if not math.isfinite(v):
                raise SimrunError(f"--{name.replace('_', '-')}: {v} is not a finite number")
    for name in ("a", "c"):
        value = getattr(args, name, None)
        if value is not None and not value > 0:
            raise SimrunError(f"--{name} {value:g}: a lattice constant must be positive")
    for name in ("quat", "quat0"):
        value = getattr(args, name, None)
        if value is not None and not any(v != 0 for v in value):
            raise SimrunError(f"--{name} 0 0 0 0 has no direction; give a quaternion of non-zero length")
    for name in ("zone", "x"):
        value = getattr(args, name, None)
        if value is not None and not any(value):
            raise SimrunError(f"--{name} 0 0 0 is not a direction")
    if getattr(args, "x", None) is not None and getattr(args, "zone", None) is None:
        raise SimrunError("--x applies only together with --zone")
    if getattr(args, "cif", None) or getattr(args, "from_", None) or getattr(args, "ref", None):
        for name in ("a", "c", "structure"):
            if getattr(args, name, None) is not None:
                raise SimrunError(f"--{name} applies to --element only; the lattice comes from the "
                                  f"CIF or the parent run")


def check_zone_x(lat, zone, x) -> None:
    """Refuse an --x parallel to --zone (Cartesian vectors from the cell; stdlib only)."""
    if zone is None or x is None:
        return
    cell = lat["cell_A"]

    def cart(v):
        return [sum(v[i] * cell[i][j] for i in range(3)) for j in range(3)]

    z, xv = cart(zone), cart(x)
    cross = [z[1] * xv[2] - z[2] * xv[1], z[2] * xv[0] - z[0] * xv[2], z[0] * xv[1] - z[1] * xv[0]]
    norm = math.sqrt(sum(c * c for c in cross))
    if norm < 1e-6 * math.sqrt(sum(c * c for c in z)) * math.sqrt(sum(c * c for c in xv)):
        raise SimrunError(f"--x {x} is parallel to --zone {zone}; give a direction normal to the zone")


RUN_KEYS = {"func", "name", "np", "detach", "host", "json", "yes", "simrun_kit_cmd", "command",
            "install", "remove", "install_skill", "uninstall_skill", "print_skill",
            "allow_failed_parent"}


def recorded_args(args) -> dict:
    out = {}
    for k, v in sorted(vars(args).items()):
        if k in RUN_KEYS:
            continue
        out[k] = str(v) if isinstance(v, Path) else v
    return out


def estimate_and_confirm(args, lat, box) -> int:
    n = int(round(float(lat["number_density_A3"]) * box[0] * box[1] * box[2]))
    simrun.say(args, f"estimated atoms: {n:,} (box {box[0]:g} x {box[1]:g} x {box[2]:g} Å, "
                     f"{lat.get('formula')} a = {lat['cellpar'][0]:.4f} Å, {lat.get('a_source')})")
    if n > MAX_ATOMS_WITHOUT_YES and not args.yes:
        raise SimrunError(f"about {n:,} atoms is above {MAX_ATOMS_WITHOUT_YES:,}; add --yes to build it")
    return n


def safe_file_name(name: str) -> str:
    """name with every character outside [A-Za-z0-9._-] replaced by '_' (simrun stages
    inputs under their own names and accepts only these)."""
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", name)
    return safe if re.match(r"[A-Za-z0-9_]", safe) else "_" + safe


def run_build(args, calc, params, inputs=()):
    params.setdefault("lmp", args.lmp)
    params.setdefault("args", recorded_args(args))
    params.setdefault("builder", calc)
    renamed = [item for item in inputs if safe_file_name(Path(item[1]).name) != Path(item[1]).name]
    if not renamed:
        result = simrun.run_calculation(KIT, calc, params, args, inputs=inputs)
        return simrun.result_exit_code(result)
    # a file whose name simrun would refuse goes in under a cleaned name
    root = simrun.checked_runs_root(KIT)
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".stage-", dir=str(root)) as tmp:
        fixed = []
        for item in inputs:
            src = Path(item[1])
            if item in renamed:
                dst = Path(tmp) / safe_file_name(src.name)
                shutil.copy2(str(src), str(dst))
                item = (item[0], str(dst), *item[2:])
            fixed.append(item)
        result = simrun.run_calculation(KIT, calc, params, args, inputs=fixed)
    return simrun.result_exit_code(result)


def single_params(args, lat, box, builder) -> dict:
    orientation = {}
    if getattr(args, "quat", None):
        orientation["quat"] = args.quat
    elif getattr(args, "zone", None):
        orientation["zone"] = args.zone
        if getattr(args, "x", None):
            check_zone_x(lat, args.zone, args.x)
            orientation["x"] = args.x
    elif getattr(args, "rotate_z", None) is not None:
        orientation["rotate_z"] = args.rotate_z
    return {"builder": builder, "kind": "single", "box_A": box, "lattice": lat, "seed": None,
            "min_dist_A": min_dist_of(args, lat), "n_grains_requested": 1,
            "orientation": orientation, "shift_A": getattr(args, "shift", None)}


# ── builder commands ────────────────────────────────────────────────────────

def cmd_bulk(args) -> int:
    validate_args(args)
    lat = resolve_lattice(args)
    box = check_box(box_from_size(lat, args.size) if args.size else args.box)
    estimate_and_confirm(args, lat, box)
    return run_build(args, "bulk", single_params(args, lat, box, "bulk"))


def cmd_from_cif(args) -> int:
    validate_args(args)
    ref = args.ref
    if looks_like_ref(ref):
        root = simrun.checked_runs_root(KIT)
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".cifsearch-", dir=str(root)) as tmp:
            simrun.say(args, f"fetching {ref} with cifsearch ...")
            path = fetch_cif(ref, Path(tmp))
            return _from_cif_path(args, path)
    path = Path(ref).expanduser()
    if not path.is_file():
        raise SimrunError(f"{ref}: no such file, and not a cifsearch reference like cod:1559964")
    return _from_cif_path(args, path.resolve())


def _from_cif_path(args, path: Path) -> int:
    args.cif_path = path
    lat = resolve_lattice(args)
    box = check_box(box_from_size(lat, args.size) if args.size else args.box)
    estimate_and_confirm(args, lat, box)
    params = single_params(args, lat, box, "from-cif")
    params["cif_ref"] = args.ref
    del args.cif_path
    return run_build(args, "from-cif", params, inputs=[("cif", str(path))])


def cmd_orient(args) -> int:
    validate_args(args)
    sources = [bool(args.element), bool(args.cif), bool(args.from_)]
    if sum(sources) != 1:
        raise SimrunError("orient needs exactly one of --element, --cif, --from")
    inputs = []
    if args.cif:
        args.cif_path = Path(args.cif).expanduser().resolve()
        if not args.cif_path.is_file():
            raise SimrunError(f"--cif {args.cif}: no such file")
        inputs.append(("cif", str(args.cif_path)))
    lat = resolve_lattice(args)
    box = check_box(args.box)
    estimate_and_confirm(args, lat, box)
    params = single_params(args, lat, box, "orient")
    if args.from_:
        params["from"] = args.from_
        params["allow_failed_parent"] = args.allow_failed_parent
    if hasattr(args, "cif_path"):
        del args.cif_path
    return run_build(args, "orient", params, inputs=inputs)


def _bicrystal_axis(text: str) -> str:
    if text in ("twist", "tilt"):
        raise argparse.ArgumentTypeError(
            f"{text!r} is no longer accepted: name the lab axis, z (tilt boundary, rotation about "
            "the beam) or x (twist boundary, rotation about the boundary normal)")
    return text


def cmd_bicrystal(args) -> int:
    validate_args(args)
    lat = resolve_lattice(args)
    box = check_box(args.box)
    if args.boundary_x is not None and not 0 < args.boundary_x < box[0]:
        raise SimrunError(f"--boundary-x {args.boundary_x} must lie inside 0..{box[0]:g}")
    estimate_and_confirm(args, lat, box)
    params = {"builder": "bicrystal", "kind": "bicrystal", "box_A": box, "lattice": lat,
              "seed": args.seed, "min_dist_A": min_dist_of(args, lat), "n_grains_requested": 2,
              "quat0": args.quat0, "theta_deg": args.theta, "axis": args.axis,
              "boundary_x_A": args.boundary_x}
    return run_build(args, "bicrystal", params)


def parse_scan(text: str):
    try:
        ny, nx = (int(v) for v in text.lower().split("x"))
    except ValueError:
        raise SimrunError(f"--scan {text!r}: write it as NYxNX, for example 16x16") from None
    if ny < 1 or nx < 1:
        raise SimrunError("--scan needs positive sizes")
    return ny, nx


def read_orientations(path: str) -> list:
    """Quaternions from a JSON list, {"quats": [...]}, a grains/truth.json, or text lines."""
    try:
        text = Path(path).expanduser().read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise SimrunError(f"--orientations {path}: {exc}") from None
    try:
        data = json.loads(text)
    except ValueError:
        data = None
    try:
        if data is None:
            quats = []
            for line in text.splitlines():
                line = line.split("#")[0].strip()
                if line:
                    quats.append([float(v) for v in line.replace(",", " ").split()])
        elif isinstance(data, dict) and "grains" in data:
            quats = [g["quat"] for g in sorted(data["grains"], key=lambda g: g["grain_id"])]
        elif isinstance(data, dict):
            quats = data.get("quats") or data.get("orientations") or []
        else:
            quats = data
        if not isinstance(quats, list):
            raise TypeError("not a list of quaternions")
        out = []
        for q in quats:
            q = [float(v) for v in q]
            if len(q) != 4 or not any(abs(v) > 0 for v in q) or not all(math.isfinite(v) for v in q):
                raise ValueError(f"{q} is not a quaternion w x y z")
            out.append(q)
    except (TypeError, ValueError, KeyError, AttributeError) as exc:
        raise SimrunError(f"--orientations {path}: {exc}; give a JSON list of [w, x, y, z], "
                          f"a grains.json or truth.json, or one 'w x y z' line per grain") from None
    return out


def read_grains(path: Path) -> dict:
    """grains.json as a dict with the keys the CLI uses, or a one-line SimrunError."""
    try:
        desc = simrun.read_json(path)
        if not isinstance(desc, dict):
            raise TypeError("not a JSON object")
        for key in ("grains", "layers", "box_A"):
            if key not in desc:
                raise KeyError(key)
        if not isinstance(desc["grains"], list) or not isinstance(desc["layers"], list):
            raise TypeError("grains and layers must be lists")
    except (OSError, ValueError, UnicodeDecodeError, TypeError) as exc:
        raise SimrunError(f"{path}: not a valid grains.json ({exc})") from None
    except KeyError as exc:
        raise SimrunError(f"{path}: not a valid grains.json (no key {exc})") from None
    return desc


def cmd_polycrystal(args) -> int:
    validate_args(args)
    lat = resolve_lattice(args)
    scan = None
    if args.mode == "layered":
        for opt in ("layers", "thickness_nm", "grains"):
            if getattr(args, opt) is None:
                raise SimrunError(f"--mode layered needs --{opt.replace('_', '-')}")
        if args.layers < 1 or args.grains < 1:
            raise SimrunError("--layers and --grains must be at least 1")
        thick = [10.0 * t for t in args.thickness_nm]
        if len(thick) not in (1, args.layers):
            raise SimrunError(f"--thickness-nm takes one value or {args.layers} values")
        if any(not t > 0 for t in thick):
            raise SimrunError("--thickness-nm values must be positive")
        lateral = None
        if args.side is not None:
            lateral = [args.side, args.side]
        if args.box is not None:
            if args.side is not None:
                raise SimrunError("give --side or --box, not both")
            if len(args.box) != 2:
                raise SimrunError("--mode layered takes --box LX LY (the thickness comes from the layers)")
            lateral = list(args.box)
        if args.scan:
            ny, nx = parse_scan(args.scan)
            scan_lat = [(nx - 1) * args.step + 2 * args.margin, (ny - 1) * args.step + 2 * args.margin]
            if lateral is not None and any(abs(a - b) > 1e-6 for a, b in zip(lateral, scan_lat)):
                raise SimrunError(f"--scan gives a lateral box {scan_lat[0]:g} x {scan_lat[1]:g} Å, "
                                  f"which differs from --side/--box; leave those out")
            lateral = scan_lat
            scan = {"shape": [ny, nx], "step_A": float(args.step),
                    "origin_xy_A": [float(args.margin), float(args.margin)]}
        if lateral is None:
            raise SimrunError("--mode layered needs --side A, --box LX LY or --scan")
        total = sum(thick) if len(thick) == args.layers else thick[0] * args.layers
        box = check_box([lateral[0], lateral[1], total])
        n_req = args.layers * args.grains
        params = {"layers": args.layers, "grains": args.grains, "thickness_A": thick}
    else:
        if args.box is None or len(args.box) != 3:
            raise SimrunError("--mode voronoi3d needs --box LX LY LZ")
        for opt in ("layers", "thickness_nm", "side", "scan"):
            if getattr(args, opt) is not None:
                raise SimrunError(f"--{opt.replace('_', '-')} applies to --mode layered only")
        if args.grains is None or args.grains < 1:
            raise SimrunError("--mode voronoi3d needs --grains N")
        box = check_box(args.box)
        n_req = args.grains
        params = {"grains": args.grains}
    if args.orientations:
        quats = read_orientations(args.orientations)
        if len(quats) != n_req:
            raise SimrunError(f"--orientations has {len(quats)} quaternions; {n_req} grains need {n_req}")
        params["orientations"] = quats
    estimate_and_confirm(args, lat, box)
    params.update({"builder": f"polycrystal --mode {args.mode}", "kind": args.mode, "box_A": box,
                   "lattice": lat, "seed": args.seed, "min_dist_A": min_dist_of(args, lat),
                   "n_grains_requested": n_req, "scan": scan})
    return run_build(args, "polycrystal", params)


# ── calculations ────────────────────────────────────────────────────────────

def prepare_build(run_dir, params, host, np):
    for name in WORKER_FILES:
        shutil.copy2(str(SCRIPT_DIR / name), str(run_dir / name))
    if params.get("from"):
        simrun.stage_parent(KIT, run_dir, params["from"], ["grains_json"],
                            allow_failed=params.get("allow_failed_parent", False))
    return [simrun.Step("atoms-python", ["worker.py", "job.json"])]


BOUNDARY_FRAC_WARN = 0.05      # boundary_removed_frac: warn above
BOUNDARY_FRAC_FAIL = 0.20      # fail above


def boundary_removed_frac(s) -> float:
    """removed / (kept + removed) of the min-distance cut at grain boundaries. Runs made
    before the builder wrote the value get it from the two counts."""
    if s.get("boundary_removed_frac") is not None:
        return float(s["boundary_removed_frac"])
    removed, kept = int(s.get("removed_at_boundaries") or 0), int(s.get("n_atoms") or 0)
    return removed / (kept + removed) if kept + removed else 0.0


def corrected_density(s, frac):
    """Density check value for more than one grain: the windowed count of the kept atoms
    plus the removed atoms counted with the same window (density_ratio_removed). A
    summary.json written before the builder reported that sum falls back to
    density_ratio / (1 - frac), which runs low by up to about 3 % for small grains."""
    if s.get("density_ratio_removed") is not None:
        return s["density_ratio"] + float(s["density_ratio_removed"])
    return s["density_ratio"] / (1.0 - frac) if frac < 1.0 else None


def _density_note(s, frac=None) -> str:
    plain = s.get("density_ratio_plain")
    text = "weighted count, smooth window 3 d_nn wide at the box faces"
    if frac is not None and s.get("density_ratio_removed") is not None:
        text = (f"windowed count {s['density_ratio']:.5f} + windowed count of the atoms the min-distance "
                f"cut removed at grain boundaries {float(s['density_ratio_removed']):.5f}; " + text)
    elif frac is not None:
        text = (f"windowed count {s['density_ratio']:.5f} / (1 - boundary_removed_frac {frac:.5f}); "
                "summary.json has no window-weighted count of the removed atoms (made before it was "
                "written), so this older correction is used, which runs low by up to about 3 % for "
                "small grains; " + text)
    return text + (f"; plain N/(n0 V) = {plain:.5f}" if plain is not None else "")


def collect_build(run_dir, job):
    s = simrun.read_json(run_dir / "summary.json")
    p = job["params"]
    outputs = {"structure_extxyz": "structure.extxyz", "grains_json": "grains.json",
               "truth_json": "truth.json"}
    if (run_dir / "structure.lmp").is_file():
        outputs["structure_lmp"] = "structure.lmp"
    min_dist = float(s["min_dist_A"])
    note = ""
    if s.get("orientation_unmeasured"):
        note = f"grains without a measurement: {s['orientation_unmeasured']}"
    # more than one grain: the density check adds back the atoms the boundary cut removed,
    # counted with the same window; the cut itself is checked by boundary_removed_frac
    multi = int(s["n_grains_requested"]) > 1
    frac = boundary_removed_frac(s)
    density = s["density_ratio"]
    if multi and density is not None:
        density = corrected_density(s, frac)
    checks = [
        simrun.check("min_distance_A", s["min_distance_A"], "Å", lo=min_dist - 1e-3,
                     note=f"min_dist {min_dist:g} Å"),
        simrun.check("density_ratio", density, "", lo=0.97, hi=1.01, warn_lo=0.985,
                     note=_density_note(s, frac if multi and s["density_ratio"] is not None else None)),
        simrun.check("n_grains", s["n_grains"], "", lo=s["n_grains_requested"], hi=s["n_grains_requested"]),
        simrun.check("orientation_back_deg", s["orientation_back_deg"], "deg", hi=0.5, note=note),
    ]
    if multi:
        checks.append(simrun.check(
            "boundary_removed_frac", frac, "", hi=BOUNDARY_FRAC_FAIL, warn_hi=BOUNDARY_FRAC_WARN,
            note=f"{s.get('removed_at_boundaries')} atoms removed at grain boundaries (min_dist "
                 f"{min_dist:g} Å) of {int(s.get('n_atoms') or 0) + int(s.get('removed_at_boundaries') or 0)} "
                 "built; the share grows as grains get smaller (more boundary per volume)"))
    out = {"n_atoms": s["n_atoms"], "box_A": s["box_A"], "kind": s["kind"],
           "lattice": {k: p["lattice"].get(k) for k in ("formula", "structure", "a_A", "c_A", "cellpar",
                                                         "spacegroup", "laue_group", "a_source", "cif")},
           "removed_at_boundaries": s["removed_at_boundaries"], "boundary_removed_frac": frac,
           "min_dist_A": min_dist,
           "grain_atoms": s["grain_atoms"], "seconds_total": s.get("seconds_total"),
           "orientations_measured": s.get("orientations"),
           "outputs": outputs, "checks": checks}
    for key in ("x_direction", "x_axis", "quat", "misorientation_measured_deg", "misorientation_stated_deg",
                "density_ratio_plain", "density_ratio_removed", "periodicity"):
        if s.get(key) is not None:
            out[key] = s[key]
    if multi and s["density_ratio"] is not None:
        out["density_ratio_uncorrected"] = s["density_ratio"]
    return out


def format_build(result) -> str:
    lat = result.get("lattice") or {}
    box = result.get("box_A") or [0, 0, 0]
    lines = [f"{result.get('calculation')}: {result.get('n_atoms'):,} atoms, {result.get('kind')}, "
             f"box {box[0]:.4g} x {box[1]:.4g} x {box[2]:.4g} Å",
             f"lattice: {lat.get('formula')} {lat.get('structure') or ''} a = {lat.get('a_A')} Å "
             f"({lat.get('a_source')}), space group {lat.get('spacegroup')}",
             f"removed at grain boundaries: {result.get('removed_at_boundaries')} "
             f"({100 * (result.get('boundary_removed_frac') or 0.0):.2f} % of the built atoms, "
             f"min_dist {result.get('min_dist_A'):.3g} Å)"]
    if (result.get("periodicity") or {}).get("note"):
        lines.append(result["periodicity"]["note"])
    if result.get("quat") is not None:
        lines.append("quaternion (w x y z): " + " ".join(f"{v:.7f}" for v in result["quat"]))
    x_axis = result.get("x_axis") or {}
    if x_axis.get("projected"):
        uvw = ", ".join(f"{v:g}" for v in x_axis["uvw"])
        lines.append(f"lab x is the projection of {result['x_direction']} onto the plane normal to "
                     f"the zone: crystal direction [{uvw}]")
    elif result.get("x_direction") is not None:
        lines.append(f"lab x is crystal direction {result['x_direction']}")
    if result.get("misorientation_measured_deg") is not None:
        lines.append(f"misorientation grain 0 / 1: stated {result['misorientation_stated_deg']:.4f}°, "
                     f"measured {result['misorientation_measured_deg']:.4f}°")
    return "\n".join(lines)


for _name in ("bulk", "from-cif", "orient", "bicrystal", "polycrystal"):
    KIT.register(simrun.Calculation(_name, prepare_build, collect_build, format=format_build))


# ── info ────────────────────────────────────────────────────────────────────

def grains_at(desc: dict, x: float, y: float) -> list:
    """Grains under the beam position (x, y), from entrance to exit, by the nearest-seed
    rule of the contract: in xy per layer; for voronoi3d in 3D along the beam line."""
    by_id = {g["grain_id"]: g for g in desc["grains"]}
    out = []
    three_d = desc.get("assignment") == "nearest_seed_xyz" or desc.get("kind") == "voronoi3d"
    for lay in sorted(desc["layers"], key=lambda L: L["layer"]):
        ids = list(lay["grains"])
        z0, z1 = float(lay["z0_A"]), float(lay["z1_A"])
        if not three_d:
            best, bestd = None, None
            for gid in ids:
                sx, sy = by_id[gid]["seed_A"][:2]
                d = (x - sx) ** 2 + (y - sy) ** 2
                if bestd is None or d < bestd:
                    best, bestd = gid, d
            out.append(_at_row(by_id[best], lay["layer"], z0, z1))
            continue
        # d^2(z) - z^2 = dxy^2 + sz^2 - 2 sz z: a line per grain; take the lower envelope.
        lines_ = []
        for gid in ids:
            sx, sy, sz = by_id[gid]["seed_A"]
            lines_.append((gid, (x - sx) ** 2 + (y - sy) ** 2 + sz * sz, -2.0 * sz))
        cuts = {z0, z1}
        for i in range(len(lines_)):
            for j in range(i + 1, len(lines_)):
                db = lines_[i][2] - lines_[j][2]
                if db != 0:
                    zc = (lines_[j][1] - lines_[i][1]) / db
                    if z0 < zc < z1:
                        cuts.add(zc)
        cuts = sorted(cuts)
        segs = []
        for a, b in zip(cuts[:-1], cuts[1:]):
            zm = 0.5 * (a + b)
            gid = min(lines_, key=lambda t: (t[1] + t[2] * zm))[0]
            if segs and segs[-1][0] == gid:
                segs[-1][2] = b
            else:
                segs.append([gid, a, b])
        for gid, a, b in segs:
            out.append(_at_row(by_id[gid], lay["layer"], a, b))
    return out


def _at_row(g, layer, z0, z1) -> dict:
    return {"grain_id": g["grain_id"], "layer": layer, "cell": g.get("cell"),
            "z_range_A": [z0, z1], "quat": g["quat"]}


def _find_target(target: str):
    """(run_dir or None, structure file or None)."""
    path = Path(target).expanduser()
    if path.is_file():
        return None, path.resolve()
    if path.is_dir() and (path / "job.json").is_file():
        return path.resolve(), None
    if target == "last" or (":" in target and "/" not in target):
        # the newest run that is done and collected (failed checks allowed)
        kit_name, run_dir = simrun.resolve_run(target, KIT, allow_failed=True)
        return run_dir, None
    return simrun.find_run(KIT, target), None


def cmd_info(args) -> int:
    validate_args(args)
    run_dir, file_ = _find_target(args.target)
    grains_path = (run_dir / "grains.json") if run_dir else file_.parent / "grains.json"
    desc = read_grains(grains_path) if grains_path.is_file() else None
    if args.at is not None:
        if desc is None:
            raise SimrunError(f"--at needs grains.json; none found at {grains_path}")
        box = desc["box_A"]
        if not (0 <= args.at[0] < box[0] and 0 <= args.at[1] < box[1]):
            raise SimrunError(f"--at {args.at[0]:g} {args.at[1]:g} lies outside the specimen "
                              f"(x 0..{box[0]:g}, y 0..{box[1]:g} Å)")
        rows = grains_at(desc, args.at[0], args.at[1])
        if args.json:
            print(json.dumps({"at_xy_A": args.at, "grains": rows}, indent=1))
        else:
            print(f"beam at x = {args.at[0]:g}, y = {args.at[1]:g} Å, entrance to exit:")
            for r in rows:
                q = " ".join(f"{v:.6f}" for v in r["quat"])
                print(f"  layer {r['layer']}  grain {r['grain_id']:<4} z {r['z_range_A'][0]:8.2f} .. "
                      f"{r['z_range_A'][1]:8.2f} Å  quat {q}")
        return 0
    if run_dir is not None:
        result_path = run_dir / "result.json"
        if not result_path.is_file():
            raise SimrunError(f"{run_dir.name} has no result.json; collect it first: {CMD} collect {run_dir.name}")
        result = simrun.read_json(result_path)
        checks = {c["name"]: c for c in result.get("checks", [])}
        info = {"run": run_dir.name, "run_dir": str(run_dir), "n_atoms": result.get("n_atoms"),
                "box_A": result.get("box_A"), "kind": result.get("kind"), "lattice": result.get("lattice"),
                "min_distance_A": checks.get("min_distance_A", {}).get("value"),
                "density_ratio": checks.get("density_ratio", {}).get("value"),
                "density_ratio_uncorrected": result.get("density_ratio_uncorrected"),
                "boundary_removed_frac": result.get("boundary_removed_frac"),
                "checks_summary": result.get("checks_summary"),
                "grains": [{"grain_id": g["grain_id"], "layer": g["layer"], "quat": g["quat"],
                            "n_atoms": g["n_atoms"], "seed_A": g["seed_A"]} for g in (desc or {}).get("grains", [])],
                "outputs": result.get("outputs")}
    else:
        info = engine_tool("info", str(file_), str(grains_path) if desc else "")
        if desc:
            info["grains"] = [{"grain_id": g["grain_id"], "layer": g["layer"], "quat": g["quat"],
                               "n_atoms": info.get("grain_atoms", {}).get(str(g["grain_id"]), g["n_atoms"]),
                               "seed_A": g["seed_A"]} for g in desc["grains"]]
    if args.json:
        print(json.dumps(info, indent=1))
        return 0
    box = info.get("box_A")
    print(f"{info.get('run') or info.get('file')}: {info['n_atoms']:,} atoms"
          + (f", box {box[0]:.4g} x {box[1]:.4g} x {box[2]:.4g} Å" if box else ""))
    lat = info.get("lattice")
    if lat:
        print(f"lattice: {lat.get('formula')} {lat.get('structure') or ''} a = {lat.get('a_A')} Å, "
              f"space group {lat.get('spacegroup')}")
    if info.get("species"):
        print("species: " + ", ".join(f"{k} {v}" for k, v in info["species"].items()))
    if info.get("min_distance_A") is not None:
        print(f"smallest distance: {info['min_distance_A']:.4f} Å")
    if info.get("density_ratio") is not None:
        line = f"density ratio: {info['density_ratio']:.4f}"
        if info.get("density_ratio_uncorrected") is not None:
            line += (f" (corrected for the {100 * info['boundary_removed_frac']:.2f} % removed at grain "
                     f"boundaries; uncorrected {info['density_ratio_uncorrected']:.4f})")
        print(line)
    elif info.get("number_density_A3") is not None:
        print(f"number density: {info['number_density_A3']:.5f} atoms/Å³")
    grains = info.get("grains") or []
    if grains:
        print(f"grains: {len(grains)}")
        for g in grains[:200]:
            q = " ".join(f"{v:9.6f}" for v in g["quat"])
            print(f"  {g['grain_id']:4d}  layer {g['layer']}  atoms {g['n_atoms']:>8}  quat {q}")
        if len(grains) > 200:
            print(f"  ... {len(grains) - 200} more (use --json)")
    elif info.get("grain_atoms"):
        print("atoms per grain_id: " + ", ".join(f"{k}: {v}" for k, v in info["grain_atoms"].items()))
    return 0


# ── convert ─────────────────────────────────────────────────────────────────

def cmd_convert(args) -> int:
    run_dir, file_ = _find_target(args.src)
    src = file_ if file_ else run_dir / "structure.extxyz"
    if not src.is_file():
        raise SimrunError(f"{src} does not exist")
    dst = Path(args.output).expanduser().resolve()
    if not dst.parent.is_dir():
        raise SimrunError(f"folder {dst.parent} does not exist")
    out = engine_tool("convert", str(src), str(dst))
    if out.get("warning"):
        print(f"warning: {out['warning']}", file=sys.stderr)
    if args.json:
        print(json.dumps(out, indent=1))
    else:
        kept = ", ".join(out["kept"]) if out["kept"] else "no grain_id/layer"
        print(f"wrote {dst} ({out['format']}, {out['n_atoms']:,} atoms, {kept})")
    return 0


# ── doctor ──────────────────────────────────────────────────────────────────

def cmd_doctor(args) -> int:
    report = {"engine": simrun.probe_engine(KIT, "atoms-python")}
    report["engine_source"] = engine_source()[1] or f"none; run: {CMD} setup-venv"
    versions = None
    if report["engine"]["ok"]:
        code = ("import json, importlib.metadata as m\n"
                "out = {}\n"
                "for p in ('numpy', 'scipy', 'ase', 'spglib', 'pymatgen'):\n"
                "    try:\n        out[p] = m.version(p)\n    except Exception:\n        out[p] = None\n"
                "print(json.dumps(out))")
        try:
            proc = subprocess.run(simrun.engine_argv(KIT, "atoms-python") + ["-c", code],
                                  capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL)
            versions = json.loads(proc.stdout.strip().splitlines()[-1])
        except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
            versions = None
    report["packages"] = versions
    report["disk"] = simrun.free_space(KIT)
    try:
        report["cifsearch"] = " ".join(cifsearch_cmd())
    except SimrunError as exc:
        report["cifsearch"] = f"missing: {exc}"
    report["runs_root"] = str(KIT.runs_root())
    report["skill"] = f"{_skill_status()} ({SKILL_FILE})"
    ok = bool(report["engine"]["ok"]) and report["disk"]["ok"]
    if args.json:
        print(json.dumps(report, indent=1))
        return 0 if ok else 1
    eng = report["engine"]
    print(f"atoms-python: {'ok' if eng['ok'] else 'NOT OK'} {' '.join(eng['cmd'] or [])}")
    print(f"engine from:  {report['engine_source']}")
    if not eng["ok"]:
        print(f"  {eng['output']}")
        if engine_source()[0] is None:
            print(f"  no engine found. Run: {CMD} setup-venv")
    if versions:
        print("packages:     " + ", ".join(f"{k} {v or 'missing'}" for k, v in versions.items()))
    disk = report["disk"]
    state = "ok" if disk["ok"] and not disk["warn"] else ("LOW, warn below 30 GB" if disk["ok"] else
                                                           f"TOO LOW, new runs need {disk['min_gb']:g} GB")
    print(f"disk:         {disk['free_gb']:.1f} GB free at {disk['path']} ({state})")
    print(f"cifsearch:    {report['cifsearch']}")
    print(f"runs:         {report['runs_root']}")
    print(f"skill:        {report['skill']}")
    return 0 if ok else 1


# ── setup-venv ──────────────────────────────────────────────────────────────

def cmd_setup_venv(args) -> int:
    """Create the tool-owned engine venv with the python running this script."""
    if not ENGINE_REQUIREMENTS.is_file():
        raise SimrunError(f"{ENGINE_REQUIREMENTS} is missing")
    if args.force and VENV_DIR.is_dir():
        print(f"removing {VENV_DIR}")
        shutil.rmtree(VENV_DIR)
    py = venv_python()
    if not py.is_file():
        print(f"creating venv at {VENV_DIR} with {sys.executable}")
        VENV_DIR.parent.mkdir(parents=True, exist_ok=True)
        proc = subprocess.run([sys.executable, "-m", "venv", str(VENV_DIR)],
                              capture_output=True, text=True, stdin=subprocess.DEVNULL)
        if proc.returncode != 0 or not py.is_file():
            raise SimrunError("python -m venv failed: "
                              + "\n".join((proc.stderr or proc.stdout).strip().splitlines()[-5:]))
    print(f"installing {ENGINE_REQUIREMENTS.name} (numpy, scipy, ase, spglib) ...")
    proc = subprocess.run([str(py), "-m", "pip", "install", "-r", str(ENGINE_REQUIREMENTS)],
                          capture_output=True, text=True, stdin=subprocess.DEVNULL)
    if proc.returncode != 0:
        raise SimrunError("pip install failed:\n"
                          + "\n".join((proc.stderr or proc.stdout).strip().splitlines()[-15:]))
    print(f"engine ready: {py}")
    return cmd_doctor(argparse.Namespace(json=False))


# ── skill and alias ─────────────────────────────────────────────────────────

def install_skill() -> None:
    content = _skill_text()
    if SKILL_FILE.is_file() and SKILL_FILE.read_text(encoding="utf-8") == content:
        print(f"Skill current: {SKILL_FILE}")
        return
    SKILL_DIR.mkdir(parents=True, exist_ok=True)
    SKILL_FILE.write_text(content, encoding="utf-8")
    print(f"Installed skill: {SKILL_FILE}")


def uninstall_skill() -> None:
    try:
        SKILL_FILE.unlink()
    except FileNotFoundError:
        pass
    try:
        SKILL_DIR.rmdir()
    except OSError:
        pass
    print(f"Removed skill: {SKILL_DIR}")


def tool_installer():
    try:
        from cli_tools_kit import ToolInstaller, ToolMetadata  # lazy: only --install/--remove need it
    except ImportError:
        print("cli-tools-kit is not importable by this interpreter. "
              "Run: pip install -r requirements.txt", file=sys.stderr)
        return None
    import dataclasses
    # skill_name is advertise-only; keep whatever fields this cli-tools-kit version knows.
    known = {f.name for f in dataclasses.fields(ToolMetadata)}
    meta = ToolMetadata(**{k: v for k, v in METADATA.items() if k in known})
    return ToolInstaller(script_path=str(SCRIPT_PATH), metadata=meta)


# ── parser ──────────────────────────────────────────────────────────────────

def _builder_options(p, lattice=True, structure=True):
    if lattice:
        p.add_argument("--element", help="element symbol, e.g. Au")
        p.add_argument("--a", type=float, help="lattice constant a in Å (default: ASE reference state)")
        if structure:
            p.add_argument("--structure", choices=["fcc", "bcc", "hcp", "diamond"],
                           help="crystal structure (default: the element's reference state)")
            p.add_argument("--c", type=float, help="lattice constant c in Å (hcp)")
    g = p.add_argument_group("build options")
    g.add_argument("--min-dist", default="auto",
                   help="remove atoms closer than this to another grain: auto (min(2.0, 0.7 d_nn)) or Å")
    g.add_argument("--lmp", action=argparse.BooleanOptionalAction, default=True,
                   help="write structure.lmp (default yes)")
    g.add_argument("--yes", action="store_true", help="build even above 5 million atoms")
    g.add_argument("--json", action="store_true", help="print result.json")
    simrun.add_run_options(p, KIT)


def _size_or_box(p, required=True):
    m = p.add_mutually_exclusive_group(required=required)
    m.add_argument("--size", type=int, nargs=3, metavar=("NX", "NY", "NZ"), help="unit cells along x, y, z")
    m.add_argument("--box", type=float, nargs=3, metavar=("LX", "LY", "LZ"), help="box edges in Å")


def _orientation(p, rotate=True):
    m = p.add_mutually_exclusive_group()
    m.add_argument("--quat", type=float, nargs=4, metavar=("W", "X", "Y", "Z"),
                   help="crystal -> lab quaternion")
    m.add_argument("--zone", type=int, nargs=3, metavar=("U", "V", "W"),
                   help="crystal direction [uvw] along the beam (+z)")
    if rotate:
        m.add_argument("--rotate-z", type=float, metavar="DEG", help="rotate the crystal about lab z")
    p.add_argument("--x", type=int, nargs=3, metavar=("H", "K", "L"),
                   help="with --zone: crystal direction along lab +x")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="atoms-kit",
                                     description="Atomic structures with a known orientation for every grain.")
    parser.add_argument("--install", action="store_true", help="install the atoms-kit alias and the skill")
    parser.add_argument("--remove", action="store_true", help="remove the alias and the skill")
    parser.add_argument("--install-skill", action="store_true", help="register the Claude Code skill")
    parser.add_argument("--uninstall-skill", action="store_true", help="remove the Claude Code skill")
    parser.add_argument("--print-skill", action="store_true", help="print the skill text; install nothing")
    sub = parser.add_subparsers(dest="command")

    p = sub.add_parser("bulk", help="a crystal block in the crystal's own axes")
    _size_or_box(p)
    _builder_options(p)
    p.set_defaults(func=cmd_bulk)

    p = sub.add_parser("from-cif", help="a crystal block from a CIF file or a cifsearch reference")
    p.add_argument("ref", metavar="REF|PATH", help="CIF path, or a cifsearch reference such as cod:1559964")
    _size_or_box(p)
    _orientation(p, rotate=False)
    _builder_options(p, lattice=False)
    p.set_defaults(func=cmd_from_cif)

    p = sub.add_parser("orient", help="one grain in a given orientation filling a box")
    p.add_argument("--cif", help="lattice from a CIF file")
    simrun.add_from_option(p)
    _orientation(p)
    p.add_argument("--box", type=float, nargs=3, required=True, metavar=("LX", "LY", "LZ"))
    p.add_argument("--shift", type=float, nargs=3, metavar=("X", "Y", "Z"),
                   help="lab position of the lattice origin in Å (default 0 0 0)")
    _builder_options(p)
    p.set_defaults(func=cmd_orient)

    p = sub.add_parser("bicrystal", help="one layer, two grains: rotation about z (tilt boundary) or x (twist boundary)")
    p.add_argument("--box", type=float, nargs=3, required=True, metavar=("LX", "LY", "LZ"))
    p.add_argument("--theta", type=float, required=True, metavar="DEG", help="rotation of grain 1 against grain 0")
    p.add_argument("--axis", type=_bicrystal_axis, choices=["z", "x"], required=True,
                   help="rotation axis in the lab frame. The boundary plane is normal to x. "
                        "z = the beam, in the plane: a tilt boundary seen edge-on. "
                        "x = the plane normal: a twist boundary")
    p.add_argument("--quat0", type=float, nargs=4, metavar=("W", "X", "Y", "Z"),
                   help="orientation of grain 0 (default: random from --seed)")
    p.add_argument("--seed", type=int, default=0, help="random q0 and lattice shifts (default 0)")
    p.add_argument("--boundary-x", type=float, metavar="X", help="boundary plane x = X (default Lx/2)")
    _builder_options(p)
    p.set_defaults(func=cmd_bicrystal)

    p = sub.add_parser("polycrystal", help="layered 2D Voronoi or 3D Voronoi grains")
    p.add_argument("--mode", choices=["layered", "voronoi3d"], required=True,
                   help="layered: 2D Voronoi per layer; voronoi3d: 3D Voronoi grains")
    p.add_argument("--layers", type=int, help="layered: number of layers")
    p.add_argument("--thickness-nm", type=float, nargs="+", metavar="T",
                   help="layered: one thickness for all layers, or one per layer")
    p.add_argument("--grains", type=int, help="grains per layer (layered) or in total (voronoi3d)")
    p.add_argument("--side", type=float, metavar="A", help="layered: square lateral box A x A")
    p.add_argument("--box", type=float, nargs="+", metavar="L",
                   help="layered: LX LY; voronoi3d: LX LY LZ")
    p.add_argument("--scan", metavar="NYxNX", help="layered: scan grid; sets the lateral box")
    p.add_argument("--step", type=float, default=10.0, help="scan step in Å (default 10)")
    p.add_argument("--margin", type=float, default=48.0, help="scan margin in Å (default 48)")
    p.add_argument("--seed", type=int, required=True, help="seeds, orientations and lattice shifts")
    p.add_argument("--orientations", metavar="FILE", help="quaternions in grain_id order")
    _builder_options(p)
    p.set_defaults(func=cmd_polycrystal)

    p = sub.add_parser("info", help="atoms, box, grains, smallest distance, density; --at X Y")
    p.add_argument("target", metavar="RUN|FILE")
    p.add_argument("--at", type=float, nargs=2, metavar=("X", "Y"), help="grains under this beam position")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_info)

    p = sub.add_parser("convert", help="between extxyz, LAMMPS data, CIF, POSCAR and xyz")
    p.add_argument("src", metavar="SRC", help="a run (its structure.extxyz) or a structure file")
    p.add_argument("-o", "--output", required=True, metavar="FILE", help="target file; the format follows the suffix")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_convert)

    p = sub.add_parser("doctor", help="engine python, packages, disk space")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_doctor)

    p = sub.add_parser("setup-venv", help="create the engine venv (numpy, scipy, ase, spglib)")
    p.add_argument("--force", action="store_true", help="delete and recreate the venv")
    p.set_defaults(func=cmd_setup_venv)

    simrun.add_run_commands(KIT, sub)
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.install:
        installer = tool_installer()
        if installer is None:
            return 1
        installer.install()
        install_skill()
        return 0
    if args.remove:
        installer = tool_installer()
        if installer is None:
            return 1
        installer.remove()
        uninstall_skill()
        return 0
    if args.install_skill:
        install_skill()
        return 0
    if args.uninstall_skill:
        uninstall_skill()
        return 0
    if args.print_skill:
        sys.stdout.write(_skill_text())
        return 0
    if not args.command:
        parser.print_help()
        return 0
    return simrun.dispatch(args)


if __name__ == "__main__":
    sys.exit(main())
