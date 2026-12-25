# atoms_kit

`atoms-kit` (alias = skill name) builds atomic structures with a known orientation for
every grain: a crystal block of an element or from a CIF, one oriented grain, a tilt or
twist bicrystal, a layered polycrystal (2D Voronoi per layer) and a 3D Voronoi
polycrystal. Its runs are the input of em-kit (diffraction) and lammps-kit.
The command list is the skill text: `main.py --print-skill`.

## What a new host needs

- An engine python with numpy, scipy, ase, spglib (engine `atoms-python`). Order:
  `ATOMS_KIT_PYTHON`, else the tool-owned venv `~/.local/share/atoms-kit/venv`, else an
  error that names `atoms-kit setup-venv`. `setup-venv` creates the venv with the python
  it runs under and installs `requirements-engine.txt` (lower bounds = tested versions).
- Optional: cifsearch for `from-cif REF` (network): `ATOMS_KIT_CIFSEARCH` (its `main.py`,
  with `ATOMS_KIT_CIFSEARCH_PYTHON` or its `.venv`) or `cifsearch` on PATH. A local CIF
  path needs nothing else.
- `main.py doctor` reports engine and where it came from, packages, disk, cifsearch and
  skill state. `main.py --install` adds the alias and the skill.

## Layout

| File | Content |
|---|---|
| `main.py` | stdlib only. Advertise guard, skill text, argument parsing, engine resolution, `setup-venv`, `info --at` rule (`grains_at`), cifsearch call, `doctor`. Loads `simrun.py` as `atoms_kit.simrun`. |
| `simrun.py` | the simrun template, the same file in every kit. Never edit. |
| `worker.py` | runs in the run folder under atoms-python: builds, writes files, computes check values into `summary.json`. |
| `atoms_core.py` | numpy core: quaternions, lattices, `fill_region`, Voronoi assignment, boundary removal, orientation measurement, file writers and readers. |
| `cif_setting.py` | CIF reading for `lattice_from_cif`: the setting of a file without symmetry operations, the Z check, capital element symbols. The same file is used in a second kit; edit both copies. Standard library, numpy and ASE. |
| `atoms_tool.py` | engine helper outside run folders: `resolve` (lattice), `info FILE`, `convert`. |
| `data/mg_hcp.cif` | hexagonal Mg test fixture (P6_3/mmc). |
| `data/zno_wurtzite.cif`, `data/cu_monoclinic.cif` | test fixtures: a polar compound (P6_3mc) and a low-symmetry cell. |

## Contracts

- Lab frame: beam along +z, z = 0 entrance surface, Å. Quaternion (w, x, y, z), w >= 0,
  active crystal -> lab, `r_lab = R(q) r_crystal`.
- CIF input (`atoms_core.lattice_from_cif`, `cif_setting.read_cif`): a file with symmetry operations is
  read as ASE reads it. Without them the setting comes from the file (`:1`, `:2`, `:H`, `:R`, setting,
  IT coordinate system code, Hall symbol) or the file is refused (`CifRefused`, a `ValueError`): two
  origin choices, an R group whose cell does not decide, a non-standard axis setting. Z and the formula
  sum are compared with the atom count. A monoclinic cell with a unique axis other than b is refused.
  A stated cell choice of a monoclinic group is read when ASE has it, else refused.
  A file whose only symmetry statement is a Hall symbol that ASE has no setting for, or that cannot be read, is refused.
  Every symbol and number item is read: a symbol that is no name of the numbered group (full and old spellings
  pass), two numbers that differ, an unreadable Hall symbol and a file whose symmetry items name no group are
  refused. `?` and `.` count as not given.
  A type symbol in capitals (`SI`) is refused. A label-only file with a label that can mean two elements
  (`HO1`) is read when its formula sum names the elements ASE reads, else refused. `info` and `convert`
  read CIF through the same function.
- Lattice cell rows a1, a2, a3 in lower-triangular form (a1 along x). Crystal position
  `(n + b) @ cell`; lab position `R(q) @ that + origin_A`.
- Outputs per run (roles): `structure_extxyz` (species, pos, grain_id, layer; cell = box,
  pbc per axis from `periodicity`, plus the comment key `atoms_kit_pbc_tested=T`), `structure_lmp` (atom_style atomic, id = extxyz index + 1, types alphabetical,
  Masses; comment line = the periodicity note), `grains_json` (version 1, plus `origin_A` per grain, enough to rebuild),
  `truth_json` (phases also carry `cell_A`, `basis_frac`, `species` and
  `crystal_frame: a1_along_x_a2_in_xy`). `--no-lmp` drops `structure.lmp`.
- `lattice.element` is null for a lattice with more than one species; `lattice.formula`
  holds the formula.
- Bicrystal: the boundary plane is normal to x. `--axis` names the lab rotation axis:
  `z` (the beam, in the plane) is a tilt boundary, `x` (the plane normal) a twist
  boundary. grains.json has `axis`, `rotation_axis_lab`, `boundary_normal`,
  `boundary_type`; truth.json has a `boundary` block. `twist`/`tilt` as option values are
  refused (before 2026-11-18 they meant z and x, the wrong way round).
- Assignment: nearest seed in xy per layer (`single`, `bicrystal`, `layered`) or in 3D
  (`voronoi3d`). Ties go to the lower index. `info --at` uses the same rule; for
  voronoi3d it splits the beam line into z segments.
- Random numbers: orientations from `default_rng(seed)` as the contract says (grain_id
  order), seeds from `default_rng([seed, 0])`, lattice origins from `[seed, 2]`. Same
  seed -> byte-identical files.
- `--zone` without `--x`: the shortest lattice direction normal to the zone, ties to
  fewer non-zero indices, then larger h, k, l. An `--x` not normal to the zone is
  projected; result.json `x_axis` gives the direction along lab x and `projected`.

## How a build works

1. `make_description` turns the job parameters into grains.json (seeds, quats, origins).
2. `build`: per grain, `voronoi_bbox` (linear programs over the cell's half-spaces)
   bounds the enumeration; `fill_region` enumerates lattice points over the
   parallelepiped of that box in crystal coordinates, rotates them and keeps the points
   in the grain's cell and layer slab (half-open `[lo, hi)`).
3. `boundary_removals`: pairs of different grains closer than min_dist (cKDTree); grains
   in ascending id, an atom goes when a kept atom of a lower id is too close.
4. Sort by grain_id, z, y, x; write with 7 decimals; then the checks.

## Checks

`min_distance_A` (>= min_dist - 1e-3), `density_ratio` (0.97-1.01, warn < 0.985),
`n_grains` (= requested), `orientation_back_deg` (<= 0.5); with more than one grain also
`boundary_removed_frac` (warn > 0.05, fail > 0.20).

- Density: each atom weighted by a sin² window that rises over 3 d_nn from every box
  face (`atoms_core.density_ratio`), divided by n0 times the window's integral. The
  plain N/(n0 V) is in result.json as `density_ratio_plain`; it is biased by up to d/L
  per axis because the lattice starts at the box corner.
- More than one grain: `build` counts the atoms the boundary cut removes;
  `boundary_removed_frac` = removed / (kept + removed) (1.7-2.5 % for the skill's
  polycrystals with the 2.0 Å cut; it grows as grains get smaller) and counts the removed
  atoms with the same window (`density_ratio_removed`). `collect_build` checks
  `density_ratio + density_ratio_removed` against the density limits and keeps the
  kept-atom value as `density_ratio_uncorrected`. A summary.json without
  `density_ratio_removed` falls back to `density_ratio / (1 - boundary_removed_frac)`,
  which runs low by up to about 3 % for small grains; the note says so. Missing atoms
  still fail the density check; a builder that removes too many shows in
  `boundary_removed_frac`. One grain: no correction, no fifth check.
- Orientation, measured without the stated quaternion: neighbour vectors carry a
  species-pair label. `index_rotation` pairs two measured vectors with crystal pairs of
  equal label, length and angle, scores each candidate rotation, refines the best 12
  (Kabsch) and keeps the one with most matched vectors and the smallest residual. The
  misorientation to the stated quaternion is taken over the proper rotations that leave
  the labelled vector set unchanged (`vector_set_rotations`). A grain with atoms but no
  measurement counts as 180°.

## Limits

- Above 5 million atoms the builders need `--yes`. 0.7 million atoms take about 8 s
  (indicative, one thread).
- The density window needs room: for box edges below about 10 Å its error reaches
  several %. Atoms within 3 d_nn of a face count less, so damage there shows less.
- Periodicity (`atoms_core.periodicity`, result.json `periodicity`): an axis is periodic when the
  smallest distance across its faces (periodic images of all periodic axes together) is at
  least max(0.95 d_nn, min_dist - 0.001) (for a pair of different grains min_dist - 0.001,
  `grain_id` goes to `periodicity`) and the crystal continues across them: moving every
  grain by the box edge maps each site onto a site of the same species within 0.05 d_nn
  and no atom is missing at the faces (`missing_atoms_at_faces`: ideal sites just outside a
  face, moved by the box edge, need an atom of the same grain and species within 0.05 d_nn, or
  one removed at a grain boundary; break reason "atoms") (`crystal_continuity`; a NaCl block cut at half a cell or an fcc [111] stack that is not a
  multiple of 3 layers has fine distances and fails here). The build cut is not periodic, so polycrystals, and
  in practice bicrystals, fail it. x of a bicrystal is never periodic, whatever the distance
  (`grain_layout_continues`: the two grains meet again across the x faces); y and z follow the
  two tests above. `seam_distance` searches pairs closer than `seam_search_radius_A` (2 max(d_nn,
  min_dist)) and returns None when it finds none: `seam_distance_A` and `min_seam_distance_A` are
  then null (more than that radius), the axis is not failed by it, and the note prints "more than X A".
  `convert` to CIF or POSCAR
  warns when the smallest distance of the wrapped, periodic structure is below 0.95 times
  the closest pair inside the box, or when the source is an atoms-kit extxyz (grain_id
  column and the comment key `atoms_kit_pbc_tested=T`, which `extxyz_text(pbc_tested=True)` writes
  from the worker) with a pbc F flag. Older files had `pbc="F F F"` untested, so without the key
  only the distance test warns. Not a check: it does not change the exit code.
- `convert` keeps grain_id and layer only in extxyz. Non-orthogonal cells go to CIF and
  POSCAR only.
- Out of scope: twin, bend, strain, stack, crop, from-truth, relaxation, remote hosts.

## Tests

The renderer for the README demo is `examples/render_readme_demo.py` (needs matplotlib, ffmpeg).


```bash
python3 -m pytest -q -p no:cacheprovider
ATOMS_KIT_SLOW=1 ... -k slow -s      # the 3 polycrystals of the skill text, every check pass
```

`test_atoms_kit_main.py` runs without numpy; `test_atoms_kit_core.py` and `test_atoms_kit_runs.py` skip without numpy,
scipy, ase or spglib. Runs in tests go to `tmp_path` (`ATOMS_KIT_RUNS`,
`ATOMS_KIT_MIN_FREE_GB=0`). `test_atoms_kit_runs.py` builds each structure once: when collection ends
and a selected test uses `shared` (hook in `tests/conftest.py`), a background thread
starts all CLI builds (`BUILDS`, 3 processes at a time, own temporary folder, removed
at exit; builds still running at exit or after 600 s are killed) while the core tests
run; the `shared` fixture waits for them. A new run test adds its build to `BUILDS` and
reads it with `get`.
