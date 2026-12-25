# atoms-kit

Builds atomic structures in which the orientation of every grain is known: a crystal block
of an element or from a CIF file, one oriented grain, a tilt or twist bicrystal, a layered
polycrystal (2D Voronoi per layer) and a 3D Voronoi polycrystal. Each run writes the
structure (`structure.extxyz`, LAMMPS data) together with `grains.json` and `truth.json`, so a
later simulation or evaluation can be checked against the answer.

What it can't build:

- Surface slabs with vacuum, nanoparticles and molecules. Use [ASE](https://ase-lib.org)
  (`ase.build`, `ase.cluster`).
- Dislocations, vacancies and other point defects. Use [Atomsk](https://atomsk.univ-lille.fr).
  Grain boundaries are the only defects this kit makes.
- Amorphous structures. Melt and quench a crystal in a molecular dynamics run.
- Bicrystals and polycrystals of a compound. They take one element. Use Atomsk.
- Random alloys. If a CIF puts two elements on one site, only one of them is built, and a site
  that is partly empty is filled completely. All checks still pass.
- Periodic polycrystals. See [Periodic or not](#periodic-or-not) before you simulate one.

A CIF that lists its symmetry operations (`x, y, z` and so on) is read as written. Without that
list the kit uses the setting the file states: `:1` or `:2` after the symbol, `:H` or `:R` for an
R group, or the items for setting, IT coordinate system code and Hall symbol. It refuses the file
when the setting is open: two origin choices without `:1` or `:2`, an R group whose cell is neither
hexagonal nor rhombohedral, or a symbol for a non-standard axis setting (`P c m n`). It also
compares the atoms with `_cell_formula_units_Z` and the formula sum. An element symbol in
capitals (`SI`) is refused, because ASE would read it as sulphur. A file with only atom labels is
refused when a label such as `HO1` can mean two elements and the formula sum does not decide.
Each message says what to add. This holds for `from-cif`, `--cif`, `info` and `convert`.

## Example

[![A 3D Voronoi polycrystal turning once, then a tilt bicrystal panning, atoms coloured by grain_id. Click for the video.](docs/readme_demo.gif)](docs/readme_demo.mp4)

The GIF (10 s, loops) shows an 8-grain gold polycrystal with 29,311 atoms, then a gold tilt
bicrystal (8 degrees about z, the direction of the electron beam in a later diffraction
simulation; boundary plane normal to x) with 14,934 atoms. Atoms are coloured by `grain_id`.

```bash
atoms-kit polycrystal --mode voronoi3d --element Au --box 80 80 80 --grains 8 --seed 3 --name demo-poly
atoms-kit bicrystal --element Au --box 80 80 40 --theta 8 --axis z --seed 1 --name demo-tilt
atoms-kit info last --at 5 5              # which grain lies under a beam position
# the renderer needs matplotlib in the engine venv and ffmpeg; RUNS is the runs folder
~/.local/share/atoms-kit/venv/bin/python -m pip install matplotlib
~/.local/share/atoms-kit/venv/bin/python examples/render_readme_demo.py RUNS/demo-poly-1 RUNS/demo-tilt-1
```

The first two commands each make a run folder (`~/atoms-kit/runs/demo-poly-1`,
`~/atoms-kit/runs/demo-tilt-1`) with `structure.extxyz`, `structure.lmp`, `grains.json` and
`truth.json`, and check the result (smallest distance, density, number of grains, orientation
of each grain). `info` prints the grain under a position of the beam, which runs along z.

### Periodic or not

A polycrystal is cut at the box faces, so its faces do not fit together. Read as a periodic
box (the LAMMPS default, `boundary p p p`), atoms on opposite faces can be 0.2 to 0.5 A
apart, and all checks still pass.

Every build computes the smallest distance across the faces with periodic images.
`result.json` has it under `periodicity`: `pbc` (the periodic axes), `seam_distance_A` per
axis, `min_seam_distance_A` and `continues` per axis. The search covers pairs closer than
`seam_search_radius_A` (twice the larger of the nearest-neighbour distance and `--min-dist`). When no
pair across the faces is that close, the distance is `null` and the note says "more than X A". An axis counts as periodic only when
all four hold:

- The distance across its faces, with all periodic axes repeated together (so also over the
  edges and corners), is at least 0.95 times the nearest-neighbour distance and at least the
  `--min-dist` of the build minus 0.001 A. Two atoms of different grains need only the
  `--min-dist` minus 0.001 A, as they do inside the box. The 0.95 times holds for two atoms of
  one grain.
- The crystal continues across the faces: moving every grain by the box edge puts each atom
  onto an atom of the same species (to within 5 % of the nearest-neighbour distance). A NaCl
  block cut at half a cell, or an fcc block along [111] with 5 layers, has fine distances and
  fails here.
- No atoms are missing at the faces. For each grain, the ideal lattice sites just outside a
  face (within one nearest-neighbour distance), moved by the box edge to the other face, each
  need an atom of the same grain and species there (within 5 % of the nearest-neighbour
  distance), unless the build removed that atom at a grain boundary. A box a little too short
  can lose a plane on both sides: the distance across the faces is then larger than a
  nearest-neighbour distance, and the crystal still repeats within the 5 %. This test refuses
  it. The same holds for `--shift` or a random lattice origin of a bicrystal.
- The arrangement of the grains repeats when the box is repeated. It does not along x for a
  bicrystal (the two grains meet again across the faces), along x and y for a layer with
  several grains, along z for several layers, and along every axis for a 3D polycrystal with
  several grains. y and z of a bicrystal depend on the first two tests.

For a structure that is not periodic, the build prints one line with the distance and the
LAMMPS setting to use, for example `boundary s s s` (non-periodic, shrink-wrapped). The same
line is the comment line of `structure.lmp`, and `structure.extxyz` carries the matching
`pbc` flags and the comment key `atoms_kit_pbc_tested=T` (the flags are then a result, not a default).

`convert` to CIF or POSCAR prints a warning with the smallest distance when atoms across the
box faces are closer than 0.95 times the closest pair inside the box. It also warns when the
source is a structure of this kit (an extxyz with a `grain_id` column and the comment key
`atoms_kit_pbc_tested=T`) with a `pbc` flag F. Files from older versions have no such key (they
have `pbc="F F F"` even for a periodic block), so for them only the distance test warns.
The file is still written, but both formats describe a periodic cell.

### With other kits

![atoms-kit builds cells of four metals, mlip-kit computes their energy against the lattice constant](docs/readme_chain.png)

atoms-kit builds the cells, mlip-kit computes the energy at seven volumes and fits the minimum.
Lattice constants and bulk moduli are results of the model MACE-MPA-0. They are not
measurements.

```bash
export ATOMS_KIT_RUNS=./runs-atoms MLIP_KIT_RUNS=./runs-mlip
for e in Ni Cu Al Ag; do
  atoms-kit bulk --element $e --size 2 2 2 --name $e                              # 1 s each
  mlip-kit eos --from atoms-kit:$e-1 --name eos-$e                                # 25 s each
done
python examples/render_readme_chain.py ./runs-atoms ./runs-mlip --out docs    # needs numpy and matplotlib
```

## Install

```bash
git clone https://github.com/AutomatedAlchemy/atoms-kit.git ~/atoms-kit && cd ~/atoms-kit
pip install -r requirements.txt      # cli-tools-kit, for --install only
python3 main.py setup-venv           # creates the engine venv
python3 main.py --install            # bash alias `atoms-kit` + Claude Code skill
source ~/.bashrc
atoms-kit doctor
```

If pip refuses with "externally-managed-environment", skip the `pip install` line and
`--install`, and run `python3 main.py` instead of the alias, or use a Python environment of
your own for both.

`setup-venv` creates the engine python at `~/.local/share/atoms-kit/venv` with numpy,
scipy, ase and spglib (`requirements-engine.txt`). `ATOMS_KIT_PYTHON` names another python
with these packages and takes precedence. `from-cif REF` (a cifsearch reference such as
`cod:1559964`) also needs cifsearch: put `cifsearch` on PATH or set `ATOMS_KIT_CIFSEARCH`.
A local CIF path needs neither.

## Commands

| Command | What it does |
|---|---|
| `bulk` | a crystal block of an element |
| `from-cif REF\|PATH` | a crystal block from a CIF file or a cifsearch reference |
| `orient` | one grain in a given orientation filling a box |
| `bicrystal` | two grains, rotated about z (tilt boundary) or x (twist boundary) |
| `polycrystal` | layered 2D Voronoi or 3D Voronoi grains |
| `info RUN\|FILE` | atoms, box, grains, smallest distance, density; `--at X Y` names the grains under a beam position |
| `convert` | between extxyz, LAMMPS data, CIF, POSCAR and xyz |
| `doctor`, `setup-venv` | engine python, packages, disk; creates the engine venv |
| `runs`, `status`, `wait`, `cancel`, `resume`, `collect` | run handling |

Options are in `atoms-kit <command> --help`. `atoms-kit --print-skill` prints the full command
list. Without the alias, run `python3 main.py` instead of `atoms-kit`. Runs go to
`~/atoms-kit/runs/` (`ATOMS_KIT_RUNS` changes it).

## Limits

- Above 5 million atoms a build needs `--yes`.
- The density check is off by several % when a box edge is shorter than about 10 A.
- `convert` keeps `grain_id` and `layer` only in extxyz.
- The structures are not relaxed.

## References

- The skill example `polycrystal --mode layered ... --layers 2 --thickness-nm 10 --grains 12 --step 10` follows the specimen of S. You et al., Automated crystal orientation mapping by analytic azimuthal-harmonic correlation of sparse Bragg peak lists, arXiv:2612.06060 (2026), Supplementary Table S2, CC BY 4.0: <https://arxiv.org/abs/2612.06060>. The example scans 16 x 16 instead of 64 x 64, and its margin of 48 is not from the paper.
- Default lattice constants of the elements, atomic data and file reading use ASE: A. Hjorth Larsen et al., The atomic simulation environment - a Python library for working with atoms, J. Phys.: Condens. Matter 29, 273002 (2017): <https://doi.org/10.1088/1361-648X/aa680e>.
- Crystal symmetry operations use spglib: A. Togo, K. Shinohara, I. Tanaka, Spglib: a software library for crystal symmetry search, Sci. Technol. Adv. Mater.: Methods 4, 2384822 (2024): <https://doi.org/10.1080/27660400.2024.2384822>.
- The measured grain orientations come from the best rotation between two sets of vectors: W. Kabsch, A solution for the best rotation to relate two sets of vectors, Acta Cryst. A 32, 922-923 (1976): <https://doi.org/10.1107/S0567739476001873>.
- Test file `data/mg_hcp.cif` (hexagonal Mg), nearest entry of the Crystallography Open Database, COD 9012001 (CC0; the file's cell is 0.0001 and 0.0002 Å larger, see the comment in the file): M. E. Straumanis, The precision determination of lattice constants by the powder and rotating crystal methods and applications, J. Appl. Phys. 20, 726-734 (1949): <https://doi.org/10.1063/1.1698520>.
- Test file `data/zno_wurtzite.cif` (ZnO), compared with COD: the cell equals COD 9008877, R. W. G. Wyckoff, Crystal Structures, volume 1, 2nd edition, Interscience Publishers, New York (1963), which has another O position (u = 0.345 against 0.3819 in the file). The O position equals COD 2107059, J. Albertsson, S. C. Abrahams, A. Kvick, Atomic displacement, anharmonic thermal vibration, expansivity and pyroelectric coefficient thermal dependences in ZnO, Acta Cryst. B 45, 34-40 (1989): <https://doi.org/10.1107/S0108768188010109>, which has another cell. COD 2300112, H. Sowa, H. Ahsbahs, High-pressure X-ray investigation of zincite ZnO single crystals using diamond anvils with an improved shape, J. Appl. Cryst. 39, 169-175 (2006): <https://doi.org/10.1107/S0021889805042457>, is close in both (u = 0.3823, cell within 0.0015 Å). No entry has all three numbers, so the file stays hand-written.
- Source database of those entries: S. Grazulis et al., Crystallography Open Database (COD): an open-access collection of crystal structures and platform for world-wide collaboration, Nucleic Acids Res. 40, D420-D427 (2012): <https://doi.org/10.1093/nar/gkr900>.

## Tests and licence

```bash
python3 -m pytest      # offline, about a minute
```

MIT.
