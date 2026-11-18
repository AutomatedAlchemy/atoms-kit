# atoms-kit

Builds atomic structures in which the orientation of every grain is known: a crystal
block of an element or from a CIF file, one oriented grain, a twist or tilt bicrystal,
a layered polycrystal (2D Voronoi per layer) and a 3D Voronoi polycrystal. Each run
writes the structure (`extxyz`, LAMMPS data) together with `grains.json` and
`truth.json`, so a later simulation or evaluation can be checked against the answer.

```bash
python3 main.py bulk --element Cu --size 4 4 4
python3 main.py bicrystal --help
python3 main.py polycrystal --help
python3 main.py info RUN --at X Y        # which grain lies under a beam position
python3 main.py doctor                   # engine python, packages, disk
python3 main.py --print-skill            # the full command list
```

`main.py` uses the standard library only. The builds run in an engine python with numpy,
scipy, ase and spglib; `ATOMS_KIT_PYTHON` names it. Runs go to `~/atoms-kit/runs/`.
`simrun.py` is a byte copy of the template in the `simrun` repository.

Tests: `python3 -m pytest` (offline, about 15 s).

Not published yet. Open points for a release are in the local `TODOS.md`. Licence: MIT.
