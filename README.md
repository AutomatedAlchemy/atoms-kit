# atoms-kit

Builds atomic structures in which the orientation of every grain is known: a crystal
block of an element or from a CIF file, one oriented grain, a tilt or twist bicrystal,
a layered polycrystal (2D Voronoi per layer) and a 3D Voronoi polycrystal. Each run
writes the structure (`extxyz`, LAMMPS data) together with `grains.json` and
`truth.json`, so a later simulation or evaluation can be checked against the answer.

## Example

[![A 3D Voronoi polycrystal turning once, then a tilt bicrystal panning, atoms coloured by grain_id. Click for the video.](docs/readme_demo.gif)](docs/readme_demo.mp4)

The GIF (10 s, loops) shows two structures the kit built, drawn from their `structure.extxyz`
with atoms coloured by `grain_id`: an 8-grain gold polycrystal with 29,311 atoms, then a gold
tilt bicrystal (8 degrees about the beam axis z, boundary plane normal to x) with 14,934 atoms. Click it for the same video as MP4
([docs/readme_demo.mp4](docs/readme_demo.mp4)). Both runs passed all their checks.

```bash
atoms-kit polycrystal --mode voronoi3d --element Au --box 80 80 80 --grains 8 --seed 3 --name demo-poly
atoms-kit bicrystal --element Au --box 80 80 40 --theta 8 --axis z --seed 1 --name demo-tilt
# the renderer needs matplotlib (installed below into the engine venv) and ffmpeg;
# RUNS is the runs folder (default ~/atoms-kit/runs)
~/.local/share/atoms-kit/venv/bin/python -m pip install matplotlib
~/.local/share/atoms-kit/venv/bin/python examples/render_readme_demo.py RUNS/demo-poly-1 RUNS/demo-tilt-1
```

## Install

```bash
git clone <this repo> ~/atoms-kit && cd ~/atoms-kit
pip install -r requirements.txt      # cli-tools-kit, for --install only
python3 main.py setup-venv           # creates the engine venv
python3 main.py --install            # bash alias `atoms-kit` + Claude Code skill
source ~/.bashrc
atoms-kit doctor
```

`setup-venv` creates the engine python at `~/.local/share/atoms-kit/venv` with numpy,
scipy, ase and spglib (`requirements-engine.txt`). `ATOMS_KIT_PYTHON` names another python
with these packages and takes precedence. `from-cif REF` (a cifsearch reference such as
`cod:1559964`) also needs cifsearch: put `cifsearch` on PATH or set `ATOMS_KIT_CIFSEARCH`.
A local CIF path needs neither.

## Usage

`atoms-kit` is the alias from the install step; without it, run `python3 main.py` instead.

```bash
atoms-kit bulk --element Cu --size 4 4 4
atoms-kit bicrystal --help         # --axis z: tilt boundary, --axis x: twist boundary
atoms-kit polycrystal --help
atoms-kit info last --at 5 5       # which grain lies under a beam position
atoms-kit doctor                   # engine python, packages, disk
atoms-kit --print-skill            # the full command list
```

`main.py` uses the standard library only. The builds run in the engine python (see Install).
Runs go to `~/atoms-kit/runs/` (`ATOMS_KIT_RUNS` changes it).
`simrun.py` is the simrun template, the same file in every kit.

Tests: `python3 -m pytest` (offline, about a minute).

Licence: MIT.
