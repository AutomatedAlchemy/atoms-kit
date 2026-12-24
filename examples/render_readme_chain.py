"""Render docs/readme_chain.png: atoms-kit builds the cells of four metals, mlip-kit computes the
energy against the lattice constant at seven volumes and fits the minimum and the bulk modulus.

The cells are drawn from truth.json of the atoms-kit runs. The curves, the minimum and the bulk
modulus come from the eos runs of mlip-kit (eos.csv and result.json). All of them are results of
the model MACE-MPA-0, not measurements.

Needs numpy and matplotlib. Commands that make the runs, then the picture:

  for e in Ni Cu Al Ag; do
    atoms-kit bulk --element $e --size 2 2 2 --name $e
    mlip-kit eos --from atoms-kit:$e-1 --name eos-$e
  done
  python examples/render_readme_chain.py ./runs-atoms ./runs-mlip --out docs

The first folder holds the atoms-kit runs Ni-1, Cu-1, Al-1 and Ag-1, the second the mlip-kit
runs eos-Ni-1 and so on.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from readme_media import (AQUA, BLUE, ORANGE, arrow, axes, canvas, caption, label, panel, still)

VIOLET = "#6a4ce2"
BOND_COLOR = "#b9bdc4"
METALS = (("Ni", AQUA), ("Cu", ORANGE), ("Al", BLUE), ("Ag", VIOLET))
ELEVATION = np.deg2rad(18)
AZIMUTH = np.deg2rad(28)
CORNERS = np.array([[i, m, n] for i in range(2) for m in range(2) for n in range(2)])


def project(p):
    """Orthographic view of points (n, 3): the screen position and the depth."""
    u = p[:, 0] * np.cos(AZIMUTH) - p[:, 1] * np.sin(AZIMUTH)
    depth = p[:, 0] * np.sin(AZIMUTH) + p[:, 1] * np.cos(AZIMUTH)
    return np.c_[u, p[:, 2] * np.cos(ELEVATION) + depth * np.sin(ELEVATION)], depth


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("atoms_runs", help="folder with the atoms-kit runs Ni-1, Cu-1, Al-1, Ag-1")
    parser.add_argument("mlip_runs", help="folder with the mlip-kit runs eos-Ni-1 and so on")
    parser.add_argument("--out", default="docs", help="folder for readme_chain.png")
    args = parser.parse_args()
    atoms = Path(args.atoms_runs)
    mlip = Path(args.mlip_runs)
    Path(args.out).mkdir(parents=True, exist_ok=True)

    fig = canvas("Four metals from their unit cells",
                 ["atoms-kit bulk --element Cu --size 2 2 2 --name Cu        # also Ni, Al, Ag",
                  "mlip-kit eos --from atoms-kit:Cu-1 --name eos-Cu"])
    panel(fig, 14, 48, "atoms-kit", "four cells, 32 atoms each")
    panel(fig, 276, 48, "mlip-kit", "energy above the minimum in meV per atom")
    plot = axes(fig, 300, 62, 404, 222)
    plot.grid(axis="y")
    plot.set_xlabel("lattice constant in Å")
    plot.set_xlim(3.44, 4.26)

    for k, (element, color) in enumerate(METALS):
        run = mlip / f"eos-{element}-1"
        values = json.loads((run / "result.json").read_text())["values"]
        eos = np.genfromtxt(run / "eos.csv", delimiter=",", names=True)
        v0 = values["V0_A3_per_atom"]
        b0 = values["B0_GPa"]
        a_eos = (4 * eos["volume_A3_per_atom"]) ** (1 / 3)
        energy = (eos["energy_eV_per_atom"] - eos["energy_eV_per_atom"].min()) * 1000
        order = np.argsort(a_eos)
        plot.plot(a_eos[order], energy[order], color=color, marker="o", ms=5, mec="white", mew=0.6)
        plot.text((4 * v0) ** (1 / 3), 13.4, f"{element}\n{(4 * v0) ** (1 / 3):.3f} Å\n{b0:.0f} GPa",
                  ha="center", va="bottom", fontsize=7.8)

        truth = json.loads((atoms / f"{element}-1" / "truth.json").read_text())
        phase = truth["phases"][0]
        a = phase["cell"][0]
        basis = np.array(phase["basis_frac"])
        bx = 60 + 112 * (k % 2)
        by = 62 + 118 * (k // 2)
        ax = axes(fig, bx - 44, by, 88, 84)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_xlim(-3.3, 4.8)
        ax.set_ylim(-0.8, 6.2)
        for i in range(8):
            for m in range(i):
                if abs(CORNERS[i] - CORNERS[m]).sum() == 1:
                    ax.plot(*project(CORNERS[[i, m]] * a)[0].T, color=BOND_COLOR, lw=0.9, zorder=1)
        pos = np.unique(np.round((basis[None] + CORNERS[:, None]).reshape(-1, 3), 4), axis=0)
        pos = pos[(pos <= 1.0001).all(1)] * a
        q, depth = project(pos)
        order = np.argsort(-depth)
        ax.scatter(*q[order].T, s=62, c=color, edgecolors="white", linewidths=0.7, zorder=2)
        label(fig, bx, by + 92, f"{element}, {a:.2f} Å", ha="center", fontweight="normal",
              fontsize=8.5)

    arrow(fig, 250, 168)
    plot.set_ylim(-0.4, 17.5)
    caption(fig, 343, "Results of the model MACE-MPA-0: lattice constant and bulk modulus.")
    still(fig, Path(args.out) / "readme_chain.png")


if __name__ == "__main__":
    main()
