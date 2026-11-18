#!/usr/bin/env python3
"""Render the README demo from two atoms-kit runs: a rotating view of each structure,
atoms coloured by grain_id (orthographic projection, back to front; the polycrystal turns once,
the bicrystal pans back and forth so its boundary stays in view), then docs/readme_demo.mp4
and docs/readme_demo.gif with ffmpeg.

Needs matplotlib, numpy and ffmpeg. Run it with the engine python:
  ~/.local/share/atoms-kit/venv/bin/python -m pip install matplotlib
  ~/.local/share/atoms-kit/venv/bin/python examples/render_readme_demo.py POLY_RUN BICRYSTAL_RUN
POLY_RUN and BICRYSTAL_RUN are run folders (each holds structure.extxyz).
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

FRAMES = 60          # per scene: one full turn about the vertical axis
FPS = 12             # 5 s per scene
BG = "#12141a"
FG = "#e8eaf0"
PALETTE = ["#4e9af1", "#f1a24e", "#5fd08a", "#e8607a", "#b58cf0", "#e8d84e", "#4ed0d0", "#c8c8c8"]


def read_extxyz(path):
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    n = int(lines[0])
    props = lines[1].split("Properties=")[1].split()[0].split(":")
    cols = {}
    i = 0
    for name, _kind, width in zip(props[0::3], props[1::3], props[2::3]):
        cols[name] = (i, int(width))
        i += int(width)
    rows = [ln.split() for ln in lines[2:2 + n]]
    pos = np.array([[float(x) for x in r[cols["pos"][0]:cols["pos"][0] + 3]] for r in rows])
    gid = np.array([int(r[cols["grain_id"][0]]) for r in rows])
    lat = lines[1].split('Lattice="')[1].split('"')[0].split()
    box = np.array([float(lat[0]), float(lat[4]), float(lat[8])])
    return pos, gid, box


def rotation(azim_deg, elev_deg):
    """Lab z is up in the picture. Turn about z by azim, then tilt the view by elev."""
    a, e = np.radians(azim_deg), np.radians(elev_deg)
    rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    rx = np.array([[1, 0, 0], [0, np.cos(e), -np.sin(e)], [0, np.sin(e), np.cos(e)]])
    return rx @ rz


def box_edges(box):
    corners = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)]) * box
    edges = []
    for i in range(8):
        for j in range(i + 1, 8):
            if np.count_nonzero(corners[i] != corners[j]) == 1:
                edges.append((corners[i], corners[j]))
    return edges


def azimuth(k, sweep):
    """Full turn, or a back-and-forth pan of +-sweep degrees that ends where it starts."""
    if sweep is None:
        return 360.0 * k / FRAMES
    return sweep * np.sin(2 * np.pi * k / FRAMES)


def render_scene(pos, gid, box, title, command, info, outdir, start, elev, sweep):
    centre = box / 2
    colours = np.array([PALETTE[g % len(PALETTE)] for g in gid])
    rgb = np.array([matplotlib.colors.to_rgb(c) for c in colours])
    radius = np.linalg.norm(box) / 2 * 1.02
    edges = box_edges(box)
    corners = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)]) * box - centre
    half_h = 1.06 * max(np.abs(corners @ rotation(azimuth(k, sweep), elev).T)[:, 2].max()
                        for k in range(FRAMES))
    half_w = half_h * (12.8 / (7.2 * 0.74))          # axes are 12.8 x 5.33 inch
    size_pt = (2.4 * 5.33 * 72 / (2 * half_h)) ** 2   # marker diameter 2.4 A
    for k in range(FRAMES):
        rot = rotation(azimuth(k, sweep), elev)
        # view axes: screen x = rot[0], screen y = rot[2] (z up after the tilt), depth = rot[1]
        p = (pos - centre) @ rot.T
        order = np.argsort(-p[:, 1])             # far atoms first
        shade = 0.62 + 0.38 * (1 - (p[order, 1] + radius) / (2 * radius))
        fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor=BG)
        ax = fig.add_axes([0.0, 0.14, 1.0, 0.74])
        ax.set_facecolor(BG)
        ax.scatter(p[order, 0], p[order, 2], s=size_pt, c=rgb[order] * shade[:, None],
                   linewidths=0, marker="o")
        for a, b in edges:
            pa, pb = (a - centre) @ rot.T, (b - centre) @ rot.T
            ax.plot([pa[0], pb[0]], [pa[2], pb[2]], color="#6b7180", lw=0.9, zorder=0)
        ax.set_xlim(-half_w, half_w)
        ax.set_ylim(-half_h, half_h)
        ax.set_aspect("equal")
        ax.axis("off")
        fig.text(0.5, 0.94, title, color=FG, ha="center", va="center", fontsize=24, fontweight="bold")
        fig.text(0.5, 0.075, command, color=FG, ha="center", va="center", fontsize=15, family="monospace")
        fig.text(0.5, 0.032, info, color="#a9afc0", ha="center", va="center", fontsize=15)
        fig.savefig(outdir / f"f{start + k:04d}.png", facecolor=BG)
        plt.close(fig)
    return start + FRAMES


def ffmpeg(*argv):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-threads", "4", *argv], check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("poly_run", type=Path)
    ap.add_argument("bicrystal_run", type=Path)
    ap.add_argument("--frames-dir", type=Path, help="keep the PNG frames here (default: temporary)")
    ap.add_argument("--docs", type=Path, default=Path(__file__).resolve().parent.parent / "docs",
                    help="where readme_demo.mp4 and readme_demo.gif go (default: docs/ of the kit)")
    args = ap.parse_args()
    args.docs.mkdir(exist_ok=True)
    scenes = []
    for run, title, command, elev, sweep in (
        (args.poly_run, "3D Voronoi polycrystal, coloured by grain_id",
         "atoms-kit polycrystal --mode voronoi3d --element Au --box 80 80 80 --grains 8 --seed 3", 18, None),
        (args.bicrystal_run, "Tilt bicrystal, 8 degrees about z (the beam)",
         "atoms-kit bicrystal --element Au --box 80 80 40 --theta 8 --axis z --seed 1", 24, 40),
    ):
        pos, gid, box = read_extxyz(run / "structure.extxyz")
        n_grains = len(set(gid.tolist()))
        info = f"{len(pos):,} atoms, {n_grains} grains, box {box[0]:g} x {box[1]:g} x {box[2]:g} Å"
        scenes.append((pos, gid, box, title, command, info, elev, sweep))
    with tempfile.TemporaryDirectory(prefix="atoms-demo-") as tmp_name:
        tmp = args.frames_dir or Path(tmp_name)
        tmp.mkdir(parents=True, exist_ok=True)
        n = 0
        for pos, gid, box, title, command, info, elev, sweep in scenes:
            n = render_scene(pos, gid, box, title, command, info, tmp, n, elev, sweep)
        src = ["-framerate", str(FPS), "-i", str(tmp / "f%04d.png")]
        mp4 = args.docs / "readme_demo.mp4"
        ffmpeg(*src, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "26", "-movflags", "+faststart", str(mp4))
        palette = tmp / "palette.png"
        scale = "fps=%d,scale=720:-1:flags=lanczos" % FPS
        ffmpeg(*src, "-vf", scale + ",palettegen=max_colors=96:stats_mode=diff", str(palette))
        ffmpeg(*src, "-i", str(palette), "-lavfi", scale + "[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=4",
               "-loop", "0", str(args.docs / "readme_demo.gif"))
    for name in ("readme_demo.mp4", "readme_demo.gif"):
        print(name, (args.docs / name).stat().st_size, "bytes")


if __name__ == "__main__":
    sys.exit(main())
