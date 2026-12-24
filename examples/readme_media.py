"""Frame, labels and ffmpeg calls for the README pictures. Needs numpy, matplotlib and ffmpeg.

The canvas is 720 x 405 logical pixels, drawn at twice that size. The same file is copied into
every kit that uses it.
"""
import subprocess
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

INK, SOFT, GRID, BAND = "#191919", "#666666", "#e3e3e3", "#f1f2f4"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
BOX, BOX_EDGE = "#fff4cc", "#e0c46a"
W, H = 720, 405

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "text.color": INK, "axes.edgecolor": SOFT,
    "axes.labelcolor": INK, "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "xtick.color": SOFT, "ytick.color": SOFT, "axes.linewidth": 0.7, "axes.spines.top": False,
    "axes.spines.right": False, "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True,
    "lines.linewidth": 1.5, "legend.frameon": False, "legend.fontsize": 8.5})


def canvas(title, commands):
    """A new figure with the title line and the command band (1 to 4 lines) at the bottom."""
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=200, facecolor="white")
    fig.text(14 / W, 1 - 19 / H, title, fontsize=13, fontweight="bold", va="center")
    band = 12 + 14 * len(commands)
    fig.add_artist(Rectangle((0, 0), 1, band / H, facecolor=BAND, edgecolor="none", zorder=-5))
    for i, line in enumerate(commands):
        fig.text(14 / W, (band - 13 - 14 * i) / H, line, fontsize=7.8, family="monospace",
                 va="center")
    return fig


def axes(fig, x, y, w, h, **kw):
    """Axes at a pixel box: x, y is the top left corner, counted from the top left."""
    return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H], **kw)


def label(fig, x, y, text, **kw):
    """Text at a pixel position from the top left. Panel labels are bold."""
    kw.setdefault("fontsize", 9)
    kw.setdefault("fontweight", "bold")
    return fig.text(x / W, 1 - y / H, text, va="center", **kw)


def note(fig, x, y, text, **kw):
    """Small grey text: a readout or a remark beside a panel label."""
    return label(fig, x, y, text, fontsize=8, fontweight="normal", color=SOFT, **kw)


def panel(fig, x, y, name, text):
    """Bold panel label (in a chain: the kit name) with a grey remark right behind it."""
    t = label(fig, x, y, name)
    end = t.get_window_extent(fig.canvas.get_renderer()).x1 / fig.bbox.width * W
    note(fig, end + 7, y, text)


def caption(fig, y, text):
    """The yellow box with the one sentence a viewer should keep."""
    return fig.text(0.5, 1 - y / H, text, ha="center", va="center", fontsize=9.5,
                    bbox=dict(boxstyle="round,pad=0.4", facecolor=BOX, edgecolor=BOX_EDGE,
                              linewidth=0.8))


def arrow(fig, x, y, text=""):
    """The arrow between two kits, with the file that is passed on under it."""
    fig.text(x / W, 1 - y / H, "\u2192", ha="center", va="center", fontsize=20, color=SOFT)
    if text:
        fig.text(x / W, 1 - (y + 16) / H, text, ha="center", va="center", fontsize=7.5,
                 color=SOFT)


def still(fig, path, limit=400_000):
    """Write a PNG with 256 colours (a film frame in the picture would make it too large)."""
    fig.savefig(path, dpi=200)
    plt.close(fig)
    Image.open(path).convert("RGB").quantize(256, dither=Image.Dither.NONE).save(path, optimize=True)
    size = Path(path).stat().st_size
    print(f"{path}: {size / 1e3:.0f} kB")
    if size > limit:
        raise SystemExit(f"{path} is larger than {limit / 1e3:.0f} kB")


def film(fig, draw, n, fps, out, name="readme_demo", colors=128, poster=8, first=None,
         only=None):
    """draw(i) changes the figure for frame i. Writes out/name.mp4 and out/name.gif.

    The film opens with frame `first` (default: the last one) for `poster` frames, because some
    viewers show only the first frame. The last frame joins the hold at the end of the loop.
    only=k writes frame k as a PNG and no film."""
    out = Path(out)
    if only is not None:                      # one frame as PNG, to look at the layout
        draw(only)
        return still(fig, out / f"{name}_{only}.png")
    order = [n - 1 if first is None else first] * poster + list(range(n))
    n = len(order)
    with tempfile.TemporaryDirectory(prefix="readme_media_") as tmp:
        for i, k in enumerate(order):
            draw(k)
            fig.savefig(f"{tmp}/{i:04d}.png", dpi=200)
        src = ["ffmpeg", "-y", "-v", "error", "-framerate", str(fps), "-i", f"{tmp}/%04d.png"]
        mp4, gif = out / f"{name}.mp4", out / f"{name}.gif"
        subprocess.run(src + ["-vf", "scale=1280:720:flags=lanczos", "-c:v", "libx264", "-crf",
                              "24", "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags",
                              "+faststart", "-map_metadata", "-1", str(mp4)], check=True)
        subprocess.run(src + ["-filter_complex",
                              f"scale=720:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors="
                              f"{colors}:stats_mode=full[p];[b][p]paletteuse=dither=none:"
                              "diff_mode=rectangle", "-loop", "0", str(gif)], check=True)
    plt.close(fig)
    for path, limit in ((gif, 3e6), (mp4, 2.5e6)):
        size = path.stat().st_size
        print(f"{path}: {size / 1e6:.2f} MB, {n / fps:.1f} s")
        if size > limit:
            raise SystemExit(f"{path} is larger than {limit / 1e6:.1f} MB")
