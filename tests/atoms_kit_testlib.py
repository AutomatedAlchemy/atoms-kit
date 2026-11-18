"""Helpers for the atoms-kit tests: load modules by path under names unique in the repo,
and run the CLI in-process with the runs root in a temporary folder."""
import importlib.util
import io
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

KIT_DIR = Path(__file__).resolve().parent.parent


def load(name: str, filename: str):
    key = f"atoms_kit_test_{name}"
    if key in sys.modules:
        return sys.modules[key]
    spec = importlib.util.spec_from_file_location(key, KIT_DIR / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[key] = module
    spec.loader.exec_module(module)
    return module


def main_module():
    return load("main", "main.py")


def setup_env(monkeypatch, tmp_path, engine=True):
    monkeypatch.setenv("ATOMS_KIT_RUNS", str(tmp_path / "runs"))
    monkeypatch.setenv("ATOMS_KIT_MIN_FREE_GB", "0")
    if engine:
        monkeypatch.setenv("ATOMS_KIT_PYTHON", sys.executable)


def run_cli(argv):
    """main.main(argv) with --json; returns (exit code, parsed JSON or None, text)."""
    m = main_module()
    buf = io.StringIO()
    with redirect_stdout(buf):
        code = m.main(list(argv))
    text = buf.getvalue()
    try:
        data = json.loads(text)
    except ValueError:
        data = None
    return code, data, text


def read_xyz_plain(path):
    """Independent reader of the kit's extxyz: (species, positions, grain_id, layer, box)."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    n = int(lines[0])
    head = lines[1]
    lat = head.split('Lattice="')[1].split('"')[0].split()
    box = [float(lat[0]), float(lat[4]), float(lat[8])]
    species, pos, gid, layer = [], [], [], []
    for line in lines[2:2 + n]:
        f = line.split()
        species.append(f[0])
        pos.append([float(f[1]), float(f[2]), float(f[3])])
        gid.append(int(f[4]))
        layer.append(int(f[5]))
    return species, pos, gid, layer, box
