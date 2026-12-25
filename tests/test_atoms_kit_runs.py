"""Real builds through the CLI and simrun, with the test's python as the engine.

Expected numbers are computed by hand in the tests, not with the kit's rotation code.
The builds are shared: every build runs once, at most three at a time, each as its own
`main.py ... --json` process, and the tests read the results. They start in a
background thread when collection ends and a selected test uses `shared` (the hook is in
conftest.py), so they run while the in-process core and main tests run; the `shared`
fixture waits for them. A session that selects no such test starts no build. At exit,
or when the 600 s deadline passes, builds still running are killed. Builds that resolve
`last` get their own runs root. The slow case (the polycrystal
examples of the skill text) runs only with ATOMS_KIT_SLOW=1.
"""
import atexit
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
pytest.importorskip("ase")
pytest.importorskip("spglib")

import atoms_kit_testlib as lib  # noqa: E402

A = 4.08
CHECKS = ("min_distance_A", "density_ratio", "n_grains", "orientation_back_deg")
CHECKS_MULTI = CHECKS + ("boundary_removed_frac",)
PARALLEL = 3          # build processes at a time; the test process runs core tests meanwhile

# zone [112] box: plane periods by hand (see test_zone_112_plane_spacing_along_z)
DZ, DX, DY = A / math.sqrt(24), A / (2 * math.sqrt(2)), A / math.sqrt(3)
BOX_112 = (21 * DX - 0.01, 13 * DY - 0.01, 36 * DZ - 0.01)
BX = 30 * A / 2 - 0.01                                  # bicrystal: x of the boundary
MG_A, MG_C = 3.2094, 5.2105
BOX_COD = (8 * MG_C / 2 - 0.01, 8 * MG_A * 3 ** 0.5 / 2 - 0.01, 13 * MG_A / 2 - 0.01)
LAYERED = ("polycrystal", "--mode", "layered", "--element", "Au", "--layers", "2", "--thickness-nm", "10",
           "--grains", "4", "--side", "120")
VORONOI = ("polycrystal", "--mode", "voronoi3d", "--element", "Au", "--box", "60", "60", "60",
           "--grains", "4", "--seed", "3")
MG_SPACES = "{MG_SPACES}"                               # replaced by the path of "Mg (hcp).cif"

# key: (runs root, argv, key of the build that must be done first)
BUILDS = {
    "layered": ("main", [*LAYERED, "--seed", "11"], None),
    "again": ("main", [*LAYERED, "--seed", "11", "--name", "again", "--detach"], None),
    "other": ("main", [*LAYERED, "--seed", "12", "--no-lmp", "--name", "other", "--detach"], None),
    "bulk4": ("chain", ["bulk", "--element", "Au", "--a", "4.0", "--size", "2", "2", "2"], None),
    "voronoi3d": ("main", list(VORONOI), None),
    "bicrystal": ("main", ["bicrystal", "--element", "Au", "--box", str(2 * BX), "61.2", "40.8", "--theta", "10",
                           "--axis", "z", "--quat0", "1", "0", "0", "0"], None),
    "bi_seed7": ("main", ["bicrystal", "--element", "Au", "--box", "80", "16.32", "16.32", "--theta", "0",
                          "--axis", "z", "--quat0", "1", "0", "0", "0", "--seed", "7"], None),
    "rot17": ("main", ["orient", "--element", "Au", "--a", "4.08", "--rotate-z", "17", "--box", "40", "40", "20.4"],
              None),
    "zone112": ("main", ["orient", "--element", "Au", "--zone", "1", "1", "2", "--box", *map(str, BOX_112)], None),
    "si_gap": ("main", ["orient", "--element", "Si", "--a", "5.431", "--rotate-z", "0", "--box", "27.1", "27.1",
                        "27.1", "--shift", "1.32", "1.31", "2.67"], None),
    "bi_gap": ("main", ["bicrystal", "--element", "Cu", "--a", "3.615", "--box", "60", "18", "18", "--quat0", "1",
                        "0", "0", "0", "--theta", "90", "--axis", "z", "--seed", "5", "--min-dist", "1.79"], None),
    "bi_sigma5": ("main", ["bicrystal", "--element", "Cu", "--a", "3.61", "--box", "60", "22.8316", "21.66",
                           "--quat0", "0.9870875", "0", "0", "-0.1601822", "--theta", "36.8698976", "--axis", "z",
                           "--seed", "1"], None),
    "bulk40": ("main", ["bulk", "--element", "Au", "--a", "4.08", "--box", "40", "40", "40"], None),
    "mg_zone": ("main", ["from-cif", MG_SPACES, "--box", "20", "20", "20", "--zone", "0", "0", "1"], None),
    "mg_plain": ("main", ["from-cif", MG_SPACES, "--box", "20", "20", "20"], None),
    "mg_size4": ("main", ["from-cif", str(lib.KIT_DIR / "data" / "mg_hcp.cif"), "--size", "3", "4", "2"], None),
    "mg_size": ("main", ["from-cif", str(lib.KIT_DIR / "data" / "mg_hcp.cif"), "--size", "3", "3", "2"], None),
    "bulk20": ("z001", ["bulk", "--element", "Au", "--box", "20.4", "20.4", "20.4"], None),
    "zone001": ("z001", ["orient", "--element", "Au", "--zone", "0", "0", "1", "--box", "20.4", "20.4", "20.4"],
                None),
    "cod": ("cod", ["from-cif", "cod:1", "--box", *map(str, BOX_COD), "--zone", "1", "0", "0"], None),
    "from_last": ("chain", ["orient", "--from", "last", "--zone", "1", "1", "0", "--box", "20", "20", "20"],
                  "bulk4"),
}


def _run_all(top: Path, builds: dict, stop=None, deadline_s=600.0) -> dict:
    """Start every build as `main.py ARGV` (plus --json unless detached), at most
    PARALLEL at a time (a detached build counts until its STATUS is final), a build
    with a prerequisite after that one finished. Stops when `stop` (a threading.Event)
    is set or after deadline_s; then stops the build processes still running and cancels
    runs not yet final. Returns key -> (exit code, JSON or None, stdout text,
    runs root)."""
    env = dict(os.environ, ATOMS_KIT_MIN_FREE_GB="0", ATOMS_KIT_PYTHON=sys.executable, OMP_NUM_THREADS="1",
               ATOMS_KIT_CIFSEARCH=str(top / "fake_cifsearch.py"), ATOMS_KIT_CIFSEARCH_PYTHON=sys.executable)
    pending, running, done, detached = dict(builds), {}, {}, []

    def busy():
        for status in list(detached):
            try:
                state = status.read_text().split()
            except OSError:
                state = []
            if state and state[0] not in ("prepared", "running"):
                detached.remove(status)
        return len(running) + len(detached)

    stop = stop or threading.Event()
    deadline = time.time() + deadline_s
    while (pending or busy()) and time.time() < deadline and not stop.is_set():
        for key, (root, argv, after) in list(pending.items()):
            if busy() >= PARALLEL:
                break
            if after is not None and after not in done:
                continue
            folder = top / root
            folder.mkdir(exist_ok=True)
            argv = [str(top / "Mg (hcp).cif") if a == MG_SPACES else a for a in argv]
            if "--detach" not in argv:
                argv = argv + ["--json"]
            out = open(top / f"{key}.out", "w+", encoding="utf-8")
            proc = subprocess.Popen([sys.executable, str(lib.KIT_DIR / "main.py"), *argv], cwd=str(top),
                                    env=dict(env, ATOMS_KIT_RUNS=str(folder)), stdin=subprocess.DEVNULL,
                                    stdout=out, stderr=subprocess.DEVNULL)
            running[key] = (proc, out, folder)
            del pending[key]
        for key, (proc, out, folder) in list(running.items()):
            if proc.poll() is None:
                continue
            out.seek(0)
            text = out.read()
            out.close()
            try:
                data = json.loads(text)
            except ValueError:
                data = None
            done[key] = (proc.returncode, data, text, folder)
            del running[key]
            if "--detach" in builds[key][1]:
                name = builds[key][1][builds[key][1].index("--name") + 1]
                detached.append(folder / f"{name}-1" / "STATUS")
        if pending or busy():
            time.sleep(0.02)
    # stopped early: TERM to each build (the foreground CLI passes it on to its run's
    # process group), KILL after 20 s, then cancel every run whose STATUS is not final
    # (detached runs, and runs whose CLI died before it could pass TERM on)
    for proc, _, _ in running.values():
        if proc.poll() is None:
            proc.terminate()
    for proc, out, _ in running.values():
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        out.close()
    if running or detached:
        for status in top.glob("*/*/STATUS"):
            try:
                state = status.read_text().split()
            except OSError:
                continue
            if state and state[0] in ("prepared", "running"):
                subprocess.run([sys.executable, str(lib.KIT_DIR / "main.py"), "cancel", str(status.parent)],
                               cwd=str(top), env=dict(env, ATOMS_KIT_RUNS=str(status.parent.parent)),
                               stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, timeout=60)
    return done


def _start_shared():
    """Start _run_all in a background thread in a new temporary folder. At exit the
    thread is told to stop (builds still running are killed), then the folder is
    removed. Returns (finished, box): an Event set when the thread ends, and its result.
    Waiters use the Event, not Thread.join: in Python 3.12 a join interrupted by Ctrl-C
    marks the thread as stopped while it still runs, and a later join returns at once."""
    top = Path(tempfile.mkdtemp(prefix="atoms_kit_shared_"))
    (top / "Mg (hcp).cif").write_bytes((lib.KIT_DIR / "data" / "mg_hcp.cif").read_bytes())
    (top / "fake_cifsearch.py").write_text(
        "import json, shutil, sys\nfrom pathlib import Path\n"
        "a = sys.argv[1:]\nout = Path(a[a.index('-o') + 1])\n"
        f"dest = out / 'cod_1.cif'\nshutil.copy({str(lib.KIT_DIR / 'data' / 'mg_hcp.cif')!r}, dest)\n"
        "print(json.dumps({'path': str(dest)}))\n", encoding="utf-8")
    box = {}
    stop, finished = threading.Event(), threading.Event()

    def work():
        try:
            box["done"] = _run_all(top, BUILDS, stop)
        except BaseException as exc:  # noqa: BLE001 - re-raised in the fixture
            box["error"] = exc
        finally:
            finished.set()

    threading.Thread(target=work, daemon=True).start()

    def cleanup():
        stop.set()
        finished.wait(timeout=180)
        shutil.rmtree(top, ignore_errors=True)

    atexit.register(cleanup)
    return finished, box


_SHARED = None


def start_shared():
    """Start the shared builds once. Called by conftest.py when collection ends and a
    selected test uses `shared`, and by the fixture otherwise."""
    global _SHARED
    if _SHARED is None:
        _SHARED = _start_shared()
    return _SHARED


@pytest.fixture(scope="module")
def shared():
    finished, box = start_shared()
    finished.wait()
    if "error" in box:
        raise box["error"]
    return box["done"]


def get(shared, key, codes=(0,)):
    code, data, text, _ = shared[key]
    assert data is not None, text
    assert code in codes, (key, code, checks(data))
    return data


@pytest.fixture()
def env(monkeypatch, tmp_path):
    lib.setup_env(monkeypatch, tmp_path)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def build(*argv):
    code, data, text = lib.run_cli(list(argv) + ["--json"])
    assert data is not None, text
    return code, data


def checks(result):
    return {c["name"]: c for c in result["checks"]}


def assert_all_pass(result, multi=False):
    st = {n: c["status"] for n, c in checks(result).items()}
    assert set(st) == set(CHECKS_MULTI if multi else CHECKS)
    for name, status in st.items():
        assert status == "pass", (name, checks(result)[name])


def run_dir(result):
    return Path(result["run_dir"])


def R_hand(q):
    """the contract's R(q), written out here independently of atoms_core."""
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def test_rotate_z_17_nearest_neighbour(shared):
    r = get(shared, "rot17")
    assert_all_pass(r)
    _, pos, gid, layer, box = lib.read_xyz_plain(run_dir(r) / "structure.extxyz")
    pos = np.array(pos)
    i = int(np.argmin(np.linalg.norm(pos - [20, 20, 10.2], axis=1)))
    v = pos - pos[i]
    # hand: fcc nearest neighbour a/sqrt(2) along [110], rotated by 17° about z: azimuth 62°
    want = A / math.sqrt(2) * np.array([math.cos(math.radians(62)), math.sin(math.radians(62)), 0.0])
    assert np.min(np.linalg.norm(v - want, axis=1)) < 1e-5
    # a neighbour at the unrotated azimuth 45° must not exist
    old = A / math.sqrt(2) * np.array([math.cos(math.radians(45)), math.sin(math.radians(45)), 0.0])
    assert np.min(np.linalg.norm(v - old, axis=1)) > 0.5
    assert r["quat"] == pytest.approx([math.cos(math.radians(8.5)), 0, 0, math.sin(math.radians(8.5))], abs=1e-9)


def test_zone_112_plane_spacing_along_z(shared):
    # hand: atomic planes normal to [112] in fcc are a/sqrt(24) apart; along x = [1-10]
    # a/(2 sqrt 2), along y = [11-1] a/sqrt(3). Box edges just below whole plane counts.
    r = get(shared, "zone112")
    assert_all_pass(r)
    assert r["x_direction"] == [1, -1, 0]
    _, pos, *_ = lib.read_xyz_plain(run_dir(r) / "structure.extxyz")
    z = np.unique(np.round(np.array(pos)[:, 2], 4))
    assert len(z) == 36
    assert np.diff(z) == pytest.approx(np.full(35, DZ), abs=2e-4)
    assert checks(r)["density_ratio"]["value"] == pytest.approx(1.0, abs=2e-3)


def test_zone_001_equals_bulk(shared, env, monkeypatch):
    rb, ro = get(shared, "bulk20"), get(shared, "zone001")
    assert_all_pass(rb)
    assert_all_pass(ro)
    a = (run_dir(rb) / "structure.extxyz").read_bytes()
    b = (run_dir(ro) / "structure.extxyz").read_bytes()
    assert a == b
    assert rb["n_atoms"] == 4 * 5 ** 3
    assert rb["lattice"]["a_A"] == 4.08 and rb["lattice"]["a_source"] == "ASE reference state"
    # info on the run (result.json, grains.json) and on the file (engine)
    monkeypatch.setenv("ATOMS_KIT_RUNS", str(shared["bulk20"][3]))
    code, data, _ = lib.run_cli(["info", run_dir(rb).name, "--json"])
    assert code == 0 and data["n_atoms"] == 500
    assert data["grains"][0]["quat"] == [1.0, 0.0, 0.0, 0.0]
    code, data, _ = lib.run_cli(["info", str(run_dir(rb) / "structure.extxyz"), "--json"])
    assert code == 0
    assert data["n_atoms"] == 500 and data["density_ratio_plain"] == pytest.approx(1.0, abs=1e-12)
    assert data["density_ratio"] == pytest.approx(1.0, abs=4e-3)
    assert data["min_distance_A"] == pytest.approx(A / math.sqrt(2), abs=1e-6)
    # last: the newer of the two runs in this root; both have 500 atoms in one grain
    code, _, text = lib.run_cli(["info", "last"])
    assert code == 0 and "500 atoms" in text and "grains: 1" in text


def test_any_box_edge_passes_and_cif_name_with_spaces(shared):
    # 40 Å is 19.6 plane spacings of Au along each axis: the plain count is 1.0612 n0 V
    # (one extra plane per axis); the windowed density must still pass
    r = get(shared, "bulk40")
    assert_all_pass(r)
    # hand: sites at multiples of a/2 with an even index sum; 20 per axis -> 20^3 / 2
    assert r["n_atoms"] == 20 ** 3 // 2
    assert r["density_ratio_plain"] == pytest.approx((20 / (40 / (A / 2))) ** 3, abs=1e-9)
    assert checks(r)["density_ratio"]["value"] == pytest.approx(1.0, abs=4e-3)
    # one grain: no correction
    assert "density_ratio_uncorrected" not in r and r["boundary_removed_frac"] == 0.0
    # a CIF whose file name has spaces and brackets; hexagonal --zone 0 0 1 equals the
    # crystal's own axes ([100] is chosen along x, not [110])
    rz = get(shared, "mg_zone")
    assert_all_pass(rz)
    assert rz["x_direction"] == [1, 0, 0] and rz["quat"] == pytest.approx([1, 0, 0, 0], abs=1e-12)
    assert (run_dir(rz) / "inputs" / "Mg__hcp_.cif").is_file()
    rb = get(shared, "mg_plain")
    assert (run_dir(rz) / "structure.extxyz").read_bytes() == (run_dir(rb) / "structure.extxyz").read_bytes()
    truth = json.loads((run_dir(rz) / "truth.json").read_text())
    ph = truth["phases"][0]
    assert ph["crystal_frame"] == "a1_along_x_a2_in_xy"
    assert ph["cell_A"][1] == pytest.approx([-3.2094 / 2, 3.2094 * math.sqrt(3) / 2, 0], abs=1e-9)
    assert ph["species"] == ["Mg", "Mg"] and len(ph["basis_frac"]) == 2


def test_bicrystal_tilt_z_10(shared):
    bx = BX
    r = get(shared, "bicrystal")
    assert_all_pass(r, multi=True)
    assert r["misorientation_measured_deg"] == pytest.approx(10.0, abs=0.1)
    _, pos, gid, *_ = lib.read_xyz_plain(run_dir(r) / "structure.extxyz")
    pos, gid = np.array(pos), np.array(gid)
    assert set(gid.tolist()) == {0, 1}
    assert pos[gid == 0, 0].max() < bx and pos[gid == 1, 0].min() >= bx - 1e-6

    def azimuth(sel):
        p = pos[sel]
        out = []
        for i in range(0, len(p), 7):
            v = p - p[i]
            n = np.linalg.norm(v, axis=1)
            m = (np.abs(n - A / math.sqrt(2)) < 0.01) & (np.abs(v[:, 2]) < 0.01)
            out.extend(np.degrees(np.arctan2(v[m, 1], v[m, 0])) % 90.0)
        return float(np.mean(out))

    g0 = (gid == 0) & (pos[:, 0] > 10) & (pos[:, 0] < bx - 10) & (pos[:, 2] > 5) & (pos[:, 2] < 35)
    g1 = (gid == 1) & (pos[:, 0] > bx + 10) & (pos[:, 0] < 2 * bx - 10) & (pos[:, 2] > 5) & (pos[:, 2] < 35)
    a0, a1 = azimuth(g0), azimuth(g1)
    assert a0 == pytest.approx(45.0, abs=0.01)
    assert a1 - a0 == pytest.approx(10.0, abs=0.1)
    truth = json.loads((run_dir(r) / "truth.json").read_text())
    assert [g["grain_id"] for g in truth["grains"]] == [0, 1]
    assert truth["grains"][1]["quat"] == pytest.approx([math.cos(math.radians(5)), 0, 0, math.sin(math.radians(5))], abs=1e-9)
    # rotation about z lies in the boundary plane (normal x): a tilt boundary
    grains = json.loads((run_dir(r) / "grains.json").read_text())
    assert grains["axis"] == "z" and grains["rotation_axis_lab"] == [0, 0, 1]
    assert grains["boundary_normal"] == [1, 0, 0] and grains["boundary_type"] == "tilt"
    assert truth["boundary"]["boundary_type"] == "tilt" and truth["boundary"]["rotation_axis_lab"] == [0, 0, 1]


def test_layered_rule_info_and_determinism(shared, env, monkeypatch):
    # "again" (the same seed) and "other" (another seed) were started with --detach
    for key in ("again", "other"):
        code, _, text, _ = shared[key]
        assert code == 0 and "started" in text
    r = get(shared, "layered")
    # random boundaries with the 2.0 Å cut remove about 1.6 % here; the density check
    # adds the removed atoms back (window-weighted), so every check passes
    assert_all_pass(r, multi=True)
    f = r["removed_at_boundaries"] / (r["n_atoms"] + r["removed_at_boundaries"])
    assert r["boundary_removed_frac"] == pytest.approx(f, abs=1e-15)
    assert checks(r)["density_ratio"]["value"] == pytest.approx(
        r["density_ratio_uncorrected"] + r["density_ratio_removed"], abs=1e-12)
    assert r["density_ratio_uncorrected"] > 0.975
    folder = run_dir(r)
    species, pos, gid, layer, box = lib.read_xyz_plain(folder / "structure.extxyz")
    pos, gid, layer = np.array(pos), np.array(gid), np.array(layer)
    grains = json.loads((folder / "grains.json").read_text())
    assert grains["kind"] == "layered" and grains["box_A"] == [120, 120, 200]
    assert [(L["z0_A"], L["z1_A"]) for L in grains["layers"]] == [(0.0, 100.0), (100.0, 200.0)]
    # the nearest-seed rule, recomputed here
    exp_layer = (pos[:, 2] >= 100.0 - 1e-6).astype(int)
    assert np.array_equal(layer, exp_layer)
    for L in grains["layers"]:
        ids = L["grains"]
        seeds = np.array([grains["grains"][i]["seed_A"] for i in ids])
        m = layer == L["layer"]
        d = ((pos[m, None, :2] - seeds[None, :, :]) ** 2).sum(-1)
        assert np.array_equal(np.array(ids)[np.argmin(d, axis=1)], gid[m])
    # sorted by grain_id, then z, y, x
    keys = list(zip(gid.tolist(), pos[:, 2].tolist(), pos[:, 1].tolist(), pos[:, 0].tolist()))
    assert keys == sorted(keys)
    # info --at against the same rule
    for x, y in [(5.0, 7.0), (60.0, 60.0), (110.0, 30.0), (33.3, 101.0)]:
        code, data, _ = lib.run_cli(["info", str(folder), "--at", str(x), str(y), "--json"])
        assert code == 0
        want = []
        for L in grains["layers"]:
            seeds = [grains["grains"][i]["seed_A"] for i in L["grains"]]
            k = min(range(len(seeds)), key=lambda j: (x - seeds[j][0]) ** 2 + (y - seeds[j][1]) ** 2)
            want.append(L["grains"][k])
        assert [g["grain_id"] for g in data["grains"]] == want
    # LAMMPS data: id = index + 1, same positions
    lmp_atoms = []
    lines = (folder / "structure.lmp").read_text().splitlines()
    start = lines.index("Atoms # atomic") + 2
    for line in lines[start:start + len(pos)]:
        f = line.split()
        lmp_atoms.append([int(f[0]), int(f[1]), float(f[2]), float(f[3]), float(f[4])])
    lmp_atoms = np.array(lmp_atoms)
    assert np.array_equal(lmp_atoms[:, 0], np.arange(1, len(pos) + 1))
    assert np.abs(lmp_atoms[:, 2:] - pos).max() < 1e-6
    assert "1 atom types" in (folder / "structure.lmp").read_text()
    # same seed: byte-identical files; another seed: different structure (both built
    # in the background at the same time, then waited for and collected)
    monkeypatch.setenv("ATOMS_KIT_RUNS", str(shared["again"][3]))
    runs = {}
    for name in ("again", "other"):
        code, data, _ = lib.run_cli(["wait", f"{name}-1", "--timeout", "120", "--json"])
        assert code == 0 and data["state"] == "done"
        code, runs[name] = build("collect", f"{name}-1")
        assert code == 0
    r2, r3 = runs["again"], runs["other"]
    for f in ("structure.extxyz", "structure.lmp", "grains.json", "truth.json"):
        assert (folder / f).read_bytes() == (run_dir(r2) / f).read_bytes(), f
    assert (run_dir(r3) / "structure.extxyz").read_bytes() != (folder / "structure.extxyz").read_bytes()
    assert not (run_dir(r3) / "structure.lmp").exists()
    truth = json.loads((folder / "truth.json").read_text())
    assert truth["phases"][0]["spacegroup"] == 225 and truth["phases"][0]["laue_group"] == "m-3m"
    assert truth["phases"][0]["cell_A"] == [[A, 0, 0], [0, A, 0], [0, 0, A]]
    assert len(truth["grains"]) == 8 and truth["seed"] == 11
    assert sum(g["n_atoms"] for g in truth["grains"]) == len(pos)


def test_voronoi3d_cli_rule_orientation_and_checks(shared, env):
    r = get(shared, "voronoi3d")
    assert_all_pass(r, multi=True)
    folder = run_dir(r)
    _, pos, gid, layer, box = lib.read_xyz_plain(folder / "structure.extxyz")
    pos, gid, layer = np.array(pos), np.array(gid), np.array(layer)
    assert len(pos) == r["n_atoms"]
    grains = json.loads((folder / "grains.json").read_text())
    assert grains["kind"] == "voronoi3d" and grains["assignment"] == "nearest_seed_xyz"
    assert box == [60.0, 60.0, 60.0] and len(grains["layers"]) == 1 and np.all(layer == 0)
    # the nearest-seed rule in 3D, recomputed here for every atom
    seeds = np.array([g["seed_A"] for g in grains["grains"]])
    assert seeds.shape == (4, 3)
    d = ((pos[:, None, :] - seeds[None, :, :]) ** 2).sum(-1)
    assert np.array_equal(np.array([g["grain_id"] for g in grains["grains"]])[np.argmin(d, axis=1)], gid)
    # boundary counts: hand fraction and the density with the removed atoms added back
    f = r["removed_at_boundaries"] / (r["n_atoms"] + r["removed_at_boundaries"])
    assert r["boundary_removed_frac"] == pytest.approx(f, abs=1e-15) and 0.01 < f < 0.05
    assert checks(r)["density_ratio"]["value"] == pytest.approx(
        r["density_ratio_uncorrected"] + r["density_ratio_removed"], abs=1e-12)
    code, _, text = lib.run_cli(["info", str(folder)])
    assert code == 0 and f"uncorrected {r['density_ratio_uncorrected']:.4f}" in text and f"{100 * f:.2f} %" in text
    # orientation of the two largest grains, measured here: every nearest-neighbour vector
    # of an inner atom, turned back with the hand R(q)^T, must be a crystal <110>·a/2
    # vector (two components ±a/2, one 0)
    counts = np.bincount(gid)
    for g in np.argsort(counts)[::-1][:2]:
        Rt = R_hand(grains["grains"][int(g)]["quat"]).T
        mine = pos[gid == g]
        others = pos[gid != g]
        inner = [p for p in mine[:: max(1, len(mine) // 400)]
                 if np.all(p > 6) and np.all(p < 54) and np.min(np.linalg.norm(others - p, axis=1)) > 6]
        assert len(inner) >= 20, (int(g), len(inner))
        worst = 0.0
        for p in inner[:40]:
            v = mine - p
            n = np.linalg.norm(v, axis=1)
            nb = v[np.abs(n - A / math.sqrt(2)) < 0.02]
            assert len(nb) == 12
            c = nb @ Rt.T                                   # crystal frame
            worst = max(worst, float(np.abs(c - np.round(c / (A / 2)) * (A / 2)).max()))
            assert np.round(np.abs(c) / (A / 2)).sum(axis=1).tolist() == [2.0] * 12
        assert worst < 1e-4, (int(g), worst)
        # the kit's own measurement agrees
        assert r["orientations_measured"][str(int(g))]["misorientation_deg"] < 1e-3


def test_from_cif_hexagonal_run_and_convert(shared, env):
    r = get(shared, "mg_size")
    assert_all_pass(r)
    a, c = MG_A, MG_C
    assert r["n_atoms"] == 2 * 3 * 3 * 2
    assert r["box_A"] == pytest.approx([3 * a, 3 * a * math.sqrt(3) / 2, 2 * c])
    assert checks(r)["min_distance_A"]["value"] == pytest.approx(math.sqrt(a * a / 3 + c * c / 4), abs=1e-6)
    assert r["density_ratio_plain"] == pytest.approx(1.0, abs=1e-9)
    assert checks(r)["density_ratio"]["value"] == pytest.approx(1.0, abs=4e-3)
    assert (run_dir(r) / "inputs" / "mg_hcp.cif").is_file()
    from ase.io import read

    # one conversion through the CLI, the others through the same engine code in-process
    code, data, text = lib.run_cli(["convert", str(run_dir(r)), "-o", "out.cif", "--json"])
    assert code == 0, text
    assert data["n_atoms"] == r["n_atoms"] and data["format"] == "cif"
    tool = lib.load("tool", "atoms_tool.py")
    src = str(run_dir(r) / "structure.extxyz")
    for name in ("POSCAR", "out.lmp", "out.xyz", "out.extxyz"):
        assert tool.cmd_convert(src, name)["n_atoms"] == r["n_atoms"]
    assert len(read("out.cif")) == r["n_atoms"]
    assert len(read("POSCAR", format="vasp")) == r["n_atoms"]
    assert len(read("out.xyz")) == r["n_atoms"]
    ext = read("out.extxyz")
    assert ext.arrays["grain_id"].tolist() == [0] * r["n_atoms"]
    orig = read(src)
    assert np.abs(ext.get_positions() - orig.get_positions()).max() < 1e-6
    assert tool.cmd_convert("out.lmp", "back.extxyz")["kept"] == []
    assert np.abs(read("back.extxyz").get_positions() - orig.get_positions()).max() < 1e-6
    assert tool.cmd_convert(src, "kept.extxyz")["kept"] == ["grain_id", "layer"]


def test_periodicity_of_each_structure_kind(shared):
    # bulk --size: the box is a whole number of cells, so every axis is periodic and the
    # distance across a face is the nearest-neighbour distance a / sqrt(2), by hand
    for key in ("bulk4", "mg_size4"):
        r = get(shared, key)
        per = r["periodicity"]
        assert per["pbc"] == [True, True, True] and per["periodic"] is True
        assert per["min_seam_distance_A"] == pytest.approx(per["nn_distance_A"], abs=1e-6)
        assert per["note"].startswith("periodic in x y z")
        assert 'pbc="T T T"' in (run_dir(r) / "structure.extxyz").read_text().splitlines()[1]
    assert get(shared, "bulk4")["periodicity"]["min_seam_distance_A"] == pytest.approx(4.0 / math.sqrt(2), abs=1e-6)
    # 17 degrees about z in a 40 x 40 x 20.4 box: z (5 cells of a = 4.08) is the only periodic axis
    per = get(shared, "rot17")["periodicity"]
    assert per["pbc"] == [False, False, True]
    assert "NOT periodic in x y:" in per["note"] and "boundary s s p" in per["note"]
    # a box that is no multiple of the cell: no axis is periodic, and the distance is below d_nn
    per = get(shared, "bulk40")["periodicity"]
    assert per["pbc"] == [False, False, False] and per["min_seam_distance_A"] < 0.95 * per["nn_distance_A"]
    # bicrystal: the two grains meet again across the x faces, so x is never periodic
    assert get(shared, "bicrystal")["periodicity"]["pbc"][0] is False
    # missing planes at the faces and atoms of two grains meeting across a face (README "Periodic or not")
    per = get(shared, "si_gap")["periodicity"]
    assert per["pbc"] == [False, False, False] and "atoms are missing at the x y z faces" in per["note"]
    assert per["break_reason"] == {"x": "atoms", "y": "atoms", "z": "atoms"}
    per = get(shared, "bi_gap", codes=(0, 3))["periodicity"]      # 3: the density check fails too
    assert per["pbc"] == [False, True, False] and per["break_reason"] == {"x": "grains", "z": "atoms"}
    per = get(shared, "bi_sigma5")["periodicity"]
    assert per["pbc"] == [False, True, True] and "boundary s p p" in per["note"]
    # polycrystals: cut at the box faces, atoms on opposite faces nearly overlap (below 1 A here)
    for key in ("layered", "voronoi3d"):
        r = get(shared, key)
        per = r["periodicity"]
        assert per["pbc"] == [False, False, False] and per["min_seam_distance_A"] < 1.0
        assert "NOT periodic in x y z" in per["note"] and "boundary s s s" in per["note"]
        assert per["note"] in format_text(r)
        folder = run_dir(r)
        assert 'pbc="F F F"' in (folder / "structure.extxyz").read_text().splitlines()[1]
        if key == "layered":
            title = (folder / "structure.lmp").read_text().splitlines()[0]
            assert title.startswith("# atoms-kit polycrystal") and per["note"] in title and len(title) < 230
    # the distance in result.json is the one a periodic reader sees (scipy's periodic tree)
    from scipy.spatial import cKDTree

    r = get(shared, "voronoi3d")
    _, pos, *_, box = lib.read_xyz_plain(run_dir(r) / "structure.extxyz")
    d, _ = cKDTree(np.mod(np.array(pos), box), boxsize=box).query(np.array(pos), k=2)
    assert r["periodicity"]["min_seam_distance_A"] == pytest.approx(d[:, 1].min(), abs=1e-6)


def format_text(result):
    return "\n".join(lib.main_module().format_build(result).splitlines())


def test_convert_warns_for_a_polycrystal_and_keeps_working(shared, env):
    tool = lib.load("tool", "atoms_tool.py")
    src = str(run_dir(get(shared, "voronoi3d")) / "structure.extxyz")
    r = get(shared, "voronoi3d")
    for name in ("p.cif", "POSCAR"):
        out = tool.cmd_convert(src, name)
        assert out["n_atoms"] == r["n_atoms"] and Path(name).is_file()
        assert "not periodic" in out["warning"] and f"{r['periodicity']['min_seam_distance_A']:.2f} A" in out["warning"]
    # the CLI prints the warning on stderr and still writes the file
    code, data, _ = lib.run_cli(["convert", str(run_dir(r)), "-o", "q.cif", "--json"])
    assert code == 0 and "warning" in data and Path("q.cif").is_file()
    # a periodic crystal and the conversions that write no cell give no warning
    good = str(run_dir(get(shared, "bulk4")) / "structure.extxyz")
    assert "warning" not in tool.cmd_convert(good, "good.cif")
    assert "warning" not in tool.cmd_convert(src, "p.lmp") and "warning" not in tool.cmd_convert(src, "p.xyz")
    # atoms centred on the origin (-L/2 to L/2, cell from 0): a periodic reader, and the CIF,
    # put them back into the box, so the check wraps them first (scipy's periodic tree is the reference)
    from scipy.spatial import cKDTree

    sp, pos, gid, layer, box = lib.read_xyz_plain(src)
    names = sorted(set(sp))
    centred = np.array(pos) - np.array(box) / 2
    core = lib.load("core", "atoms_core.py")
    Path("centred.extxyz").write_text(core.extxyz_text(
        centred, names, np.array([names.index(s) for s in sp]), np.array(gid), np.array(layer), box,
        pbc=(True, True, True)), encoding="utf-8")
    d, _ = cKDTree(np.mod(centred, box), boxsize=box).query(np.mod(centred, box), k=2)
    out = tool.cmd_convert("centred.extxyz", "centred.cif")
    assert f"as close as {d[:, 1].min():.2f} A" in out["warning"]
    # a bicrystal whose grain boundary pair inside is as close as the pair across the faces: no
    # closer pair across the faces, but the build said "not periodic", so convert says so too
    r7 = get(shared, "bi_seed7")
    assert r7["periodicity"]["pbc"] != [True, True, True]
    out = tool.cmd_convert(str(run_dir(r7) / "structure.extxyz"), "seed7.cif")
    assert "marked not periodic in" in out["warning"] and "(pbc flag F)" in out["warning"]
    flat = Path("good_f.extxyz")
    flat.write_text(Path(good).read_text().replace('pbc="T T T"', 'pbc="F F F"'), encoding="utf-8")
    assert "marked not periodic in x y z" in tool.cmd_convert(str(flat), "good_f.cif")["warning"]
    # an extxyz from elsewhere (no grain_id column) with pbc F, such as a slab, is not warned about
    from ase.build import bulk
    from ase.io import write

    write("slab.extxyz", bulk("Au", cubic=True).repeat((3, 3, 3)), format="extxyz")
    Path("slab.extxyz").write_text(Path("slab.extxyz").read_text().replace('pbc="T T T"', 'pbc="F F F"'), encoding="utf-8")
    assert "warning" not in tool.cmd_convert("slab.extxyz", "slab.cif")
    # the pbc flags of an extxyz survive an extxyz to extxyz conversion
    tool.cmd_convert(good, "again.extxyz")
    assert 'pbc="T T T"' in Path("again.extxyz").read_text().splitlines()[1]
    # a source cell that is not orthogonal is replaced by a bounding box, which is not periodic
    from ase.build import bulk
    from ase.io import write

    write("prim.extxyz", bulk("Au").repeat((2, 2, 2)))
    assert 'pbc="T T T"' in Path("prim.extxyz").read_text().splitlines()[1]
    tool.cmd_convert("prim.extxyz", "prim_out.extxyz")
    assert 'pbc="F F F"' in Path("prim_out.extxyz").read_text().splitlines()[1]


def test_convert_of_a_file_from_an_older_run_trusts_no_pbc_flag(shared, env):
    # older versions wrote pbc="F F F" into every extxyz, also for a periodic block: without the
    # marker only the distance test speaks
    tool = lib.load("tool", "atoms_tool.py")
    good = Path(str(run_dir(get(shared, "bulk4")) / "structure.extxyz"))
    new = good.read_text()
    assert " atoms_kit_pbc_tested=T" in new.splitlines()[1]
    old = Path("old_run.extxyz")
    old.write_text(new.replace(' atoms_kit_pbc_tested=T', '').replace('pbc="T T T"', 'pbc="F F F"'), encoding="utf-8")
    for name in ("old.cif", "old.vasp"):
        assert "warning" not in tool.cmd_convert(str(old), name), name
    # the same flags with the marker are the builder's verdict
    marked = Path("old_marked.extxyz")
    marked.write_text(new.replace('pbc="T T T"', 'pbc="F F F"'), encoding="utf-8")
    assert "marked not periodic in x y z" in tool.cmd_convert(str(marked), "marked.cif")["warning"]
    # an old polycrystal file: the distance test still warns, without the word "marked"
    poly = Path(str(run_dir(get(shared, "voronoi3d")) / "structure.extxyz")).read_text()
    Path("old_poly.extxyz").write_text(poly.replace(' atoms_kit_pbc_tested=T', ''), encoding="utf-8")
    text = tool.cmd_convert("old_poly.extxyz", "old_poly.cif")["warning"]
    assert "is not periodic: with periodic images" in text and "marked" not in text
    # the marker survives an extxyz to extxyz conversion, and a made-up box drops it
    tool.cmd_convert(str(marked), "marked_again.extxyz")
    assert " atoms_kit_pbc_tested=T" in Path("marked_again.extxyz").read_text().splitlines()[1]
    tool.cmd_convert(str(old), "old_again.extxyz")
    assert "atoms_kit_pbc_tested" not in Path("old_again.extxyz").read_text()


def test_convert_does_not_take_a_converted_foreign_file_for_a_kit_build(env):
    from ase.build import bulk
    from ase.io import write

    tool = lib.load("tool", "atoms_tool.py")
    write("au.vasp", bulk("Au", cubic=True).repeat((2, 2, 2)), format="vasp")
    tool.cmd_convert("au.vasp", "au.lmp")
    for source in ("au.vasp", "au.lmp"):
        # the extxyz written from a foreign file has a grain_id column of -1 and no pbc flags set
        tool.cmd_convert(source, "foreign.extxyz")
        assert 'pbc="F F F"' in Path("foreign.extxyz").read_text().splitlines()[1]
        for name in ("foreign.cif", "foreign.vasp"):
            assert "warning" not in tool.cmd_convert("foreign.extxyz", name), (source, name)


@pytest.mark.parametrize("flags", ["T F T", "True False True", "true false true", "1 0 1"])
def test_convert_keeps_the_pbc_flags_of_a_foreign_extxyz_in_every_spelling(env, flags):
    from ase.build import bulk
    from ase.io import write

    tool = lib.load("tool", "atoms_tool.py")
    write("f.extxyz", bulk("Au", cubic=True).repeat((2, 2, 2)), format="extxyz")
    text = Path("f.extxyz").read_text()
    assert text.count('pbc="T T T"') == 1
    Path("f.extxyz").write_text(text.replace('pbc="T T T"', f'pbc="{flags}"'), encoding="utf-8")
    tool.cmd_convert("f.extxyz", "out.extxyz")
    assert 'pbc="T F T"' in Path("out.extxyz").read_text().splitlines()[1]


def test_convert_of_a_foreign_extxyz_with_a_text_grain_id_column_still_converts(env):
    from ase.build import bulk
    from ase.io import write

    tool = lib.load("tool", "atoms_tool.py")
    atoms = bulk("Au", cubic=True).repeat((2, 2, 2))
    atoms.arrays["grain_id"] = np.array(["a"] * len(atoms))
    write("text_gid.extxyz", atoms, format="extxyz")
    for name in ("text_gid.cif", "text_gid.vasp"):
        assert tool.cmd_convert("text_gid.extxyz", name)["n_atoms"] == len(atoms)
        assert Path(name).is_file()


def test_from_cif_with_fake_cifsearch_and_orient_from(shared):
    # [100] along z; lab x = [001] (shortest normal direction, c < a*sqrt(3)). Hand plane
    # periods: along x c/2, along y a*sqrt(3)/2 (two planes each), along z a/2; box just
    # below whole periods (BOX_COD).
    r = get(shared, "cod")
    assert r["x_direction"] == [0, 0, 1]
    assert r["lattice"]["spacegroup"] == 194
    assert (run_dir(r) / "inputs" / "cod_1.cif").is_file()
    assert not list(shared["cod"][3].glob(".cifsearch-*"))
    assert checks(r)["orientation_back_deg"]["status"] == "pass"
    # orient --from: the lattice of the previous run
    rb = get(shared, "bulk4")
    ro = get(shared, "from_last", codes=(0, 3))
    assert ro["lattice"]["a_A"] == 4.0
    job = json.loads((run_dir(ro) / "job.json").read_text())
    assert job["parents"][0]["run"] == run_dir(rb).name
    assert ro["orientations_measured"]["0"]["misorientation_deg"] < 1e-4


def skill_polycrystals():
    """The polycrystal commands of the skill text, as argument lists."""
    m = lib.main_module()
    prefix = m.CMD + " polycrystal "
    return [line[len(m.CMD) + 1:].split() for line in m.SKILL_MD_CONTENT.splitlines()
            if line.startswith(prefix)]


def test_skill_text_has_three_polycrystal_examples():
    assert [c[:3] for c in skill_polycrystals()] == [["polycrystal", "--mode", "layered"]] * 2 + [
        ["polycrystal", "--mode", "voronoi3d"]]


@pytest.mark.skipif(os.environ.get("ATOMS_KIT_SLOW") != "1", reason="slow: set ATOMS_KIT_SLOW=1")
def test_slow_skill_polycrystals_pass_every_check(env):
    # the first one is the default em-kit specimen: 2 x 10 nm, 12 grains, 16x16 scan.
    # The shared builds run in the background from import on; wait for them so that they
    # do not slow down the timed builds.
    if _SHARED is not None:
        _SHARED[0].wait()
    results = []
    for argv in skill_polycrystals():
        t0 = time.time()
        code, r = build(*argv)
        elapsed = time.time() - t0
        print(f"\n{' '.join(argv)}\n  {r['n_atoms']} atoms in {elapsed:.1f} s; "
              f"removed {r['removed_at_boundaries']} (frac {r['boundary_removed_frac']:.5f}); "
              f"density uncorrected {r['density_ratio_uncorrected']:.5f}, plain {r['density_ratio_plain']:.5f}; "
              + ", ".join(f"{c['name']}={c['value']:.6g} ({c['status']})" for c in r["checks"]))
        assert code == 0
        assert_all_pass(r, multi=True)
        f = r["removed_at_boundaries"] / (r["n_atoms"] + r["removed_at_boundaries"])
        assert checks(r)["density_ratio"]["value"] == pytest.approx(
            r["density_ratio_uncorrected"] + r["density_ratio_removed"], abs=1e-12)
        print(f"  density check {checks(r)['density_ratio']['value']:.5f}; "
              f"old formula uncorrected / (1 - f) {r['density_ratio_uncorrected'] / (1 - f):.5f}")
        results.append((r, elapsed))
    r, elapsed = results[0]
    assert elapsed < 60
    assert r["box_A"] == [246.0, 246.0, 200.0]
    assert 650_000 < r["n_atoms"] < 750_000
    grains = json.loads((run_dir(r) / "grains.json").read_text())
    assert grains["scan"] == {"shape": [16, 16], "step_A": 10.0, "origin_xy_A": [48.0, 48.0]}


def test_run_all_kills_builds_at_the_deadline_and_on_stop(tmp_path, monkeypatch):
    # a fake main.py that writes its pid and sleeps; _run_all must kill it at the
    # deadline, and also when the stop event is set
    fake = tmp_path / "kit"
    fake.mkdir()
    (fake / "main.py").write_text(
        "import os, sys, time\nfrom pathlib import Path\n"
        "Path(sys.argv[1]).write_text(str(os.getpid()))\ntime.sleep(120)\n", encoding="utf-8")
    monkeypatch.setattr(lib, "KIT_DIR", fake)

    def gone(pid_file):
        pid = int(pid_file.read_text())
        return not Path(f"/proc/{pid}").exists()

    # both cases at once, each in its own folder
    out = {}
    stop = threading.Event()
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    ta = threading.Thread(target=lambda: out.update(
        a=_run_all(tmp_path / "a", {"a": ("r", [str(tmp_path / "a.pid")], None)}, deadline_s=1.0)))
    tb = threading.Thread(target=lambda: out.update(
        b=_run_all(tmp_path / "b", {"b": ("r", [str(tmp_path / "b.pid")], None)}, stop=stop)))
    t0 = time.time()
    ta.start()
    tb.start()
    threading.Timer(1.0, stop.set).start()
    ta.join(60)
    tb.join(60)
    assert out == {"a": {}, "b": {}} and time.time() - t0 < 30
    assert gone(tmp_path / "a.pid") and gone(tmp_path / "b.pid")


def test_conftest_starts_builds_only_for_tests_that_use_shared():
    import importlib.util

    spec = importlib.util.spec_from_file_location("atoms_kit_test_conftest", Path(__file__).parent / "conftest.py")
    conf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(conf)

    class Item:
        def __init__(self, names):
            self.fixturenames = names

    a, b = Item(["env"]), Item(["shared", "env"])
    assert conf.first_shared_item([a]) is None
    assert conf.first_shared_item([]) is None
    assert conf.first_shared_item([a, b]) is b


def test_convert_warning_of_a_flag_only_does_not_call_an_inside_pair_a_distance_across_the_faces(env):
    # a methane-like molecule in a big box with the builder's F flag: the closest pair is the C-H bond
    # inside the box, and no pair across the faces is that close
    core = lib.load("core", "atoms_core.py")
    tool = lib.load("tool", "atoms_tool.py")
    pos = np.array([[10, 10, 10], [11.09, 10, 10], [9.6, 11.0, 10], [9.6, 9.5, 11.0], [9.6, 9.5, 9.0]], dtype=float)
    box = np.array([40.0, 48.0, 48.0])
    Path("mol.extxyz").write_text(core.extxyz_text(
        pos, ["C", "H"], np.array([0, 1, 1, 1, 1]), np.zeros(5, dtype=int), np.zeros(5, dtype=int), box,
        pbc=(False, True, True), pbc_tested=True), encoding="utf-8")
    text = tool.cmd_convert("mol.extxyz", "mol.cif")["warning"]
    assert "marked not periodic in x (pbc flag F)" in text
    assert "(across the box faces)" not in text and "as close as" not in text
    assert "no pair across the box faces is closer than" in text and f"inside the box is {core.min_distance(pos):.2f} A" in text


def test_convert_warns_about_the_flag_of_a_one_atom_file(env):
    core = lib.load("core", "atoms_core.py")
    tool = lib.load("tool", "atoms_tool.py")
    one = lambda tested: core.extxyz_text(  # noqa: E731
        np.zeros((1, 3)), ["Au"], np.array([0]), np.zeros(1, dtype=int), np.zeros(1, dtype=int),
        np.array([5.0, 5.0, 5.0]), pbc=(False, False, False), pbc_tested=tested)
    Path("one.extxyz").write_text(one(True), encoding="utf-8")
    text = tool.cmd_convert("one.extxyz", "one.cif")["warning"]
    assert "marked not periodic in x y z (pbc flag F)" in text and "periodic in all three directions" in text
    Path("one_old.extxyz").write_text(one(False), encoding="utf-8")
    assert "warning" not in tool.cmd_convert("one_old.extxyz", "one_old.cif")
