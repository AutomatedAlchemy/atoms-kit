"""main.py without numpy: advertise guard, argument parsing, skill text, cifsearch call
with a fake, the nearest-seed rule of `info --at`, box arithmetic and the atom limit."""
import json
import math
import shlex
import subprocess
import sys
import time
from pathlib import Path

import pytest

import atoms_kit_testlib as lib

KIT_DIR = lib.KIT_DIR


@pytest.fixture()
def m():
    return lib.main_module()


def test_advertise_is_fast_and_complete():
    t0 = time.time()
    proc = subprocess.run([sys.executable, str(KIT_DIR / "main.py"), "--advertise"],
                          capture_output=True, text=True, timeout=10)
    elapsed = time.time() - t0
    assert proc.returncode == 0, proc.stderr
    assert elapsed < 5.0
    data = json.loads(proc.stdout)
    assert len(data) == 1
    entry = data[0]
    assert entry["alias"] == "atoms-kit"
    assert entry["skill_name"] == "atoms-kit"
    assert entry["capability"] == "simulation"
    assert entry["tags"] == ["CLI"]
    assert entry["skill_status"] in ("absent", "current", "stale")


def test_advertise_guard_comes_before_heavy_imports():
    text = (KIT_DIR / "main.py").read_text(encoding="utf-8")
    guard = text.index('if "--advertise" in sys.argv:')
    assert text.index("import argparse") > guard
    assert text.index("_load_simrun()\n") > guard
    assert "\nimport numpy" not in text and "\nfrom numpy" not in text


def test_simrun_copy_is_identical():
    shared = KIT_DIR.parent / "simrun" / "simrun.py"
    if not shared.is_file():
        pytest.skip("no simrun/simrun.py next to the kit")
    assert (KIT_DIR / "simrun.py").read_bytes() == shared.read_bytes()


def _skill_commands(m):
    cmds = []
    for line in m.SKILL_MD_CONTENT.splitlines():
        if line.startswith(m.CMD + " "):
            cmds.append(shlex.split(line[len(m.CMD) + 1:], comments=True))
    return cmds


def test_every_skill_command_parses(m):
    cmds = _skill_commands(m)
    assert len(cmds) >= 15
    parser = m.build_parser()
    seen = set()
    for argv in cmds:
        args = parser.parse_args(argv)
        assert args.command, argv
        seen.add(args.command)
    for name in ("bulk", "from-cif", "orient", "bicrystal", "polycrystal", "info", "convert",
                 "doctor", "runs", "status", "collect"):
        assert name in seen, name


def test_print_skill_has_resolved_paths(m, capsys):
    assert m.main(["--print-skill"]) == 0
    out = capsys.readouterr().out
    assert out == m.SKILL_MD_CONTENT
    assert "{CMD}" not in out and "{FIXTURE_CIF}" not in out
    assert str(Path.home()) not in out and "Py3EnvShare" not in out
    assert "\natoms-kit setup-venv\n" in out
    assert out.startswith("---\nname: atoms-kit\n")
    assert "German" in out


def test_parse_builders(m):
    p = m.build_parser()
    a = p.parse_args(["bulk", "--element", "Au", "--size", "2", "3", "4", "--no-lmp", "--min-dist", "1.5"])
    assert a.size == [2, 3, 4] and a.lmp is False and a.min_dist == "1.5"
    a = p.parse_args(["orient", "--element", "Au", "--zone", "1", "1", "2", "--x", "1", "-1", "0",
                      "--box", "10", "10", "10"])
    assert a.zone == [1, 1, 2] and a.x == [1, -1, 0] and a.from_ is None
    a = p.parse_args(["orient", "--from", "atoms-kit:bulk-1", "--rotate-z", "17", "--box", "1", "2", "3"])
    assert a.from_ == "atoms-kit:bulk-1" and a.rotate_z == 17.0
    with pytest.raises(SystemExit):
        p.parse_args(["orient", "--element", "Au", "--zone", "0", "0", "1", "--quat", "1", "0", "0", "0",
                      "--box", "1", "1", "1"])
    with pytest.raises(SystemExit):
        p.parse_args(["bulk", "--element", "Au", "--size", "1", "1", "1", "--box", "1", "1", "1"])
    a = p.parse_args(["bicrystal", "--element", "Au", "--box", "224", "224", "100", "--theta", "2",
                      "--axis", "x", "--quat0", "1", "0", "0", "0", "--boundary-x", "100"])
    assert a.axis == "x" and a.quat0 == [1, 0, 0, 0] and a.seed == 0 and a.boundary_x == 100
    for old in ("twist", "tilt"):
        with pytest.raises(SystemExit):
            p.parse_args(["bicrystal", "--element", "Au", "--box", "1", "1", "1", "--theta", "2", "--axis", old])
    a = p.parse_args(["polycrystal", "--mode", "layered", "--element", "Au", "--layers", "2",
                      "--thickness-nm", "10", "12", "--grains", "12", "--scan", "16x16", "--seed", "3"])
    assert a.thickness_nm == [10, 12] and a.step == 10 and a.margin == 48
    a = p.parse_args(["info", "last", "--at", "1.5", "2"])
    assert a.at == [1.5, 2.0]
    a = p.parse_args(["convert", "last", "-o", "x.lmp"])
    assert a.output == "x.lmp"


class _Capture:
    def __init__(self):
        self.calls = []

    def __call__(self, args, calc, params, inputs=()):
        self.calls.append((calc, params, list(inputs)))
        return 0


AU = {"cell_A": [[4.08, 0, 0], [0, 4.08, 0], [0, 0, 4.08]], "number_density_A3": 4 / 4.08 ** 3,
      "d_nn_A": 4.08 / math.sqrt(2), "cellpar": [4.08, 4.08, 4.08, 90, 90, 90], "formula": "Au",
      "a_source": "test"}


def test_layered_scan_box_and_block(m, monkeypatch, tmp_path):
    lib.setup_env(monkeypatch, tmp_path, engine=False)
    cap = _Capture()
    monkeypatch.setattr(m, "resolve_lattice", lambda args: dict(AU))
    monkeypatch.setattr(m, "run_build", cap)
    code = m.main(["polycrystal", "--mode", "layered", "--element", "Au", "--layers", "2",
                   "--thickness-nm", "10", "--grains", "12", "--scan", "16x8", "--step", "10",
                   "--margin", "48", "--seed", "1"])
    assert code == 0
    calc, params, _ = cap.calls[0]
    assert calc == "polycrystal"
    # hand: lateral = (N - 1) * step + 2 * margin, NX = 8 along x, NY = 16 along y
    assert params["box_A"] == [7 * 10 + 96, 15 * 10 + 96, 200.0]
    assert params["scan"] == {"shape": [16, 8], "step_A": 10.0, "origin_xy_A": [48.0, 48.0]}
    assert params["n_grains_requested"] == 24
    assert params["min_dist_A"] == 2.0                    # min(2.0, 0.7 * 2.885)
    code = m.main(["polycrystal", "--mode", "layered", "--element", "Au", "--layers", "2",
                   "--thickness-nm", "10", "--grains", "12", "--scan", "16x16", "--side", "100",
                   "--seed", "1"])
    assert code == 1


def test_min_dist_auto_uses_nearest_neighbour(m):
    class A:
        min_dist = "auto"
    assert m.min_dist_of(A, {"d_nn_A": 2.5}) == pytest.approx(1.75)
    assert m.min_dist_of(A, {"d_nn_A": 4.0}) == 2.0
    A.min_dist = "1.2"
    assert m.min_dist_of(A, {"d_nn_A": 4.0}) == 1.2


def test_size_box_uses_the_cell_diagonal(m):
    hexcell = {"cell_A": [[3.0, 0, 0], [-1.5, 3.0 * math.sqrt(3) / 2, 0], [0, 0, 5.0]]}
    assert m.box_from_size(hexcell, [2, 2, 3]) == pytest.approx([6.0, 3.0 * math.sqrt(3), 15.0])


def test_atom_limit_needs_yes(m, monkeypatch, tmp_path, capsys):
    lib.setup_env(monkeypatch, tmp_path, engine=False)
    cap = _Capture()
    monkeypatch.setattr(m, "resolve_lattice", lambda args: dict(AU))
    monkeypatch.setattr(m, "run_build", cap)
    code = m.main(["bulk", "--element", "Au", "--box", "500", "500", "500"])
    err = capsys.readouterr()
    assert code == 1
    assert "--yes" in err.err
    assert "estimated atoms: 7,361,893" in err.out      # 4 / 4.08^3 * 500^3
    assert m.main(["bulk", "--element", "Au", "--box", "500", "500", "500", "--yes"]) == 0


def test_orientations_file(m, tmp_path):
    f = tmp_path / "q.txt"
    f.write_text("# w x y z\n1 0 0 0\n0.5 0.5 0.5 0.5\n", encoding="utf-8")
    assert m.read_orientations(str(f)) == [[1, 0, 0, 0], [0.5, 0.5, 0.5, 0.5]]
    g = tmp_path / "q.json"
    g.write_text(json.dumps({"grains": [{"grain_id": 1, "quat": [0, 1, 0, 0]},
                                        {"grain_id": 0, "quat": [1, 0, 0, 0]}]}), encoding="utf-8")
    assert m.read_orientations(str(g)) == [[1, 0, 0, 0], [0, 1, 0, 0]]


# ── cifsearch with a fake ───────────────────────────────────────────────────

FAKE_CIFSEARCH = '''
import json, shutil, sys
from pathlib import Path
argv = sys.argv[1:]
Path(sys.argv[0]).with_name("argv.json").write_text(json.dumps(argv))
assert argv[0] == "get", argv
ref = argv[1]
out = Path(argv[argv.index("-o") + 1])
out.mkdir(parents=True, exist_ok=True)
if ref == "cod:404":
    print(f"{ref}: not found", file=sys.stderr)
    sys.exit(1)
dest = out / ("%s.cif" % ref.replace(":", "_"))
shutil.copy(FIXTURE, dest)
print(json.dumps({"ref": ref, "path": str(dest), "cached": False}))
'''


@pytest.fixture()
def fake_cifsearch(tmp_path, monkeypatch):
    script = tmp_path / "fake" / "main.py"
    script.parent.mkdir()
    script.write_text(f"FIXTURE = {str(KIT_DIR / 'data' / 'mg_hcp.cif')!r}\n" + FAKE_CIFSEARCH,
                      encoding="utf-8")
    monkeypatch.setenv("ATOMS_KIT_CIFSEARCH", str(script))
    monkeypatch.setenv("ATOMS_KIT_CIFSEARCH_PYTHON", sys.executable)
    return script


def test_cifsearch_call_with_fake(m, fake_cifsearch, tmp_path):
    out = tmp_path / "dl"
    out.mkdir()
    path = m.fetch_cif("cod:1559964", out)
    assert path == out / "cod_1559964.cif"
    assert path.read_bytes() == (KIT_DIR / "data" / "mg_hcp.cif").read_bytes()
    argv = json.loads(fake_cifsearch.with_name("argv.json").read_text())
    assert argv == ["get", "cod:1559964", "-o", str(out), "--json"]
    with pytest.raises(m.SimrunError, match="not found"):
        m.fetch_cif("cod:404", out)


def test_ref_or_path(m, tmp_path):
    assert m.looks_like_ref("cod:1559964")
    assert m.looks_like_ref("1559964")
    assert not m.looks_like_ref(str(KIT_DIR / "data" / "mg_hcp.cif"))
    assert not m.looks_like_ref("./some/file.cif")


def test_from_cif_ref_goes_through_cifsearch(m, fake_cifsearch, monkeypatch, tmp_path):
    lib.setup_env(monkeypatch, tmp_path, engine=False)
    cap = _Capture()
    seen = {}

    def fake_resolve(args):
        seen["cif"] = Path(args.cif_path).read_bytes()
        return dict(AU)

    monkeypatch.setattr(m, "resolve_lattice", fake_resolve)
    monkeypatch.setattr(m, "run_build", cap)
    assert m.main(["from-cif", "cod:9008506", "--size", "1", "1", "1"]) == 0
    assert seen["cif"] == (KIT_DIR / "data" / "mg_hcp.cif").read_bytes()
    calc, params, inputs = cap.calls[0]
    assert calc == "from-cif" and params["cif_ref"] == "cod:9008506"
    assert inputs[0][0] == "cif"


# ── nearest-seed rule of info --at ─────────────────────────────────────────

def _layered_desc():
    return {
        "kind": "layered", "assignment": "nearest_seed_xy_per_layer", "box_A": [100, 100, 30],
        "layers": [{"layer": 0, "z0_A": 0.0, "z1_A": 10.0, "grains": [0, 1]},
                   {"layer": 1, "z0_A": 10.0, "z1_A": 30.0, "grains": [2, 3, 4]}],
        "grains": [
            {"grain_id": 0, "layer": 0, "cell": 0, "seed_A": [20, 50], "quat": [1, 0, 0, 0]},
            {"grain_id": 1, "layer": 0, "cell": 1, "seed_A": [80, 50], "quat": [0, 1, 0, 0]},
            {"grain_id": 2, "layer": 1, "cell": 0, "seed_A": [10, 10], "quat": [1, 0, 0, 0]},
            {"grain_id": 3, "layer": 1, "cell": 1, "seed_A": [90, 10], "quat": [1, 0, 0, 0]},
            {"grain_id": 4, "layer": 1, "cell": 2, "seed_A": [50, 90], "quat": [1, 0, 0, 0]},
        ],
    }


def test_grains_at_layered_hand_cases(m):
    d = _layered_desc()
    rows = m.grains_at(d, 45.0, 20.0)
    # layer 0: 25 from seed 0, 35 from seed 1 -> grain 0
    # layer 1: |(35,10)|^2 = 1325, |(-45,10)|^2 = 2125, |(-5,-70)|^2 = 4925 -> grain 2
    assert [(r["layer"], r["grain_id"], r["z_range_A"]) for r in rows] == [(0, 0, [0.0, 10.0]), (1, 2, [10.0, 30.0])]
    rows = m.grains_at(d, 55.0, 80.0)
    assert [r["grain_id"] for r in rows] == [1, 4]
    rows = m.grains_at(d, 50.0, 50.0)                    # tie in layer 0 -> listed first
    assert rows[0]["grain_id"] == 0


def test_grains_at_voronoi3d_along_the_beam(m):
    d = {"kind": "voronoi3d", "assignment": "nearest_seed_xyz", "box_A": [50, 50, 40],
         "layers": [{"layer": 0, "z0_A": 0.0, "z1_A": 40.0, "grains": [0, 1, 2]}],
         "grains": [{"grain_id": 0, "layer": 0, "cell": 0, "seed_A": [10, 10, 5], "quat": [1, 0, 0, 0]},
                    {"grain_id": 1, "layer": 0, "cell": 1, "seed_A": [10, 10, 25], "quat": [1, 0, 0, 0]},
                    {"grain_id": 2, "layer": 0, "cell": 2, "seed_A": [45, 45, 35], "quat": [1, 0, 0, 0]}]}
    rows = m.grains_at(d, 10.0, 10.0)
    # on the seeds' line: boundary between 0 and 1 at z = 15; grain 2 is 35*sqrt(2) away in xy
    # and wins only where (z-25)^2 > 2450 + (z-35)^2, i.e. z > 152.5: never inside the box
    assert [(r["grain_id"], r["z_range_A"]) for r in rows] == [(0, [0.0, 15.0]), (1, [15.0, 40.0])]


def test_info_at_on_a_run_folder(m, tmp_path, monkeypatch, capsys):
    lib.setup_env(monkeypatch, tmp_path, engine=False)
    run = tmp_path / "runs" / "polycrystal-1"
    run.mkdir(parents=True)
    (run / "job.json").write_text(json.dumps({"kit": "atoms-kit", "calculation": "polycrystal"}))
    (run / "grains.json").write_text(json.dumps(_layered_desc()))
    assert m.main(["info", str(run), "--at", "45", "20", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert [g["grain_id"] for g in data["grains"]] == [0, 2]


# ── input checks before any run folder exists ──────────────────────────────

@pytest.mark.parametrize("argv,needle", [
    (["orient", "--element", "Au", "--zone", "0", "0", "0", "--box", "20", "20", "20"], "--zone 0 0 0"),
    (["orient", "--element", "Au", "--quat", "0", "0", "0", "0", "--box", "20", "20", "20"], "--quat 0 0 0 0"),
    (["orient", "--element", "Au", "--zone", "1", "1", "0", "--x", "2", "2", "0", "--box", "20", "20", "20"],
     "parallel"),
    (["orient", "--element", "Au", "--quat", "1", "0", "0", "0", "--x", "1", "0", "0", "--box", "20", "20", "20"],
     "--x applies only together with --zone"),
    (["orient", "--element", "Au", "--rotate-z", "5", "--x", "1", "0", "0", "--box", "20", "20", "20"],
     "--x applies only together with --zone"),
    (["orient", "--from", "last", "--a", "4", "--zone", "0", "0", "1", "--box", "20", "20", "20"], "--a applies"),
    (["orient", "--cif", "x.cif", "--structure", "fcc", "--zone", "0", "0", "1", "--box", "20", "20", "20"],
     "--structure applies"),
    (["bicrystal", "--element", "Au", "--box", "20", "20", "20", "--theta", "nan", "--axis", "z"], "--theta"),
    (["bicrystal", "--element", "Au", "--box", "20", "20", "20", "--theta", "1", "--axis", "z",
      "--quat0", "0", "0", "0", "0"], "--quat0 0 0 0 0"),
    (["bulk", "--element", "Au", "--box", "inf", "10", "10"], "--box"),
    (["bulk", "--element", "Au", "--a", "0", "--box", "10", "10", "10"], "--a 0"),
    (["bulk", "--element", "Au", "--a", "-4.08", "--box", "10", "10", "10"], "--a -4.08"),
])
def test_bad_input_is_refused_before_a_run_folder(m, monkeypatch, tmp_path, capsys, argv, needle):
    lib.setup_env(monkeypatch, tmp_path, engine=False)
    monkeypatch.setattr(m, "resolve_lattice", lambda args: dict(AU))
    started = []
    monkeypatch.setattr(m.simrun, "run_calculation", lambda *a, **k: started.append(a))
    assert m.main(argv) == 1
    err = capsys.readouterr().err
    assert err.startswith("error: ") and needle in err and "Traceback" not in err, err
    assert not started
    assert not (tmp_path / "runs").exists() or not any((tmp_path / "runs").iterdir())


@pytest.mark.parametrize("content", ["[1,2", "5", '["abcd", "efgh"]', '[[1, 0, 0]]', '[[0, 0, 0, 0]]',
                                     '{"grains": 3}', "1 0 0 zero\n"])
def test_bad_orientations_file_is_one_error_line(m, tmp_path, content):
    f = tmp_path / "q.json"
    f.write_text(content, encoding="utf-8")
    with pytest.raises(m.SimrunError, match="--orientations"):
        m.read_orientations(str(f))
    with pytest.raises(m.SimrunError, match="--orientations"):
        m.read_orientations(str(tmp_path / "missing.json"))


@pytest.mark.parametrize("content", ["garbage", '{"grains": 3}', "[]"])
def test_damaged_grains_json_gives_one_error_line(m, tmp_path, monkeypatch, capsys, content):
    lib.setup_env(monkeypatch, tmp_path, engine=False)
    run = tmp_path / "runs" / "polycrystal-1"
    run.mkdir(parents=True)
    (run / "job.json").write_text(json.dumps({"kit": "atoms-kit", "calculation": "polycrystal"}))
    (run / "grains.json").write_text(content)
    assert m.main(["info", str(run), "--at", "1", "1"]) == 1
    err = capsys.readouterr().err
    assert "not a valid grains.json" in err and "Traceback" not in err


def test_info_at_outside_the_box_is_refused(m, tmp_path, monkeypatch, capsys):
    lib.setup_env(monkeypatch, tmp_path, engine=False)
    run = tmp_path / "runs" / "polycrystal-1"
    run.mkdir(parents=True)
    (run / "job.json").write_text(json.dumps({"kit": "atoms-kit", "calculation": "polycrystal"}))
    (run / "grains.json").write_text(json.dumps(_layered_desc()))     # box 100 x 100
    for x, y in ((120, 50), (50, 100), (-1, 5)):
        assert m.main(["info", str(run), "--at", str(x), str(y)]) == 1
        assert "outside the specimen" in capsys.readouterr().err
    assert m.main(["info", str(run), "--at", "99.9", "0"]) == 0


def test_last_is_the_newest_finished_run(m, tmp_path, monkeypatch):
    lib.setup_env(monkeypatch, tmp_path, engine=False)
    root = tmp_path / "runs"
    for name, created, status in (("bulk-1", "2026-11-13T10:00:00", "done"),
                                  ("orient-1", "2026-11-13T11:00:00", "failed 1")):
        run = root / name
        run.mkdir(parents=True)
        (run / "job.json").write_text(json.dumps({"kit": "atoms-kit", "calculation": name.split("-")[0],
                                                  "created": created}))
        (run / "STATUS").write_text(status + "\n")
    (root / "bulk-1" / "result.json").write_text(json.dumps({"checks_summary": "pass"}))
    run_dir, file_ = m._find_target("last")
    assert run_dir.name == "bulk-1" and file_ is None


def test_cif_with_spaces_is_staged_under_a_clean_name(m, tmp_path, monkeypatch):
    lib.setup_env(monkeypatch, tmp_path, engine=False)
    assert m.safe_file_name("Mg (hcp).cif") == "Mg__hcp_.cif"
    assert m.safe_file_name("-x.cif") == "_-x.cif"
    assert m.safe_file_name("mg_hcp.cif") == "mg_hcp.cif"
    src = tmp_path / "sp ace" / "m g.cif"
    src.parent.mkdir()
    src.write_text("data_x\n", encoding="utf-8")
    seen = []

    def fake_run(kit, calc, params, args, inputs=()):
        for role, path, *_ in inputs:
            seen.append((role, Path(path).name, Path(path).read_text()))
        return {"checks_summary": "pass"}

    monkeypatch.setattr(m.simrun, "run_calculation", fake_run)

    class Args:
        lmp = True
        json = False

    assert m.run_build(Args(), "from-cif", {}, inputs=[("cif", str(src))]) == 0
    assert seen == [("cif", "m_g.cif", "data_x\n")]
    assert not list((tmp_path / "runs").glob(".stage-*"))


# ── check limits as they go into result.json ───────────────────────────────

def _summary(**values):
    base = {"n_atoms": 1000, "box_A": [40, 40, 40], "kind": "layered", "min_dist_A": 2.0,
            "removed_at_boundaries": 0, "grain_atoms": {}, "min_distance_A": 2.05,
            "density_ratio": 0.995, "density_ratio_plain": 0.99, "n_grains": 4, "n_grains_requested": 4,
            "orientation_back_deg": 0.01, "orientation_unmeasured": []}
    base.update(values)
    return base


@pytest.mark.parametrize("values,name,status", [
    ({}, None, "pass"),
    ({"min_distance_A": 1.0}, "min_distance_A", "fail"),
    ({"min_distance_A": 1.9992}, "min_distance_A", "pass"),             # brief: fail below min_dist - 1e-3
    ({"min_distance_A": 1.9988}, "min_distance_A", "fail"),
    ({"density_ratio": 0.95}, "density_ratio", "fail"),
    ({"density_ratio": 0.969}, "density_ratio", "fail"),
    ({"density_ratio": 1.011}, "density_ratio", "fail"),
    ({"density_ratio": 0.98}, "density_ratio", "warn"),
    ({"density_ratio": 0.986}, "density_ratio", "pass"),
    ({"n_grains": 3}, "n_grains", "fail"),
    ({"n_grains": 5}, "n_grains", "fail"),
    ({"orientation_back_deg": 2.0}, "orientation_back_deg", "fail"),
    ({"orientation_back_deg": 0.51}, "orientation_back_deg", "fail"),
    ({"orientation_back_deg": 180.0, "orientation_unmeasured": [2]}, "orientation_back_deg", "fail"),
    # more than one grain: boundary_removed_frac warns above 0.05, fails above 0.20
    ({"removed_at_boundaries": 60, "n_atoms": 940, "density_ratio": 0.94}, "boundary_removed_frac", "warn"),
    ({"removed_at_boundaries": 210, "n_atoms": 790, "density_ratio": 0.78}, "boundary_removed_frac", "fail"),
    ({"boundary_removed_frac": 0.199, "density_ratio": 0.80}, "boundary_removed_frac", "warn"),  # value wins
    # hand: kept + removed window-weighted: 0.97 + 0.02 = 0.99 (pass); 0.95 + 0.019 = 0.969
    # (fail); 0.962 + 0.02 = 0.982 (warn); 0.995 + 0.02 = 1.015 (fail)
    ({"removed_at_boundaries": 20, "n_atoms": 980, "density_ratio": 0.97, "density_ratio_removed": 0.02},
     None, "pass"),
    ({"removed_at_boundaries": 20, "n_atoms": 980, "density_ratio": 0.95, "density_ratio_removed": 0.019},
     "density_ratio", "fail"),
    ({"removed_at_boundaries": 20, "n_atoms": 980, "density_ratio": 0.962, "density_ratio_removed": 0.02},
     "density_ratio", "warn"),
    ({"removed_at_boundaries": 20, "n_atoms": 980, "density_ratio": 0.995, "density_ratio_removed": 0.02},
     "density_ratio", "fail"),
    # summary.json without density_ratio_removed (older runs): density_ratio / (1 - f)
    # hand: 0.98 / (1 - 0.02) = 1.0; 0.95 / 0.98 = 0.9694 (fail); 0.962 / 0.98 = 0.9816 (warn)
    ({"removed_at_boundaries": 20, "n_atoms": 980, "density_ratio": 0.98}, None, "pass"),
    ({"removed_at_boundaries": 20, "n_atoms": 980, "density_ratio": 0.95}, "density_ratio", "fail"),
    ({"removed_at_boundaries": 20, "n_atoms": 980, "density_ratio": 0.962}, "density_ratio", "warn"),
    ({"removed_at_boundaries": 20, "n_atoms": 980, "density_ratio": 0.995}, "density_ratio", "fail"),
])
def test_collect_build_check_limits(m, tmp_path, values, name, status):
    (tmp_path / "summary.json").write_text(json.dumps(_summary(**values)), encoding="utf-8")
    out = m.collect_build(tmp_path, {"params": {"lattice": {}}})
    st = {c["name"]: c["status"] for c in out["checks"]}
    assert set(st) == {"min_distance_A", "density_ratio", "n_grains", "orientation_back_deg",
                       "boundary_removed_frac"}
    for n, s in st.items():
        assert s == (status if n == name else "pass"), (n, s)
    summary = m.simrun.checks_summary(out["checks"])
    assert m.simrun.result_exit_code({"checks_summary": summary}) == (3 if status == "fail" else 0)


def test_density_correction_values_and_one_grain_unchanged(m, tmp_path):
    (tmp_path / "summary.json").write_text(json.dumps(_summary(
        removed_at_boundaries=25, n_atoms=975, density_ratio=0.975, density_ratio_plain=0.977,
        density_ratio_removed=0.0262)), encoding="utf-8")
    out = m.collect_build(tmp_path, {"params": {"lattice": {}}})
    c = {x["name"]: x for x in out["checks"]}
    # hand: f = 25 / 1000 = 0.025; check value 0.975 + 0.0262 = 1.0012 (not 0.975 / 0.975)
    assert c["boundary_removed_frac"]["value"] == pytest.approx(0.025, abs=1e-15)
    assert c["density_ratio"]["value"] == pytest.approx(1.0012, abs=1e-12)
    assert out["boundary_removed_frac"] == pytest.approx(0.025, abs=1e-15)
    assert out["density_ratio_uncorrected"] == 0.975 and out["density_ratio_plain"] == 0.977
    assert out["density_ratio_removed"] == 0.0262
    note = c["density_ratio"]["note"]
    assert "0.97500" in note and "0.02620" in note and "0.97700" in note
    assert "older correction" not in note
    assert "grow" in c["boundary_removed_frac"]["note"] and "25 atoms" in c["boundary_removed_frac"]["note"]
    assert "2.50 %" in m.format_build({**out, "calculation": "x"})
    # one grain: no correction, no boundary check; 0.98 stays a warning
    (tmp_path / "summary.json").write_text(json.dumps(_summary(
        n_grains=1, n_grains_requested=1, density_ratio=0.98)), encoding="utf-8")
    out = m.collect_build(tmp_path, {"params": {"lattice": {}}})
    c = {x["name"]: x for x in out["checks"]}
    assert set(c) == {"min_distance_A", "density_ratio", "n_grains", "orientation_back_deg"}
    assert c["density_ratio"]["value"] == 0.98 and c["density_ratio"]["status"] == "warn"
    assert "density_ratio_uncorrected" not in out


def test_old_summary_without_removed_weight_falls_back_and_says_so(m, tmp_path):
    # hand: f = 120 / 1000 = 0.12; no density_ratio_removed -> 0.86 / 0.88 = 0.97727
    (tmp_path / "summary.json").write_text(json.dumps(_summary(
        removed_at_boundaries=120, n_atoms=880, density_ratio=0.86)), encoding="utf-8")
    out = m.collect_build(tmp_path, {"params": {"lattice": {}}})
    c = {x["name"]: x for x in out["checks"]}
    assert c["density_ratio"]["value"] == pytest.approx(0.86 / 0.88, abs=1e-12)
    assert "older correction" in c["density_ratio"]["note"]
    assert "runs low by up to about 3 %" in c["density_ratio"]["note"]
    assert "density_ratio_removed" not in out
    # the same counts with the weighted sum: 0.86 + 0.135 = 0.995, no fallback sentence
    (tmp_path / "summary.json").write_text(json.dumps(_summary(
        removed_at_boundaries=120, n_atoms=880, density_ratio=0.86, density_ratio_removed=0.135)),
        encoding="utf-8")
    c = {x["name"]: x for x in m.collect_build(tmp_path, {"params": {"lattice": {}}})["checks"]}
    assert c["density_ratio"]["value"] == pytest.approx(0.995, abs=1e-12)
    assert "runs low" not in c["density_ratio"]["note"]
    skill = m.SKILL_MD_CONTENT.replace("\n", " ")
    assert "runs low" not in skill and "density_ratio + density_ratio_removed" in skill
    assert "1.7-2.5 %" in m.SKILL_MD_CONTENT


# ── engine resolution and setup-venv ────────────────────────────────────────

def _fake_venv(root):
    py = root / "bin" / "python"
    py.parent.mkdir(parents=True)
    py.write_text("#!/bin/sh\n", encoding="utf-8")
    py.chmod(0o755)
    return py


def test_engine_env_wins_over_the_venv(m, monkeypatch, tmp_path):
    _fake_venv(tmp_path / "venv")
    monkeypatch.setattr(m, "VENV_DIR", tmp_path / "venv")
    monkeypatch.setenv("ATOMS_KIT_PYTHON", "/some/python")
    assert m.engine_source() == ("/some/python", "ATOMS_KIT_PYTHON")
    assert m._engine_cmd() == "/some/python"


def test_engine_falls_back_to_the_venv(m, monkeypatch, tmp_path):
    py = _fake_venv(tmp_path / "venv")
    monkeypatch.setattr(m, "VENV_DIR", tmp_path / "venv")
    monkeypatch.delenv("ATOMS_KIT_PYTHON", raising=False)
    cmd, where = m.engine_source()
    assert cmd == str(py) and str(tmp_path / "venv") in where
    assert m.simrun.engine_argv(m.KIT, "atoms-python") == [str(py)]


def test_no_engine_names_setup_venv(m, monkeypatch, tmp_path):
    monkeypatch.setattr(m, "VENV_DIR", tmp_path / "none")
    monkeypatch.delenv("ATOMS_KIT_PYTHON", raising=False)
    assert m.engine_source() == (None, None)
    with pytest.raises(m.SimrunError, match="atoms-kit setup-venv"):
        m.simrun.engine_argv(m.KIT, "atoms-python")


def test_doctor_says_to_run_setup_venv(m, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(m, "VENV_DIR", tmp_path / "none")
    monkeypatch.delenv("ATOMS_KIT_PYTHON", raising=False)
    monkeypatch.setenv("ATOMS_KIT_RUNS", str(tmp_path / "runs"))
    assert m.main(["doctor"]) == 1
    out = capsys.readouterr().out
    assert "NOT OK" in out and "atoms-kit setup-venv" in out


def test_requirements_engine_lists_the_engine_packages():
    lines = [ln.split("#")[0].strip() for ln in
             (KIT_DIR / "requirements-engine.txt").read_text(encoding="utf-8").splitlines()]
    names = sorted(ln.split(">=")[0] for ln in lines if ln)
    assert names == ["ase", "numpy", "scipy", "spglib"]
    assert all(">=" in ln for ln in lines if ln)


class _FakePip:
    """Stands in for subprocess.run in setup-venv: `-m venv DIR` makes DIR/bin/python,
    `-m pip install -r FILE` is recorded."""

    def __init__(self, fail_pip=False):
        self.calls = []
        self.fail_pip = fail_pip

    def __call__(self, argv, **kw):
        self.calls.append([str(a) for a in argv])
        if argv[1:3] == ["-m", "venv"]:
            _fake_venv(Path(argv[3]))
        rc = 1 if (self.fail_pip and "pip" in argv) else 0
        return subprocess.CompletedProcess(argv, rc, "", "no matching distribution" if rc else "")


def test_setup_venv_creates_the_venv_and_installs(m, monkeypatch, tmp_path, capsys):
    venv = tmp_path / "share" / "venv"
    monkeypatch.setattr(m, "VENV_DIR", venv)
    monkeypatch.delenv("ATOMS_KIT_PYTHON", raising=False)
    monkeypatch.setenv("ATOMS_KIT_RUNS", str(tmp_path / "runs"))
    fake = _FakePip()
    monkeypatch.setattr(m.subprocess, "run", fake)
    m.cmd_setup_venv(m.build_parser().parse_args(["setup-venv"]))
    assert fake.calls[0] == [sys.executable, "-m", "venv", str(venv)]
    assert fake.calls[1] == [str(venv / "bin" / "python"), "-m", "pip", "install", "-r",
                             str(KIT_DIR / "requirements-engine.txt")]
    assert m.engine_source()[0] == str(venv / "bin" / "python")
    assert "engine ready" in capsys.readouterr().out


def test_setup_venv_reuses_an_existing_venv_and_force_recreates_it(m, monkeypatch, tmp_path):
    venv = tmp_path / "venv"
    _fake_venv(venv)
    monkeypatch.setattr(m, "VENV_DIR", venv)
    monkeypatch.setenv("ATOMS_KIT_RUNS", str(tmp_path / "runs"))
    fake = _FakePip()
    monkeypatch.setattr(m.subprocess, "run", fake)
    m.cmd_setup_venv(m.build_parser().parse_args(["setup-venv"]))
    assert not any(c[1:3] == ["-m", "venv"] for c in fake.calls)
    fake.calls.clear()
    m.cmd_setup_venv(m.build_parser().parse_args(["setup-venv", "--force"]))
    assert fake.calls[0][1:3] == ["-m", "venv"]


def test_setup_venv_reports_a_pip_failure(m, monkeypatch, tmp_path):
    monkeypatch.setattr(m, "VENV_DIR", tmp_path / "venv")
    monkeypatch.setattr(m.subprocess, "run", _FakePip(fail_pip=True))
    with pytest.raises(m.SimrunError, match="pip install failed"):
        m.cmd_setup_venv(m.build_parser().parse_args(["setup-venv"]))


def test_cifsearch_on_path_and_missing(m, monkeypatch, tmp_path):
    monkeypatch.delenv("ATOMS_KIT_CIFSEARCH", raising=False)
    monkeypatch.setattr(m.shutil, "which", lambda name: None)
    with pytest.raises(m.SimrunError, match="ATOMS_KIT_CIFSEARCH"):
        m.cifsearch_cmd()
    monkeypatch.setattr(m.shutil, "which", lambda name: "/usr/bin/cifsearch")
    assert m.cifsearch_cmd() == ["/usr/bin/cifsearch"]
