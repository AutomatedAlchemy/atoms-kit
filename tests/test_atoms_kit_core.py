"""atoms_core with numpy: quaternion convention, lattices, fill, boundary removal, file
writers, and the four checks on intact and on damaged structures."""
import copy
import functools
import math

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
pytest.importorskip("ase")
pytest.importorskip("spglib")

import atoms_kit_testlib as lib  # noqa: E402

core = lib.load("core", "atoms_core.py")
A = 4.08


def test_quaternion_convention_hand_case():
    # contract: q = (cos 8.5°, 0, 0, sin 8.5°) puts crystal [100] at lab (cos 17°, sin 17°, 0)
    q = [math.cos(math.radians(8.5)), 0.0, 0.0, math.sin(math.radians(8.5))]
    R = core.quat_to_matrix(q)
    assert R @ [1, 0, 0] == pytest.approx([math.cos(math.radians(17)), math.sin(math.radians(17)), 0], abs=1e-12)
    # 90° about x: crystal y goes to lab z
    h = math.sqrt(0.5)
    assert core.quat_to_matrix([h, h, 0, 0]) @ [0, 1, 0] == pytest.approx([0, 0, 1], abs=1e-12)


def test_matrix_quat_round_trip_and_product():
    qs = core.random_quats(7, 20)
    assert np.all(qs[:, 0] >= 0)
    for q in qs:
        assert core.matrix_to_quat(core.quat_to_matrix(q)) == pytest.approx(q, abs=1e-12)
    a, b = qs[0], qs[1]
    assert core.quat_to_matrix(core.quat_mul(a, b)) == pytest.approx(
        core.quat_to_matrix(a) @ core.quat_to_matrix(b), abs=1e-12)


def test_zone_rotation_112_and_default_x():
    cell = np.eye(3) * A
    R, xdir, xa = core.zone_rotation(cell, [1, 1, 2])
    assert R @ (np.array([1, 1, 2]) / math.sqrt(6)) == pytest.approx([0, 0, 1], abs=1e-12)
    assert xdir == [1, -1, 0] and xa == {"uvw": [1.0, -1.0, 0.0], "projected": False}
    assert R @ (np.array([1, -1, 0]) / math.sqrt(2)) == pytest.approx([1, 0, 0], abs=1e-12)
    R, xdir, _ = core.zone_rotation(cell, [0, 0, 1])
    assert R == pytest.approx(np.eye(3)) and xdir == [1, 0, 0]
    # hexagonal: [100] and [110] are both of length a; [100] wins, so zone 0 0 1 is the
    # identity, the same orientation as bulk
    hexcell = np.array([[3.2, 0, 0], [-1.6, 3.2 * math.sqrt(3) / 2, 0], [0, 0, 5.2]])
    R, xdir, _ = core.zone_rotation(hexcell, [0, 0, 1])
    assert xdir == [1, 0, 0] and R == pytest.approx(np.eye(3), abs=1e-12)


def test_zone_x_not_normal_is_projected_and_reported():
    # hand: zone [001], x = [111]: lab x is [110]/sqrt2 and [111]/sqrt3 goes to
    # (sqrt(2/3), 0, 1/sqrt3) = (0.8165, 0, 0.5774)
    R, xdir, xa = core.zone_rotation(np.eye(3) * A, [0, 0, 1], [1, 1, 1])
    assert xdir == [1, 1, 1] and xa == {"uvw": [1.0, 1.0, 0.0], "projected": True}
    assert R @ (np.array([1, 1, 1]) / math.sqrt(3)) == pytest.approx([math.sqrt(2 / 3), 0, 1 / math.sqrt(3)],
                                                                       abs=1e-12)
    with pytest.raises(ValueError, match="parallel"):
        core.zone_rotation(np.eye(3) * A, [1, 1, 0], [2, 2, 0])


def test_random_orientations_follow_the_contract():
    # contract: four normal numbers from numpy.random.default_rng(seed), normalised,
    # sign flipped so that w >= 0; written here without the kit's quaternion code
    rng = np.random.default_rng(42)
    want = []
    for _ in range(2 * 3):
        v = rng.normal(size=4)
        v = v / np.sqrt((v * v).sum())
        want.append(-v if v[0] < 0 else v)
    lat = core.lattice_from_element("Au", a=A)
    desc = core.make_description({"kind": "layered", "box_A": [50, 50, 20], "lattice": lat, "seed": 42,
                                  "min_dist_A": 2.0, "layers": 2, "grains": 3, "thickness_A": [10]})
    assert np.array([g["quat"] for g in desc["grains"]]) == pytest.approx(np.array(want), abs=1e-15)


def test_density_ratio_is_not_biased_by_the_box_faces():
    # Au with the lattice at the box corner: a 40 Å edge holds 20 planes of spacing a/2
    # (19.6 fit), so the plain count is (20/19.6)^3 = 1.0612 times n0 V
    lat = core.lattice_from_element("Au", a=A)
    for box, spec in (([40, 40, 40], {}), ([30, 30, 30], {"zone": [1, 1, 2]}),
                      ([50, 50, 30], {"zone": [1, 1, 0]})):
        q = core.single_orientation(lat, spec)[0]
        desc = core.make_description({"kind": "single", "box_A": box, "lattice": lat, "quat": q,
                                      "min_dist_A": 2.0})
        b = core.build(desc)
        v = core.evaluate(b["pos"], b["grain_id"], desc, 1, species=b["species"])
        if not spec:
            assert v["density_ratio_plain"] == pytest.approx((20 / (40 / (A / 2))) ** 3, abs=1e-9)
        assert v["density_ratio_plain"] > 1.01
        assert v["density_ratio"] == pytest.approx(1.0, abs=4e-3), (box, spec)
        # 5 % of the atoms deleted at random still fails (the window weights atoms within
        # 2 d_nn of a face down, so damage there counts less)
        keep = np.random.default_rng(1).random(len(b["pos"])) >= 0.05
        assert core.evaluate(b["pos"][keep], b["grain_id"][keep], desc, 1)["density_ratio"] < 0.97


@pytest.mark.parametrize("fixture,box", [("zno_wurtzite.cif", 30.0), ("cu_monoclinic.cif", 34.0)])
def test_orientation_of_compound_and_low_symmetry_cifs(fixture, box):
    lat = core.lattice_from_cif(str(lib.KIT_DIR / "data" / fixture))
    quats = [core.single_orientation(lat, {"zone": [0, 1, 0]})[0]] + list(core.random_quats(5, 3))
    for q in quats:
        desc = core.make_description({"kind": "single", "box_A": [box] * 3, "lattice": lat, "quat": q,
                                      "min_dist_A": 1.5})
        b = core.build(desc)
        v = core.evaluate(b["pos"], b["grain_id"], desc, 1, species=b["species"])
        assert v["orientation_back_deg"] < 1e-3, (fixture, list(q))
        assert v["density_ratio"] == pytest.approx(1.0, abs=4e-3)
    if fixture.startswith("zno"):
        assert lat["element"] is None and lat["formula"] == "OZn"
        # wrong polarity: the stated orientation turned 180° about crystal a1 maps +c to
        # -c; the species-blind vector set cannot see that, the labelled one must
        desc["grains"][0]["quat"] = list(core.quat_mul(q, [0, 1, 0, 0]))
        assert core.evaluate(b["pos"], b["grain_id"], desc, 1,
                             species=b["species"])["orientation_back_deg"] > 179


def test_cif_without_operations_reads_the_stated_setting_or_is_refused(tmp_path):
    text = """data_si
_cell_length_a 5.431
_cell_length_b 5.431
_cell_length_c 5.431
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_space_group_name_H-M '{symbol}'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Si1 Si 0.125 0.125 0.125
"""
    path = tmp_path / "si.cif"
    path.write_text(text.format(symbol="F d -3 m :2"))
    assert len(core.lattice_from_cif(str(path))["basis_frac"]) == 8
    path.write_text(text.format(symbol="F d -3 m"))
    with pytest.raises(ValueError, match="two origin choices.*add :1 or :2"):
        core.lattice_from_cif(str(path))
    path.write_text(text.format(symbol="F d -3 m :2").replace("Si1 Si", "SI1 SI"))
    with pytest.raises(ValueError, match="'SI'.*'Si'"):
        core.lattice_from_cif(str(path))


def test_hexagonal_cif_fixture_density_and_neighbour_distance():
    lat = core.lattice_from_cif(str(lib.KIT_DIR / "data" / "mg_hcp.cif"))
    a, c = 3.2094, 5.2105
    # hand: two atoms per cell of volume a^2 c sqrt(3)/2
    assert lat["number_density_A3"] == pytest.approx(2 / (a * a * c * math.sqrt(3) / 2), rel=1e-9)
    # c/a = 1.6235 < sqrt(8/3): the nearest neighbour is out of plane, sqrt(a^2/3 + c^2/4)
    assert lat["d_nn_A"] == pytest.approx(math.sqrt(a * a / 3 + c * c / 4), rel=1e-6)
    assert lat["spacegroup"] == 194 and lat["laue_group"] == "6/mmm"
    desc = core.make_description({"kind": "single", "box_A": [5 * a, 5 * a * math.sqrt(3) / 2, 4 * c],
                                  "lattice": lat, "quat": [1, 0, 0, 0], "min_dist_A": 2.0})
    built = core.build(desc)
    v = core.evaluate(built["pos"], built["grain_id"], desc, 1)
    assert v["density_ratio_plain"] == pytest.approx(1.0, abs=1e-12)    # whole cells
    assert v["density_ratio"] == pytest.approx(1.0, abs=4e-3)
    assert v["min_distance_A"] == pytest.approx(math.sqrt(a * a / 3 + c * c / 4), abs=1e-6)
    assert v["orientation_back_deg"] < 1e-4


@functools.lru_cache(maxsize=None)
def _small_layered_built(seed):
    lat = core.lattice_from_element("Au", a=A)
    desc = core.make_description({"kind": "layered", "box_A": [90, 90, 80], "lattice": lat, "seed": seed,
                                  "min_dist_A": 2.0, "layers": 2, "grains": 2, "thickness_A": [40]})
    return lat, desc, core.build(desc)


def _small_layered(seed=5):
    """Built once per seed and shared; each test gets its own copy to change."""
    return copy.deepcopy(_small_layered_built(seed))


def _checks(v, built=None):
    """The checks of main.collect_build (the same limits that go into result.json) for the
    values v; built gives the builder's boundary counts."""
    m = lib.main_module()
    summary = {"min_dist_A": 2.0, "n_atoms": 0, "box_A": [0, 0, 0], "kind": "layered",
               "removed_at_boundaries": 0, "grain_atoms": {}, **v}
    if built is not None:
        summary.update(n_atoms=len(built["pos"]), removed_at_boundaries=built["removed"],
                       boundary_removed_frac=built["boundary_removed_frac"],
                       density_ratio_removed=built["density_ratio_removed"])
    job = {"params": {"lattice": {}}}
    import json
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
        return {c["name"]: c for c in m.collect_build(Path(tmp), job)["checks"]}


def _statuses(v, built=None):
    """Pass (True) or fail (False) of each check."""
    return {n: c["status"] != "fail" for n, c in _checks(v, built).items()}


def test_checks_pass_then_fail_on_damage():
    lat, desc, b = _small_layered()
    pos, gid = b["pos"].copy(), b["grain_id"].copy()
    ok = _statuses(core.evaluate(pos, gid, desc, 4), b)
    assert all(ok.values()), ok
    assert set(ok) == {"min_distance_A", "density_ratio", "n_grains", "orientation_back_deg",
                       "boundary_removed_frac"}

    # two atoms moved together
    p = pos.copy()
    p[10] = p[11] + [0.5, 0, 0]
    assert _statuses(core.evaluate(p, gid, desc, 4), b) == {**ok, "min_distance_A": False}

    # 5 % of the atoms deleted (every 20th)
    keep = np.ones(len(pos), bool)
    keep[::20] = False
    s = _statuses(core.evaluate(pos[keep], gid[keep], desc, 4), b)
    assert not s["density_ratio"] and s["min_distance_A"] and s["n_grains"]

    # all atoms of grain 3 deleted
    keep = gid != 3
    s = _statuses(core.evaluate(pos[keep], gid[keep], desc, 4), b)
    assert not s["n_grains"]

    # grain 2 rotated by 2° about z around its centre
    p = pos.copy()
    m = gid == 2
    c = p[m].mean(axis=0)
    t = math.radians(2.0)
    Rz = np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1]])
    p[m] = (p[m] - c) @ Rz.T + c
    v = core.evaluate(p, gid, desc, 4)
    assert not _statuses(v, b)["orientation_back_deg"]
    assert v["orientations"]["2"]["misorientation_deg"] == pytest.approx(2.0, abs=1e-3)
    assert v["orientations"]["0"]["misorientation_deg"] < 1e-4


@functools.lru_cache(maxsize=None)
def _voronoi3d_built(seed):
    lat = core.lattice_from_element("Au", a=A)
    desc = core.make_description({"kind": "voronoi3d", "box_A": [60, 60, 60], "lattice": lat, "seed": seed,
                                  "min_dist_A": 2.0, "grains": 4})
    b = core.build(desc)
    return desc, b, core.evaluate(b["pos"], b["grain_id"], desc, 4)


def _voronoi3d(seed=3):
    """voronoi3d 60^3, 4 grains: description, build and check values, built once and
    shared; each test gets its own copy."""
    return copy.deepcopy(_voronoi3d_built(seed))


def test_polycrystal_density_is_corrected_for_the_boundary_cut_and_still_fails_on_damage():
    desc, b, v = _voronoi3d()
    n_kept, n_removed = len(b["pos"]), b["removed"]
    # hand: the share the cut removed, from the two counts
    f = n_removed / (n_kept + n_removed)
    assert b["boundary_removed_frac"] == pytest.approx(f, abs=1e-15)
    assert 0.015 < f < 0.035                     # 2-2.5 % for random grains with the 2.0 Å cut
    c = _checks(v, b)
    assert {n: x["status"] for n, x in c.items()} == {
        "min_distance_A": "pass", "density_ratio": "pass", "n_grains": "pass",
        "orientation_back_deg": "pass", "boundary_removed_frac": "pass"}
    assert c["density_ratio"]["value"] == pytest.approx(v["density_ratio"] + b["density_ratio_removed"],
                                                        abs=1e-12)
    assert c["density_ratio"]["value"] == pytest.approx(1.0, abs=0.005)
    assert v["density_ratio"] < 0.985            # uncorrected: the old warning
    assert c["boundary_removed_frac"]["value"] == pytest.approx(f, abs=1e-15)
    # hand: plain count with n0 = 4/a^3 in 60^3, corrected the same way, is near 1
    plain = n_kept / (4 / A ** 3 * 60.0 ** 3)
    assert v["density_ratio_plain"] == pytest.approx(plain, rel=1e-12)
    assert plain / (1 - f) == pytest.approx(1.0, abs=0.01)
    # every 20th atom deleted: about 19/20 of the corrected value, below 0.97 -> fail
    keep = np.ones(n_kept, bool)
    keep[::20] = False
    deleted = n_kept - int(keep.sum())
    assert deleted == -(-n_kept // 20)
    vd = core.evaluate(b["pos"][keep], b["grain_id"][keep], desc, 4)
    cd = _checks(vd, b)
    assert cd["density_ratio"]["status"] == "fail"
    assert cd["density_ratio"]["value"] == pytest.approx(0.95 * c["density_ratio"]["value"], abs=3e-3)
    assert cd["density_ratio"]["value"] < 0.96
    assert {n: x["status"] for n, x in cd.items() if n != "density_ratio"} == {
        "min_distance_A": "pass", "n_grains": "pass", "orientation_back_deg": "pass",
        "boundary_removed_frac": "pass"}


def test_a_builder_that_removes_too_many_atoms_shows_in_boundary_removed_frac(monkeypatch):
    desc, intact, _ = _voronoi3d()
    n_built = len(intact["pos"]) + intact["removed"]
    real = core.boundary_removals

    def greedy(pos, gid, min_dist):
        # the real removals plus every 4th atom of the built set
        return np.union1d(real(pos, gid, min_dist), np.arange(0, len(pos), 4))

    monkeypatch.setattr(core, "boundary_removals", greedy)
    desc2 = core.make_description({"kind": "voronoi3d", "box_A": [60, 60, 60], "lattice": desc["lattice"],
                                   "seed": 3, "min_dist_A": 2.0, "grains": 4})
    b = core.build(desc2)
    # hand: the removed set is the union of the real cut and every 4th index
    assert len(b["pos"]) + b["removed"] == n_built
    assert b["removed"] >= -(-n_built // 4)
    f = b["boundary_removed_frac"]
    assert f == pytest.approx(b["removed"] / n_built, abs=1e-15)
    assert 0.25 <= f < 0.25 + intact["removed"] / n_built + 1e-12
    c = _checks(core.evaluate(b["pos"], b["grain_id"], desc2, 4), b)
    assert c["boundary_removed_frac"]["status"] == "fail" and c["boundary_removed_frac"]["value"] > 0.20
    # the density check adds the removed atoms back, so it hides the loss; this check is needed
    assert c["density_ratio"]["status"] == "pass"


def _window_ratio_by_hand(pos, L, a):
    """Window-weighted count of atoms in a cube of edge L for fcc with lattice constant a,
    written out from the rule: w = sin²(pi/2 min(x/r, 1)) per face, r = 3 a/sqrt(2),
    divided by n0 (L - r)^3 with n0 = 4/a^3."""
    r = 3 * a / math.sqrt(2)
    w = np.ones(len(pos))
    for k in range(3):
        for t in (pos[:, k] / r, (L - pos[:, k]) / r):
            w *= np.sin(0.5 * math.pi * np.clip(t, 0, 1)) ** 2
    return w.sum() / (4 / a ** 3 * (L - r) ** 3)


def test_fine_grained_density_check_counts_the_removed_atoms_where_they_were(monkeypatch):
    # voronoi3d Au, 60 Å box, 200 grains: f about 0.14. The old check value
    # density_ratio / (1 - f) was about 0.981 (window weights the interior, where the cut
    # removes more); kept + removed, both window-weighted, must be within 0.01 of 1.
    lat = core.lattice_from_element("Au", a=A)
    desc = core.make_description({"kind": "voronoi3d", "box_A": [60, 60, 60], "lattice": lat, "seed": 1,
                                  "min_dist_A": 2.0, "grains": 200})
    real, seen = core.boundary_removals, {}

    def capture(pos, gid, min_dist):
        drop = real(pos, gid, min_dist)
        seen["removed_pos"] = pos[drop].copy()
        return drop

    monkeypatch.setattr(core, "boundary_removals", capture)
    b = core.build(desc)
    monkeypatch.setattr(core, "boundary_removals", real)
    d_nn = A / math.sqrt(2)

    def values(pos):
        # density only: the orientation fit of 200 grains takes 10 s and is tested elsewhere
        return {"density_ratio": core.density_ratio(pos, desc["box_A"], 4 / A ** 3, d_nn),
                "min_distance_A": 2.5, "n_grains": 200, "n_grains_requested": 200,
                "orientation_back_deg": 0.0, "orientation_unmeasured": []}

    v = values(b["pos"])
    f = b["removed"] / (len(b["pos"]) + b["removed"])
    assert 0.12 < f < 0.17
    assert len(seen["removed_pos"]) == b["removed"]
    kept_hand = _window_ratio_by_hand(b["pos"], 60.0, A)
    removed_hand = _window_ratio_by_hand(seen["removed_pos"], 60.0, A)
    assert v["density_ratio"] == pytest.approx(kept_hand, abs=1e-9)
    assert b["density_ratio_removed"] == pytest.approx(removed_hand, abs=1e-9)
    old = v["density_ratio"] / (1 - f)
    assert old == pytest.approx(0.981, abs=0.003)
    c = _checks(v, b)
    assert c["density_ratio"]["value"] == pytest.approx(kept_hand + removed_hand, abs=1e-9)
    assert c["density_ratio"]["value"] == pytest.approx(1.0, abs=0.01)
    assert c["density_ratio"]["status"] == "pass"
    assert c["boundary_removed_frac"]["status"] == "warn"          # f > 0.05, as before
    # every 20th kept atom deleted: the check fails
    keep = np.ones(len(b["pos"]), bool)
    keep[::20] = False
    cd = _checks(values(b["pos"][keep]), b)
    assert cd["density_ratio"]["status"] == "fail" and cd["density_ratio"]["value"] < 0.97


def test_orientation_measurement_does_not_lean_on_the_stated_quaternion():
    lat, desc, b = _small_layered()
    # grain 1 stated 30° off about lab x: far outside any matching tolerance around the
    # stated orientation; the measurement must still find the true orientation
    q = desc["grains"][1]["quat"]
    t = math.radians(15.0)
    desc["grains"][1]["quat"] = list(core.quat_mul([math.cos(t), math.sin(t), 0, 0], q))
    v = core.evaluate(b["pos"], b["grain_id"], desc, 4)
    assert v["orientations"]["1"]["misorientation_deg"] == pytest.approx(30.0, abs=1e-3)
    assert v["orientations"]["0"]["misorientation_deg"] < 1e-4
    # a grain whose atoms sit at random positions has no lattice: the check must fail
    pos, gid = b["pos"].copy(), b["grain_id"]
    m = gid == 3
    rng = np.random.default_rng(0)
    pos[m] = pos[m].min(axis=0) + rng.random((int(m.sum()), 3)) * np.ptp(pos[m], axis=0)
    v = core.evaluate(pos, gid, desc, 4)
    assert v["orientation_back_deg"] > 0.5


def test_symmetry_equivalent_quaternion_is_no_misorientation():
    lat, desc, b = _small_layered()
    q = desc["grains"][0]["quat"]
    # the same crystal described with a 90° rotation about crystal z (a cubic symmetry op)
    h = math.sqrt(0.5)
    desc["grains"][0]["quat"] = list(core.quat_mul(q, [h, 0, 0, h]))
    v = core.evaluate(b["pos"], b["grain_id"], desc, 4)
    assert v["orientations"]["0"]["misorientation_deg"] < 1e-4


def test_assignment_follows_the_nearest_seed_rule_and_layers():
    lat, desc, b = _small_layered()
    by_layer = {L["layer"]: L for L in desc["layers"]}
    seeds = {g["grain_id"]: g["seed_A"] for g in desc["grains"]}
    for (x, y, z), g, layer in zip(b["pos"], b["grain_id"], b["layer"]):
        L = by_layer[layer]
        assert L["z0_A"] - 1e-6 <= z < L["z1_A"]
        d = [(x - seeds[i][0]) ** 2 + (y - seeds[i][1]) ** 2 for i in L["grains"]]
        assert L["grains"][int(np.argmin(d))] == g


def test_voronoi3d_assignment_is_nearest_seed_in_3d():
    desc, b, v = _voronoi3d()
    seeds = np.array([g["seed_A"] for g in desc["grains"]])
    assert seeds.shape == (4, 3)
    d = ((b["pos"][:, None, :] - seeds[None, :, :]) ** 2).sum(-1)
    assert np.array_equal(np.argmin(d, axis=1), b["grain_id"])
    assert np.all(b["layer"] == 0)
    assert v["n_grains"] == 4 and v["orientation_back_deg"] < 1e-3 and v["min_distance_A"] >= 2.0 - 1e-3


def test_boundary_removal_is_order_independent_and_prefers_low_ids():
    rng = np.random.default_rng(1)
    pos = rng.random((400, 3)) * 20
    gid = rng.integers(0, 4, 400)
    drop = set(map(tuple, np.round(pos[core.boundary_removals(pos, gid, 1.5)], 9)))
    perm = rng.permutation(400)
    drop2 = set(map(tuple, np.round(pos[perm][core.boundary_removals(pos[perm], gid[perm], 1.5)], 9)))
    assert drop == drop2
    keep = np.ones(400, bool)
    keep[core.boundary_removals(pos, gid, 1.5)] = False
    p, g = pos[keep], gid[keep]
    d = np.linalg.norm(p[:, None] - p[None], axis=2)
    close = (d < 1.5) & (g[:, None] != g[None, :])
    assert not close.any()
    # grain 0 never loses an atom
    assert np.all(keep[gid == 0])


def test_rebuild_from_grains_json_gives_the_same_atoms():
    import json
    lat, desc, b = _small_layered(seed=9)
    again = core.build(json.loads(json.dumps(desc)))
    assert np.array_equal(again["pos"], b["pos"]) and np.array_equal(again["grain_id"], b["grain_id"])


def test_lmp_writer_round_trip_and_types(tmp_path):
    pos = np.array([[0.1234567, 1, 2], [3, 4, 5.5], [6.25, 7, 8]])
    names = ["Au", "Cu"]
    sp = np.array([1, 0, 1])
    f = tmp_path / "s.lmp"
    f.write_text(core.lmp_text(pos, names, sp, [10, 11, 12]), encoding="utf-8")
    text = f.read_text()
    assert "3 atoms" in text and "2 atom types" in text and "Atoms # atomic" in text
    assert "\n1 196.96" in text and "# Au\n2 63.54" in text and text.count("# Cu\n") == 1
    back = core.read_lmp(f)
    assert back["id"].tolist() == [1, 2, 3]
    assert back["type"].tolist() == [2, 1, 2]
    assert back["species"] == ["Cu", "Au", "Cu"]
    assert back["pos"] == pytest.approx(pos, abs=1e-6)
    assert back["box"] == [10, 11, 12]


def test_extxyz_reads_back_with_ase(tmp_path):
    from ase.io import read

    lat, desc, b = _small_layered()
    f = tmp_path / "s.extxyz"
    f.write_text(core.extxyz_text(b["pos"], b["species_names"], b["species"], b["grain_id"],
                                  b["layer"], desc["box_A"]), encoding="utf-8")
    atoms = read(str(f))
    assert len(atoms) == len(b["pos"])
    assert np.abs(atoms.get_positions() - b["pos"]).max() < 1e-6
    assert atoms.arrays["grain_id"].tolist() == b["grain_id"].tolist()
    assert atoms.arrays["layer"].tolist() == b["layer"].tolist()
    assert atoms.cell.lengths() == pytest.approx(desc["box_A"])
    assert not any(atoms.pbc)


def test_tool_errors_are_one_json_line(tmp_path, capsys):
    import json

    tool = lib.load("tool", "atoms_tool.py")
    (tmp_path / "bad.cif").write_text("garbage\n", encoding="utf-8")
    (tmp_path / "empty.extxyz").write_text("", encoding="utf-8")
    for argv in (["info", str(tmp_path / "bad.cif")], ["info", str(tmp_path / "empty.extxyz")],
                 ["resolve", json.dumps({"cif": str(tmp_path / "bad.cif")})]):
        assert tool.main(argv) == 2
        out = capsys.readouterr().out.strip().splitlines()
        assert len(out) == 1
        err = json.loads(out[0])["error"]
        assert str(tmp_path) in err and err.split(": ", 2)[-1]


def test_info_and_convert_read_a_cif_in_the_setting_the_file_states(tmp_path, monkeypatch, capsys):
    import json

    tool = lib.load("tool", "atoms_tool.py")
    head = ("data_si\n_cell_length_a 5.431\n_cell_length_b 5.431\n_cell_length_c 5.431\n_cell_angle_alpha 90\n"
            "_cell_angle_beta 90\n_cell_angle_gamma 90\n_symmetry_space_group_name_H-M '{}'\n"
            "_symmetry_Int_Tables_number 227\nloop_\n_atom_site_label\n_atom_site_type_symbol\n"
            "_atom_site_fract_x\n_atom_site_fract_y\n_atom_site_fract_z\n{}\n")
    good, plain, caps = (tmp_path / "si.cif", tmp_path / "si_plain.cif", tmp_path / "si_caps.cif")
    good.write_text(head.format("F d -3 m :2", "Si1 Si 0.125 0.125 0.125"))
    plain.write_text(head.format("F d -3 m", "Si1 Si 0.125 0.125 0.125"))
    caps.write_text(head.format("F d -3 m :2", "SI1 SI 0.125 0.125 0.125"))
    monkeypatch.chdir(tmp_path)
    assert tool.cmd_info(str(good))["n_atoms"] == 8 and tool.cmd_convert(str(good), "si.lmp")["n_atoms"] == 8
    for bad, part in ((plain, "two origin choices"), (caps, "would be read as 'S'")):
        for argv in (["info", str(bad)], ["convert", str(bad), "bad.lmp"]):
            assert tool.main(argv) == 2
            assert part in json.loads(capsys.readouterr().out)["error"]
    assert not (tmp_path / "bad.lmp").exists()


def test_bicrystal_axis_names_the_boundary_type():
    lat = core.lattice_from_element("Au", a=A)
    for axis, vec, kind in (("z", [0, 0, 1], "tilt"), ("x", [1, 0, 0], "twist")):
        d = core.make_description({"kind": "bicrystal", "box_A": [50, 50, 20], "lattice": lat, "seed": 1,
                                   "min_dist_A": 2.0, "quat0": [1, 0, 0, 0], "theta_deg": 8.0, "axis": axis})
        assert d["rotation_axis_lab"] == vec and d["boundary_normal"] == [1, 0, 0] and d["boundary_type"] == kind
        # a twist axis is parallel to the boundary normal, a tilt axis is normal to it
        assert (abs(np.dot(vec, d["boundary_normal"])) == 1) == (kind == "twist")
    with pytest.raises(ValueError):
        core.make_description({"kind": "bicrystal", "box_A": [50, 50, 20], "lattice": lat, "seed": 1,
                               "min_dist_A": 2.0, "theta_deg": 8.0, "axis": "twist"})


def _simple_cubic(n, a=2.5):
    g = np.arange(n[0]) * a, np.arange(n[1]) * a, np.arange(n[2]) * a
    return np.array(np.meshgrid(*g, indexing="ij")).reshape(3, -1).T


def test_periodicity_hand_cases():
    # simple cubic, a = 2.5: 2 x 2 x 2 atoms in the box 5 x 5 x 5 repeat with period 5, so every
    # axis is periodic and the distance across a face is a
    per = core.periodicity(_simple_cubic((2, 2, 2)), [5.0, 5.0, 5.0], 1.75, 2.5)
    assert per["pbc"] == [True, True, True] and per["periodic"]
    assert per["min_seam_distance_A"] == pytest.approx(2.5)
    # z = 4 instead of 5: the atom layers z = 0 and z = 2.5 meet their image at z = 4, 1.5 apart
    per = core.periodicity(_simple_cubic((2, 2, 2)), [5.0, 5.0, 4.0], 1.75, 2.5)
    assert per["pbc"] == [True, True, False] and not per["periodic"]
    assert per["seam_distance_A"]["z"] == pytest.approx(1.5) and per["seam_distance_A"]["x"] == pytest.approx(2.5)
    assert per["min_seam_distance_A"] == pytest.approx(1.5)
    assert "NOT periodic in z:" in per["note"] and "1.50 A" in per["note"] and "boundary p p s" in per["note"]
    # a box 0.1 shorter than the period is still periodic (strain 4 %), 0.25 shorter is not
    assert core.periodicity(_simple_cubic((2, 2, 2)), [4.9, 5.0, 5.0], 1.75, 2.5)["pbc"][0]
    assert not core.periodicity(_simple_cubic((2, 2, 2)), [4.75, 5.0, 5.0], 1.75, 2.5)["pbc"][0]
    # across a corner: the atom at (0, 0) and the atom at (4, 4) meet over the diagonal image
    # (5, 5) at sqrt(2), a distance no single axis shows
    pos = np.array([[0.0, 0.0, 0.0], [2.5, 2.5, 0.0], [4.0, 4.0, 0.0]])
    per = core.periodicity(pos, [5.0, 5.0, 5.0], 1.0, 2.5)
    assert per["min_seam_distance_A"] == pytest.approx(math.sqrt(2.0))
    # no atoms
    assert core.seam_distance(np.zeros((0, 3)), [5, 5, 5], [0], 5.0) is None


def test_seam_distance_none_when_no_pair_is_within_reach():
    # one atom in a 100 A box, d_nn 2.5: nothing across the faces is within the search radius 5.0
    one = np.zeros((1, 3))
    assert core.seam_distance(one, [100.0] * 3, [0, 1, 2], 5.0) is None
    per = core.periodicity(one, [100.0] * 3, 2.0, 2.5)
    assert per["min_seam_distance_A"] is None and per["seam_distance_A"] == {"x": None, "y": None, "z": None}
    # a gap is no failing check: the axes stay periodic and the note says "more than"
    assert per["pbc"] == [True, True, True] and per["periodic"]
    assert "more than 5.00 A" in per["note"]
    # the same with two grains (the other-grain and same-grain searches)
    two = np.array([[0.0, 0.0, 0.0], [50.0, 50.0, 50.0]])
    per = core.periodicity(two, [100.0] * 3, 2.0, 2.5, grain_id=np.array([0, 1]))
    assert per["periodic"] and per["min_seam_distance_A"] is None
    # a break that is not about distance names the missing number the same way
    per = core.periodicity(one, [100.0] * 3, 2.0, 2.5, breaks=["crystal", None, None])
    assert per["pbc"] == [False, True, True] and "more than 5.00 A" in per["note"]
    # no atoms: not periodic, and the note still says so
    per = core.periodicity(np.zeros((0, 3)), [5.0] * 3, 2.0, 2.5)
    assert per["note"] == "NOT periodic in x y z: the structure has no atoms. LAMMPS: boundary s s s (s = shrink-wrapped)"
    per = core.periodicity(np.zeros((0, 3)), [5.0] * 3, 2.0, 2.5, breaks=["grains", None, None])
    assert "the structure has no atoms; the grains do not continue" in per["note"] and "as close as" not in per["note"]
    assert per["pbc"] == [False, False, False]
    # a note from a result with a distance that is None and no search radius (older result.json)
    assert "no atoms" in core.periodicity_note({"pbc": [True] * 3, "periodic": True, "min_seam_distance_A": None})


def _rocksalt(a=5.64):
    fcc = [[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]]
    cl = [[.5, 0, 0], [.5, .5, .5], [0, 0, .5], [0, .5, 0]]
    return {"cell_A": (np.eye(3) * a).tolist(), "basis_frac": fcc + cl, "species": ["Na"] * 4 + ["Cl"] * 4}


def _single_periodicity(lat, quat, box):
    desc = core.make_description({"kind": "single", "box_A": box, "lattice": lat, "seed": 1,
                                  "min_dist_A": 1.5, "quat": quat})
    cell, basis, _ = core.lattice_arrays(lat)
    built = core.build(desc)
    per = core.periodicity(built["pos"], box, 1.5, core.nearest_neighbour_distance(cell, basis),
                           breaks=core.crystal_continuity(desc))
    plain = core.periodicity(built["pos"], box, 1.5, core.nearest_neighbour_distance(cell, basis))
    return per, plain


def test_translation_maps_crystal_hand_cases():
    # rocksalt: moving by a whole cell, or by half a cell along two axes, maps Na onto Na and
    # Cl onto Cl; half a cell along one axis, or along all three, swaps the species
    cell, basis, species = core.lattice_arrays(_rocksalt())
    for f, expect in (((0, 0, 1), True), ((0, .5, .5), True), ((0, 0, .5), False), ((.5, .5, .5), False)):
        assert core.translation_maps_crystal(cell, basis, species, f, 0.1) is expect
    # fcc Au: the same, with one species
    cell, basis, species = core.lattice_arrays(core.lattice_from_element("Au", a=A))
    assert core.translation_maps_crystal(cell, basis, species, (0, .5, .5), 0.1)
    assert not core.translation_maps_crystal(cell, basis, species, (0, 0, .5), 0.1)
    assert core.translation_maps_crystal(cell, basis, species, (0, 0, 1 + 0.01 / A), 0.1)


def test_a_distance_that_is_fine_is_not_enough_for_a_crystal_that_does_not_continue():
    # NaCl cut at 2.5 cells along z: Na meets Na and Cl meets Cl across the z faces, at the
    # Na-Cl distance a/2 = 2.82 A, so the distance alone says periodic
    per, plain = _single_periodicity(_rocksalt(), [1, 0, 0, 0], [16.92, 16.92, 14.1])
    assert plain["pbc"] == [True, True, True] and plain["min_seam_distance_A"] == pytest.approx(2.82)
    assert per["pbc"] == [True, True, False] and per["continues"] == {"x": True, "y": True, "z": False}
    assert per["min_seam_distance_A"] == pytest.approx(2.82)
    assert per["note"].startswith("NOT periodic in z: smallest distance across the faces 2.82 A;")
    assert "does not continue across the z faces" in per["note"] and "boundary p p s" in per["note"]
    # 3 cells along z: periodic
    per, _ = _single_periodicity(_rocksalt(), [1, 0, 0, 0], [16.92, 16.92, 16.92])
    assert per["pbc"] == [True, True, True] and per["continues"] == {"x": True, "y": True, "z": True}


def test_fcc_111_stacking_fault_at_the_face():
    # fcc along [111] repeats after three layers of d = a / sqrt(3). 5 layers leave a stacking
    # fault at the z faces with every distance equal to d_nn; 6 layers fit. x = [1 -1 0] has
    # period a / sqrt(2), y = [1 1 -2] has period a sqrt(6) / 2.
    lat = core.lattice_from_element("Au", a=A)
    R, _, _ = core.zone_rotation(np.asarray(lat["cell_A"]), [1, 1, 1], [1, -1, 0])
    q = core.matrix_to_quat(R).tolist()
    box = [10 * A / math.sqrt(2), 6 * A * math.sqrt(6) / 2, 5 * A / math.sqrt(3)]
    per, plain = _single_periodicity(lat, q, box)
    assert plain["pbc"] == [True, True, True] and plain["min_seam_distance_A"] == pytest.approx(A / math.sqrt(2), abs=1e-6)
    assert per["pbc"] == [True, True, False] and "does not continue across the z faces" in per["note"]
    box[2] = 6 * A / math.sqrt(3)
    assert _single_periodicity(lat, q, box)[0]["pbc"] == [True, True, True]


def _bicrystal_periodicity(theta, box, seed):
    lat = core.lattice_from_element("Au", a=A)
    desc = core.make_description({"kind": "bicrystal", "box_A": box, "lattice": lat, "seed": seed,
                                  "min_dist_A": 2.0, "quat0": [1, 0, 0, 0], "theta_deg": theta, "axis": "z"})
    cell, basis, _ = core.lattice_arrays(lat)
    pos = core.build(desc)["pos"]
    d_nn = core.nearest_neighbour_distance(cell, basis)
    return (core.periodicity(pos, box, 2.0, d_nn, breaks=core.crystal_continuity(desc)),
            core.periodicity(pos, box, 2.0, d_nn))


def test_bicrystal_is_never_periodic_along_x():
    # the grains meet again across the x faces, however the distance comes out
    per, plain = _bicrystal_periodicity(2.0, [80.0, 16.32, 16.32], 1)
    assert plain["pbc"][0] is True and per["pbc"][0] is False
    assert per["break_reason"]["x"] == "grains"
    # theta 0 in a box of 20 cells along x: the distance across the x faces is d_nn and each
    # crystal repeats, but the two grains (own lattice origins) are still two grains
    per, plain = _bicrystal_periodicity(0.0, [81.6, 16.32, 16.32], 1)
    assert plain["pbc"][0] is True and per["pbc"][0] is False
    assert per["continues"] == {"x": False, "y": True, "z": True} and per["break_reason"] == {"x": "grains"}
    assert per["note"].startswith("NOT periodic in x") and "the grains do not continue across the x faces" in per["note"]


def _periodicity_with_atoms(kind, box, lat, min_dist, **extra):
    desc = core.make_description({"kind": kind, "box_A": box, "lattice": lat, "min_dist_A": min_dist,
                                  **extra})
    cell, basis, _ = core.lattice_arrays(lat)
    built = core.build(desc)
    d_nn = core.nearest_neighbour_distance(cell, basis)
    breaks = core.crystal_continuity(desc, built["pos"], built["grain_id"], built["species"])
    per = core.periodicity(built["pos"], box, min_dist, d_nn, breaks=breaks, grain_id=built["grain_id"])
    return per, breaks, built


def test_a_block_with_a_missing_plane_at_each_face_is_not_periodic():
    # Si in a box of 4.99 cells with a shift: the planes at -0.04 and 27.12 A fall outside on both
    # sides, no atom is closer than d_nn across the faces (3.76 A), and the crystal repeats within
    # 5 % of d_nn. The atom count, 855 of 1000, shows the gap
    si = core.lattice_from_element("Si", a=5.431)
    kw = {"quat": [1, 0, 0, 0], "seed": 1, "shift_A": [1.32, 1.31, 2.67]}
    per, breaks, built = _periodicity_with_atoms("single", [27.1, 27.1, 27.1], si, 1.65, **kw)
    assert len(built["pos"]) == 855
    assert per["seam_distance_A"]["x"] > core.nearest_neighbour_distance(*core.lattice_arrays(si)[:2])
    assert breaks == ["atoms", "atoms", "atoms"]
    assert per["pbc"] == [False, False, False] and per["break_reason"] == {"x": "atoms", "y": "atoms", "z": "atoms"}
    assert per["note"].startswith("NOT periodic in x y z: smallest distance across the faces 3.76 A;")
    assert "atoms are missing at the x y z faces" in per["note"] and "boundary s s s" in per["note"]
    # five whole cells: every plane is there, with the same shift
    per, breaks, built = _periodicity_with_atoms("single", [27.155, 27.155, 27.155], si, 1.65, **kw)
    assert len(built["pos"]) == 1000 and breaks == [None, None, None] and per["pbc"] == [True, True, True]
    # a box 0.01 A short of five cells: the plane at 27.155 falls outside, its image at 0.01 A
    # is the plane at 0, so nothing is missing
    per, breaks, _ = _periodicity_with_atoms("single", [27.145, 27.145, 27.145], si, 1.65,
                                             quat=[1, 0, 0, 0], seed=1)
    assert breaks == [None, None, None] and per["pbc"] == [True, True, True]


def test_a_bicrystal_grain_that_lacks_a_plane_at_the_z_face_is_not_periodic_in_z():
    # Cu, 90 degrees about z, box 18 A along z (plane spacing 1.81 A): grain 1 has 9 planes
    # instead of 10 and a gap of 3.54 A at the z face
    cu = core.lattice_from_element("Cu", a=3.615)
    per, breaks, built = _periodicity_with_atoms(
        "bicrystal", [60.0, 18.0, 18.0], cu, 1.79, quat0=[1, 0, 0, 0], theta_deg=90.0, axis="z", seed=5)
    assert breaks == ["grains", None, "atoms"]
    assert per["pbc"] == [False, True, False]
    assert "atoms are missing at the z faces" in per["note"]
    # a min_dist near d_nn (2.556 A): the neighbours in the same grain do not excuse the missing plane
    _, breaks, _ = _periodicity_with_atoms(
        "bicrystal", [60.0, 18.0, 18.0], cu, 2.45, quat0=[1, 0, 0, 0], theta_deg=90.0, axis="z", seed=5)
    assert breaks == ["grains", None, "atoms"]


def test_a_bicrystal_with_a_coincidence_cell_is_periodic_in_y_and_z():
    # Sigma 5 about z, both box edges are whole periods. Atoms of the two grains meet across the
    # y and z faces at 2.08 A, as they do inside the box (min_dist 1.79 A), but 0.95 d_nn is 2.43 A
    cu = core.lattice_from_element("Cu", a=3.61)
    kw = dict(quat0=[0.9870875, 0, 0, -0.1601822], theta_deg=36.8698976, axis="z", seed=1)
    per, breaks, built = _periodicity_with_atoms("bicrystal", [60.0, 22.8316, 21.66], cu, 1.787, **kw)
    assert breaks == ["grains", None, None]
    assert per["pbc"] == [False, True, True] and per["note"].endswith("boundary s p p (s = shrink-wrapped)")
    assert per["distance_limit_other_grain_A"] == pytest.approx(1.786)
    # without the grain ids every pair has to be 0.95 d_nn apart, and y and z fail
    plain = core.periodicity(built["pos"], [60.0, 22.8316, 21.66], 1.787, 2.553, breaks=breaks)
    assert plain["pbc"] == [False, False, False]


def test_two_atoms_of_different_grains_across_a_face_only_need_min_dist():
    pos = np.array([[0.0, 2.5, 2.5], [3.0, 2.5, 2.5]])     # 2.0 A apart across the x faces
    box = [5.0, 5.0, 5.0]
    assert not core.periodicity(pos, box, 1.75, 2.5)["pbc"][0]
    assert core.periodicity(pos, box, 1.75, 2.5, grain_id=[0, 1])["pbc"][0]
    assert not core.periodicity(pos, box, 1.75, 2.5, grain_id=[0, 0])["pbc"][0]
    assert not core.periodicity(pos, box, 2.2, 2.5, grain_id=[0, 1])["pbc"][0]


def test_grain_layout_continues_by_kind():
    lat = core.lattice_from_element("Au", a=A)
    box = [40.0, 40.0, 40.0]
    base = {"box_A": box, "lattice": lat, "seed": 1, "min_dist_A": 2.0}
    one = core.make_description({"kind": "single", "quat": [1, 0, 0, 0], **base})
    assert core.grain_layout_continues(one) == [True, True, True]
    bi = core.make_description({"kind": "bicrystal", "quat0": [1, 0, 0, 0], "theta_deg": 5.0, "axis": "z", **base})
    assert core.grain_layout_continues(bi) == [False, True, True]
    lay = {"kind": "layered", "layers": 2, "thickness_A": [20.0], "grains": 1, **base}
    assert core.grain_layout_continues(core.make_description(lay)) == [True, True, False]
    assert core.grain_layout_continues(core.make_description({**lay, "grains": 3})) == [False, False, False]
    vor = core.make_description({"kind": "voronoi3d", "grains": 3, **base})
    assert core.grain_layout_continues(vor) == [False, False, False]


def test_extxyz_pbc_flags_and_lmp_comment(tmp_path):
    from ase.io import read

    pos = _simple_cubic((2, 2, 2))
    sp = np.zeros(len(pos), dtype=np.int64)
    ids = np.zeros(len(pos), dtype=np.int64)
    f = tmp_path / "s.extxyz"
    f.write_text(core.extxyz_text(pos, ["Au"], sp, ids, ids, [5.0, 5.0, 5.0], pbc=[True, False, True]), encoding="utf-8")
    assert read(str(f)).pbc.tolist() == [True, False, True]
    assert core.read_extxyz(f)["pbc"] == "T F T"
    f.write_text(core.extxyz_text(pos, ["Au"], sp, ids, ids, [5.0, 5.0, 5.0]), encoding="utf-8")
    assert not any(read(str(f)).pbc)
    assert core.read_extxyz(f)["pbc_tested"] is False and "atoms_kit_pbc_tested" not in f.read_text()
    # the marker says the flags are the result of the periodicity test; ASE and the kit's reader still read the file
    f.write_text(core.extxyz_text(pos, ["Au"], sp, ids, ids, [5.0, 5.0, 5.0], pbc=[True, False, True],
                                  pbc_tested=True), encoding="utf-8")
    assert f.read_text().splitlines()[1].endswith('pbc="T F T" atoms_kit_pbc_tested=T')
    assert read(str(f)).pbc.tolist() == [True, False, True] and len(read(str(f))) == len(pos)
    assert read(str(f)).info["atoms_kit_pbc_tested"] is True
    back = core.read_extxyz(f)
    assert back["pbc"] == "T F T" and back["pbc_tested"] is True and back["pos"].shape == (len(pos), 3)
    # the longest note (three axes, two-digit distances) leaves the comment line of the data
    # file well below the 256 characters LAMMPS reads from its first line
    per = core.periodicity(pos, [5.0, 5.0, 4.0], 1.75, 2.5)
    per.update(pbc=[False, False, False], periodic=False, min_seam_distance_A=10.55, nn_distance_A=12.34)
    note = core.periodicity_note(per)
    title = core.lmp_title("polycrystal --mode voronoi3d", note)
    assert title == "atoms-kit polycrystal --mode voronoi3d, atom id = extxyz index + 1. " + note
    assert len(title) < 230 and title.isascii()
    # a longer note does not fit after that prefix: the note alone is kept, with its LAMMPS setting
    long_note = note.replace(". LAMMPS", "; the crystal does not continue across the z faces. LAMMPS")
    assert core.lmp_title("polycrystal --mode voronoi3d", long_note) == long_note
    assert len(core.lmp_title("bicrystal", note)) < 230
    g = tmp_path / "s.lmp"
    g.write_text(core.lmp_text(pos, ["Au"], sp, [5.0, 5.0, 5.0], title=title), encoding="utf-8")
    assert core.read_lmp(g)["box"] == [5.0, 5.0, 5.0] and len(core.read_lmp(g)["pos"]) == 8
