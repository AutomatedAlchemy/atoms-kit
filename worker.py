"""atoms-kit worker: builds one structure inside a run folder.

Started by run.sh as `<atoms-python> worker.py job.json` with the run folder as the
working directory, so `import simrun` and `import atoms_core` find the copies there.
Writes structure.extxyz, structure.lmp (unless --no-lmp), grains.json, truth.json and
summary.json (the check values that collect turns into checks).
"""
import os
import sys
import time

import simrun

simrun.write_versions("atoms-python", ["numpy", "scipy", "ase", "spglib"])

import numpy as np  # noqa: E402

import atoms_core as core  # noqa: E402


def log(text):
    print(text, flush=True)


def truth_of(desc, lat, built, p):
    # cell_A rows are a1, a2, a3 in the crystal frame the quaternions refer to
    # (a1 along x, a2 in the xy plane); basis_frac and species give the sites.
    phases = [{"phase_id": 0, "formula": lat.get("formula"), "cell": lat.get("cellpar"),
               "spacegroup": lat.get("spacegroup"), "laue_group": lat.get("laue_group"),
               "crystal_frame": "a1_along_x_a2_in_xy", "cell_A": lat.get("cell_A"),
               "basis_frac": lat.get("basis_frac"), "species": lat.get("species")}]
    layer_z = {L["layer"]: [L["z0_A"], L["z1_A"]] for L in desc["layers"]}
    grains = []
    for g in desc["grains"]:
        z_range = layer_z[g["layer"]]
        if desc["kind"] == "voronoi3d":
            m = built["grain_id"] == g["grain_id"]
            z = built["pos"][m, 2]
            z_range = [float(z.min()), float(z.max())] if len(z) else None
        grains.append({"grain_id": g["grain_id"], "phase_id": 0, "quat": g["quat"],
                       "layer": g["layer"], "z_range_A": z_range, "seed_A": g["seed_A"],
                       "n_atoms": g["n_atoms"]})
    truth = {"version": 1, "beam": [0, 0, 1], "frame": "crystal_to_lab", "quat_order": "wxyz",
             "phases": phases, "grains": grains, "seed": desc.get("seed"),
             "builder": p["builder"], "args": p.get("args", {})}
    if desc["kind"] == "bicrystal":
        truth["boundary"] = {k: desc[k] for k in ("boundary_type", "boundary_normal", "boundary_x_A",
                                                  "rotation_axis_lab", "theta_deg")}
    return truth


def main():
    job = simrun.read_json(sys.argv[1])
    p = dict(job["params"])
    if os.path.exists("summary.json"):
        log("summary.json exists; nothing to do")
        return 0
    t0 = time.time()
    lat = p["lattice"]
    x_direction = x_axis = None
    if p["kind"] == "single":
        q, x_direction, x_axis = core.single_orientation(lat, p.get("orientation") or {})
        p["quat"] = [float(v) for v in q]
    desc = core.make_description(p)
    log(f"building {p['kind']}: box {desc['box_A']} Å, {len(desc['grains'])} grain(s)")
    built = core.build(desc, log=log)
    t_build = time.time() - t0
    n = len(built["pos"])
    log(f"{n} atoms ({built['removed']} removed at grain boundaries) in {t_build:.1f} s")
    cell, basis, _ = core.lattice_arrays(lat)
    per = core.periodicity(built["pos"], desc["box_A"], desc["min_dist_A"],
                           core.nearest_neighbour_distance(cell, basis),
                           breaks=core.crystal_continuity(desc, built["pos"], built["grain_id"],
                                                          built["species"]),
                           grain_id=built["grain_id"])
    log(per["note"])
    simrun.write_text("structure.extxyz",
                      core.extxyz_text(built["pos"], built["species_names"], built["species"],
                                       built["grain_id"], built["layer"], desc["box_A"],
                                       pbc=per["pbc"], pbc_tested=True))
    if p.get("lmp", True):
        simrun.write_text("structure.lmp",
                          core.lmp_text(built["pos"], built["species_names"], built["species"],
                                        desc["box_A"],
                                        title=core.lmp_title(p["builder"], per["note"])))
    simrun.write_json("grains.json", desc)
    simrun.write_json("truth.json", truth_of(desc, lat, built, p))
    t_write = time.time() - t0 - t_build
    log(f"files written in {t_write:.1f} s")
    values = core.evaluate(built["pos"], built["grain_id"], desc, p["n_grains_requested"],
                           species=built["species"])
    extra = {}
    if desc["kind"] == "bicrystal":
        o = values["orientations"]
        if o.get("0", {}).get("quat") and o.get("1", {}).get("quat"):
            extra["misorientation_measured_deg"] = core.misorientation_deg(
                o["0"]["quat"], o["1"]["quat"], lat)
        extra["misorientation_stated_deg"] = core.misorientation_deg(
            desc["grains"][0]["quat"], desc["grains"][1]["quat"], lat)
    summary = {
        "n_atoms": n,
        "removed_at_boundaries": built["removed"],
        "boundary_removed_frac": built["boundary_removed_frac"],
        "density_ratio_removed": built["density_ratio_removed"],
        "box_A": desc["box_A"],
        "periodicity": per,
        "kind": desc["kind"],
        "min_dist_A": desc["min_dist_A"],
        "lattice_a_A": lat.get("a_A"),
        "lattice_source": lat.get("a_source"),
        "x_direction": x_direction,
        "x_axis": x_axis,
        "quat": p.get("quat"),
        "grain_atoms": {str(g["grain_id"]): g["n_atoms"] for g in desc["grains"]},
        "seconds_build": round(t_build, 2),
        "seconds_write": round(t_write, 2),
        "seconds_total": round(time.time() - t0, 2),
        **values,
        **extra,
    }
    simrun.write_json("summary.json", summary)
    log(f"checks computed; total {summary['seconds_total']:.1f} s")
    return 0


if __name__ == "__main__":
    np.seterr(all="ignore")
    sys.exit(main())
