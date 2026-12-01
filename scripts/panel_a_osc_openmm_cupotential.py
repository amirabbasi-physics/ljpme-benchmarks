#!/usr/bin/env python3
"""Panel A (moving-atom sweep, Δd = 0.01 nm, 361 points in [0.40, 4.00] nm):
OpenMM 8.4 + NVIDIA cuPotential 0.3.5 (Prolate & PME LJPME, fixed tol = 5e-4).
Records BOTH fz1 (fixed atom 1) AND -fz2 (moving atom 2)."""
import csv
import os
import openmm as mm
import openmm.unit as unit
import nv_openmm_plugin as nv

WORKDIR = os.environ.get("S6_WORKDIR", "/tmp/pd-s6/panel_a_osc")
OUTCSV = os.path.join(WORKDIR, "panel_a_osc_openmm_cupotential.csv")
os.makedirs(WORKDIR, exist_ok=True)

C6 = 0.0062647225
C12 = 9.847044e-6
SIGMA = (C12 / C6) ** (1.0 / 6.0)
EPSILON = (C6 * C6) / (4.0 * C12)
X0, Y0, Z0 = 5.013, 5.017, 5.011
DISTANCES = [round(0.40 + 0.01 * i, 4) for i in range(361)]
CUTOFFS = [0.9, 1.0, 1.2, 1.5, 2.0, 2.5]


def eval_cupo(rc, cupo_algo="Prolate", tol=5e-4):
    system = mm.System()
    system.setDefaultPeriodicBoxVectors(
        mm.Vec3(10.0, 0, 0) * unit.nanometer,
        mm.Vec3(0, 10.0, 0) * unit.nanometer,
        mm.Vec3(0, 0, 20.0) * unit.nanometer,
    )
    system.addParticle(39.948)
    system.addParticle(39.948)
    nb = mm.NonbondedForce()
    nb.setNonbondedMethod(mm.NonbondedForce.LJPME)
    nb.setCutoffDistance(rc * unit.nanometer)
    nb.setUseDispersionCorrection(False)
    nb.setEwaldErrorTolerance(tol)
    nb.addParticle(0.0, SIGMA, EPSILON)
    nb.addParticle(0.0, SIGMA, EPSILON)
    algo = nv.NonbondedForce.Prolate if cupo_algo == "Prolate" else nv.NonbondedForce.PME
    system.addForce(nv.NonbondedForce(nb, 0.0, algo))

    integ = mm.VerletIntegrator(0.002 * unit.picosecond)
    plat = mm.Platform.getPlatformByName("CUDA")
    ctx = mm.Context(system, integ, plat, {"Precision": "mixed"})
    mesh_str = f"cupo_{cupo_algo}_tol{tol:g}"
    out = []
    for d in DISTANCES:
        ctx.setPositions([mm.Vec3(X0, Y0, Z0), mm.Vec3(X0, Y0, Z0 + d)] * unit.nanometer)
        f = ctx.getState(getForces=True).getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer)
        out.append((float(f[0, 2]), float(-f[1, 2])))
    del ctx, integ, system
    return out, mesh_str


def main():
    rows = []
    for base_tag, method, algo in (
        ("cupo_prolate_tol5e-4", "cuPo_Prolate", "Prolate"),
        ("cupo_pme_tol5e-4", "cuPo_PME", "PME"),
    ):
        for rc in CUTOFFS:
            tag = f"{base_tag}_rc{rc}"
            vals, mstr = eval_cupo(rc, cupo_algo=algo, tol=5e-4)
            for d, (f1, nf2) in zip(DISTANCES, vals):
                rows.append(("openmm_cupo_0.3.5", tag, method, rc, 0.0, 5e-4, mstr, d, f1, nf2))
    with open(OUTCSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["engine", "case", "method", "rc_nm", "fs_nm", "rtol", "mesh_info", "d_nm", "fz1_fixed", "neg_fz2_moving"])
        w.writerows(rows)
    print(f"Wrote {len(rows)} rows to {OUTCSV}")


if __name__ == "__main__":
    main()
