#!/usr/bin/env python3
"""Panel A (Carlson et al. JPCL 2024 SI Fig. S5a): Two neutral Argon atoms in
vacuum (10 x 10 x 20 nm box) evaluated with OpenMM 8.4 + NVIDIA cuPotential 0.3.5
(Prolate & PME LJPME, fixed ewaldErrorTolerance = 5e-4)."""
import csv
import os
import openmm as mm
import openmm.unit as u
import nv_openmm_plugin as nv

WORKDIR = os.environ.get("S6_WORKDIR", "/tmp/pd-s6/panel_a")
OUTCSV = os.path.join(WORKDIR, "panel_a_openmm_cupotential.csv")
os.makedirs(WORKDIR, exist_ok=True)

C6 = 0.0062647225
C12 = 9.847044e-6
SIGMA = (C12 / C6) ** (1.0 / 6.0)
EPSILON = (C6 * C6) / (4.0 * C12)

BOX = (10.0, 10.0, 20.0)
X0, Y0, Z0 = 5.013, 5.017, 5.011
DISTANCES = [round(0.40 + 0.02 * i, 4) for i in range(181)]
CUTOFFS = [0.9, 1.0, 1.2, 1.5, 2.0, 2.5]


def eval_cupo(tag, rc, mode, tol=5e-4):
    sys = mm.System()
    sys.setDefaultPeriodicBoxVectors(mm.Vec3(BOX[0], 0, 0), mm.Vec3(0, BOX[1], 0), mm.Vec3(0, 0, BOX[2]))
    f = mm.NonbondedForce()
    for _ in range(2):
        sys.addParticle(39.948)
        f.addParticle(0.0, SIGMA, EPSILON)
    f.setNonbondedMethod(mm.NonbondedForce.LJPME)
    f.setCutoffDistance(rc)
    f.setEwaldErrorTolerance(tol)
    f.setUseDispersionCorrection(False)
    algo = nv.NonbondedForce.Prolate if mode == "cupo_prolate" else nv.NonbondedForce.PME
    sys.addForce(nv.NonbondedForce(f, 0.0, algo))

    plat = mm.Platform.getPlatformByName("CUDA")
    ctx = mm.Context(sys, mm.VerletIntegrator(0.002), plat, {"Precision": "mixed"})
    mesh_info = f"{mode}_tol{tol}"
    fz_vals = []
    for d in DISTANCES:
        ctx.setPositions([mm.Vec3(X0, Y0, Z0), mm.Vec3(X0, Y0, Z0 + d)])
        st = ctx.getState(getForces=True)
        fz = st.getForces(asNumpy=True).value_in_unit(u.kilojoules_per_mole / u.nanometer)[0][2]
        fz_vals.append(float(fz))
    del ctx
    return fz_vals, mesh_info


def main():
    rows = []
    for mode in ("cupo_prolate", "cupo_pme"):
        for rc in CUTOFFS:
            tag = f"{mode}_tol5e-04_rc{rc:.1f}"
            fzs, minfo = eval_cupo(tag, rc, mode, tol=5e-4)
            for d, fz in zip(DISTANCES, fzs):
                rows.append(("openmm_cupotential_0.3.5", tag, mode, rc, 0.0, 5e-4, minfo, d, fz))
    with open(OUTCSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["engine", "case", "method", "rc_nm", "fs_nm", "rtol", "mesh_info", "d_nm", "fz_kJ_mol_nm"])
        w.writerows(rows)
    print(f"Wrote {len(rows)} rows to {OUTCSV}")


if __name__ == "__main__":
    main()
