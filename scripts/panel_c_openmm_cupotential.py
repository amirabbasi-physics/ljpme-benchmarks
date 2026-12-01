#!/usr/bin/env python3
"""Panel C (Carlson et al. JPCL 2024 SI Fig. S5c & Table S6):
OpenMM 8.4 + NVIDIA cuPotential 0.3.5 Prolate LJPME surface tension probe on the
shared 2,700-water SPC/E planar slab (4.50 x 4.50 x 16.00 nm, 300 K, dt = 2 fs).
On RTX 3090 (CUDA 13.0), cuPotential 0.3.5 terminates with a CUDA __trap() inside
cupo_cell_list_execute on this inhomogeneous slab geometry (see results/openmm_cupotential_failures.txt)."""
import os
import openmm as mm
import openmm.unit as unit
import nv_openmm_plugin as nv

WORKDIR = os.environ.get("S6_WORKDIR", "/tmp/pd-s6/panel_c")
SIGMA_O, EPS_O = 0.316557, 0.650194
Q_O, Q_H = -0.8476, 0.4238
M_O, M_H = 15.9994, 1.0080
D_OH, D_HH = 0.1, 0.1632993161855452


def read_gro(path):
    with open(path) as f:
        lines = f.read().splitlines()
    n_atoms = int(lines[1].strip())
    pos = [mm.Vec3(float(l[20:28]), float(l[28:36]), float(l[36:44])) for l in lines[2:2 + n_atoms]]
    box = [float(v) for v in lines[2 + n_atoms].split()[:3]]
    return pos, box


def main():
    pos, (Lx, Ly, Lz) = read_gro(os.path.join(WORKDIR, "slab_2700.gro"))
    system = mm.System()
    system.setDefaultPeriodicBoxVectors(
        mm.Vec3(Lx, 0, 0) * unit.nanometer,
        mm.Vec3(0, Ly, 0) * unit.nanometer,
        mm.Vec3(0, 0, Lz) * unit.nanometer,
    )
    nb = mm.NonbondedForce()
    nb.setNonbondedMethod(mm.NonbondedForce.LJPME)
    nb.setCutoffDistance(1.0 * unit.nanometer)
    nb.setUseDispersionCorrection(False)
    nb.setEwaldErrorTolerance(5e-4)
    for _ in range(len(pos) // 3):
        o, h1, h2 = system.addParticle(M_O), system.addParticle(M_H), system.addParticle(M_H)
        system.addConstraint(o, h1, D_OH)
        system.addConstraint(o, h2, D_OH)
        system.addConstraint(h1, h2, D_HH)
        nb.addParticle(Q_O, SIGMA_O, EPS_O)
        nb.addParticle(Q_H, 1.0, 0.0)
        nb.addParticle(Q_H, 1.0, 0.0)
        nb.addException(o, h1, 0.0, 1.0, 0.0)
        nb.addException(o, h2, 0.0, 1.0, 0.0)
        nb.addException(h1, h2, 0.0, 1.0, 0.0)
    system.addForce(nv.NonbondedForce(nb, 0.0, nv.NonbondedForce.Prolate))
    integ = mm.LangevinMiddleIntegrator(300.0 * unit.kelvin, 1.0 / unit.picosecond, 0.002 * unit.picosecond)
    ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
    ctx.setPositions(pos * unit.nanometer)
    integ.step(100)
    print("Completed 100 steps without trap")


if __name__ == "__main__":
    main()
