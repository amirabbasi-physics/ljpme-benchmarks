#!/usr/bin/env python3
"""Panel B (Carlson et al. JPCL 2024 SI Fig. S5b):
OpenMM 8.4 + NVIDIA cuPotential 0.3.5 wall-time benchmarks on shared bulk_4096.gro
(4.967^3 nm) and droplet_4096.gro (10.0^3 nm), sweeping rvdw in {0.9, 1.0, 1.25, 1.5, 1.75, 2.0} nm
(NVT 300 K, dt = 2 fs, LangevinMiddle gamma = 1/ps, rigid SETTLE water).
Isolates each cuPotential run in a subprocess so cell-grid / CUDA __trap() failures are logged cleanly."""
import csv
import json
import os
import subprocess
import sys
import time
import openmm as mm
import openmm.unit as unit
import nv_openmm_plugin as nv

WORKDIR = os.environ.get("S6_WORKDIR", "/tmp/pd-s6/panel_b")
OUTCSV = os.path.join(WORKDIR, "panel_b_openmm_cupotential.csv")

SIGMA_O = 0.316557
EPS_O   = 0.650194
Q_O     = -0.8476
Q_H     =  0.4238
M_O     = 15.9994
M_H     =  1.0080
D_OH    = 0.1
D_HH    = 0.1632993161855452
CUTOFFS = [0.9, 1.0, 1.25, 1.5, 1.75, 2.0]


def read_gro(path):
    with open(path) as f:
        lines = f.read().splitlines()
    n_atoms = int(lines[1].strip())
    pos, vel = [], []
    for line in lines[2:2 + n_atoms]:
        pos.append(mm.Vec3(float(line[20:28]), float(line[28:36]), float(line[36:44])))
        if len(line) >= 68:
            vel.append(mm.Vec3(float(line[44:52]), float(line[52:60]), float(line[60:68])))
    box = [float(v) for v in lines[2 + n_atoms].split()[:3]]
    return pos, vel, box


def build_cupo_system(n_mol, box, method_kind, rc, cupo_algo="Prolate", tol=5e-4):
    L = box[0]
    system = mm.System()
    system.setDefaultPeriodicBoxVectors(
        mm.Vec3(L, 0, 0) * unit.nanometer,
        mm.Vec3(0, L, 0) * unit.nanometer,
        mm.Vec3(0, 0, L) * unit.nanometer,
    )
    nb = mm.NonbondedForce()
    nb.setCutoffDistance(rc * unit.nanometer)
    nb.setUseDispersionCorrection(False)
    nb.setEwaldErrorTolerance(tol)
    if method_kind == "fswitch":
        nb.setNonbondedMethod(mm.NonbondedForce.PME)
        nb.setUseSwitchingFunction(True)
        nb.setSwitchingDistance((rc - 0.1) * unit.nanometer)
    else:
        nb.setNonbondedMethod(mm.NonbondedForce.LJPME)

    for _ in range(n_mol):
        o = system.addParticle(M_O)
        h1 = system.addParticle(M_H)
        h2 = system.addParticle(M_H)
        system.addConstraint(o, h1, D_OH)
        system.addConstraint(o, h2, D_OH)
        system.addConstraint(h1, h2, D_HH)
        nb.addParticle(Q_O, SIGMA_O, EPS_O)
        nb.addParticle(Q_H, 1.0, 0.0)
        nb.addParticle(Q_H, 1.0, 0.0)
        nb.addException(o, h1, 0.0, 1.0, 0.0)
        nb.addException(o, h2, 0.0, 1.0, 0.0)
        nb.addException(h1, h2, 0.0, 1.0, 0.0)

    algo = nv.NonbondedForce.Prolate if cupo_algo == "Prolate" else nv.NonbondedForce.PME
    system.addForce(nv.NonbondedForce(nb, 0.0, algo))
    return system


def bench_worker(sys_name, gro_path, mode, method_kind, rc, cupo_algo, nsteps, warmup=2000):
    pos, vel, box = read_gro(gro_path)
    system = build_cupo_system(len(pos) // 3, box, method_kind, rc, cupo_algo=cupo_algo, tol=5e-4)
    integ = mm.LangevinMiddleIntegrator(300.0 * unit.kelvin, 1.0 / unit.picosecond, 0.002 * unit.picosecond)
    plat = mm.Platform.getPlatformByName("CUDA")
    ctx = mm.Context(system, integ, plat, {"Precision": "mixed"})
    ctx.setPositions(pos * unit.nanometer)
    if vel:
        ctx.setVelocities(vel * unit.nanometer / unit.picosecond)
    else:
        ctx.setVelocitiesToTemperature(300.0 * unit.kelvin, 2024)
    integ.step(warmup)
    ctx.getState(getPositions=False)
    t0 = time.perf_counter()
    integ.step(nsteps)
    ctx.getState(getPositions=False)
    elapsed = time.perf_counter() - t0
    steps_s = nsteps / elapsed
    ns_day = steps_s * 0.002 * 86.4
    hr_ns = 24.0 / ns_day
    del ctx, integ, system
    return {
        "engine": "openmm_cupo_0.3.5",
        "system": sys_name,
        "mode": mode,
        "rc_nm": f"{rc:.2f}",
        "fs_nm": "0.00",
        "tol": "0.0005",
        "mesh": f"cupo_{cupo_algo}_tol0.0005",
        "nsteps": nsteps,
        "steps_per_s": f"{steps_s:.2f}",
        "ns_per_day": f"{ns_day:.4f}",
        "hour_per_ns": f"{hr_ns:.6f}",
    }


def run_isolated(sys_name, gro_path, mode, method_kind, rc, cupo_algo, nsteps):
    cmd = [sys.executable, __file__, "--worker", sys_name, gro_path, mode, method_kind, str(rc), cupo_algo, str(nsteps)]
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout.splitlines():
        if line.startswith("JSON_ROW:"):
            r = json.loads(line[len("JSON_ROW:"):])
            print(f"{r['engine']:<18s} {r['system']:<12s} {r['mode']:<18s} rc={rc:.2f} | "
                  f"{float(r['steps_per_s']):8.1f} steps/s | {float(r['ns_per_day']):7.2f} ns/d")
            return r
    print(f"SKIPPED openmm_cupo_0.3.5 {sys_name:<12s} {mode:<18s} rc={rc:.2f} (exit={p.returncode})")
    return None


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        _, _, sys_name, gro_path, mode, method_kind, rc_s, cupo_algo, nsteps_s = sys.argv
        r = bench_worker(sys_name, gro_path, mode, method_kind, float(rc_s), cupo_algo, int(nsteps_s))
        print("JSON_ROW:" + json.dumps(r))
        return

    rows = []
    for sys_name, gro_name in (("bulk_4096", "bulk_4096.gro"), ("droplet_4096", "droplet_4096.gro")):
        gro_path = os.path.join(WORKDIR, gro_name)
        for rc in CUTOFFS:
            for mode, mkind, algo, nst in (
                ("prolate_fswitch",  "fswitch",    "Prolate", 15000),
                ("prolate_ljpme5e4", "ljpme_auto", "Prolate", 12000),
                ("pme_ljpme5e4",     "ljpme_auto", "PME",     12000),
            ):
                r = run_isolated(sys_name, gro_path, mode, mkind, rc, algo, nst)
                if r is not None:
                    rows.append(r)

    with open(OUTCSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} rows to {OUTCSV}")


if __name__ == "__main__":
    main()
