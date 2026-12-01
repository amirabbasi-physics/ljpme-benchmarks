#!/usr/bin/env python3
"""Panel A (Carlson et al. JPCL 2024 SI Fig. S5a): Two neutral Argon atoms in
vacuum (10 x 10 x 20 nm box) evaluated with GROMACS 2026.2 GPU LJPME."""

import csv
import math
import os
import subprocess
import sys

GMX = "/net/storage/abbaa90/gromacs-gpu/bin/gmx"
WORKDIR = "/tmp/pd-s6/panel_a/gmx"
OUTCSV = "/tmp/pd-s6/panel_a/panel_a_gromacs.csv"

# GROMOS53a6 Argon parameters (exact match to SI Section S2 / gromos53a6.ff)
C6 = 0.0062647225
C12 = 9.847044e-6
SIGMA = (C12 / C6) ** (1.0 / 6.0)
EPSILON = (C6 * C6) / (4.0 * C12)

BOX = (10.0, 10.0, 20.0)
X0, Y0, Z0 = 5.013, 5.017, 5.011
DISTANCES = [round(0.40 + 0.02 * i, 4) for i in range(181)]  # 0.40 .. 4.00 nm
CUTOFFS = [0.9, 1.0, 1.2, 1.5, 2.0, 2.5]

os.makedirs(WORKDIR, exist_ok=True)


def run_cmd(cmd, cwd=WORKDIR):
    p = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}\nSTDOUT:\n{p.stdout}\nSTDERR:\n{p.stderr}")
    return p


def write_topology():
    top = f"""[ defaults ]
1 2 yes 1.0 1.0

[ atomtypes ]
AR 39.948 0.000 A {SIGMA:.10f} {EPSILON:.10f}

[ moleculetype ]
AR 1

[ atoms ]
1 AR 1 AR AR 1 0.0 39.948

[ system ]
Two Argon Atoms

[ molecules ]
AR 2
"""
    with open(os.path.join(WORKDIR, "topol.top"), "w") as f:
        f.write(top)


def write_multi_gro():
    gro_path = os.path.join(WORKDIR, "traj.gro")
    conf_path = os.path.join(WORKDIR, "conf.gro")
    with open(gro_path, "w") as fg:
        for idx, d in enumerate(DISTANCES):
            block = (
                f"Two Ar d={d:.4f}, t= {idx:.3f}\n"
                f"2\n"
                f"{1:5d}{'AR':<5s}{'AR':>5s}{1:5d}{X0:8.3f}{Y0:8.3f}{Z0:8.3f}\n"
                f"{2:5d}{'AR':<5s}{'AR':>5s}{2:5d}{X0:8.3f}{Y0:8.3f}{Z0 + d:8.3f}\n"
                f"  {BOX[0]:8.5f}  {BOX[1]:8.5f}  {BOX[2]:8.5f}\n"
            )
            fg.write(block)
            if idx == 0:
                with open(conf_path, "w") as fc:
                    fc.write(block)
    # Convert multi-frame .gro to .trr for fast mdrun -rerun
    run_cmd([GMX, "trjconv", "-f", "traj.gro", "-o", "traj.trr"])


def eval_case(tag, vdwtype, rvdw, fs=None, rtol=0.01):
    mdp = f"""integrator = md
nsteps = 0
dt = 0.002
nstfout = 1
cutoff-scheme = Verlet
verlet-buffer-tolerance = -1
rlist = {rvdw + 0.2:.3f}
coulombtype = Cut-off
rcoulomb = {rvdw:.3f}
vdwtype = {vdwtype}
rvdw = {rvdw:.3f}
vdw-modifier = None
DispCorr = no
"""
    if vdwtype == "PME":
        mdp += f"""fourierspacing = {fs:.4f}
pme-order = 4
ewald-rtol-lj = {rtol:.6g}
lj-pme-comb-rule = Geometric
"""
    mdp_file = os.path.join(WORKDIR, f"{tag}.mdp")
    tpr_file = os.path.join(WORKDIR, f"{tag}.tpr")
    with open(mdp_file, "w") as f:
        f.write(mdp)
    run_cmd([GMX, "grompp", "-f", mdp_file, "-c", "conf.gro", "-p", "topol.top", "-o", tpr_file, "-maxwarn", "5"])
    run_cmd([GMX, "mdrun", "-s", tpr_file, "-rerun", "traj.trr", "-ntmpi", "1", "-ntomp", "8", "-nb", "gpu", "-pme", "auto", "-deffnm", tag])
    # Parse mesh from log
    mesh_str = ""
    log_path = os.path.join(WORKDIR, f"{tag}.log")
    with open(log_path) as fl:
        for line in fl:
            if "LJ-PME" in line and "grid" in line.lower():
                mesh_str = line.strip()
                break
            if "Fourier grid" in line:
                mesh_str = line.strip()
    # Extract forces on atom 1 via gmx traj
    xvg_file = os.path.join(WORKDIR, f"{tag}_f.xvg")
    p = subprocess.run(
        [GMX, "traj", "-f", f"{tag}.trr", "-s", tpr_file, "-of", xvg_file],
        cwd=WORKDIR, input="0\n", stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    if p.returncode != 0:
        raise RuntimeError(p.stderr)
    fz_vals = []
    with open(xvg_file) as fx:
        for line in fx:
            if line.startswith(("#", "@")):
                continue
            parts = line.split()
            # cols: time, f1x, f1y, f1z, f2x, f2y, f2z
            # Attractive force pulls atom 1 toward atom 2 (+z direction => f1z > 0)
            fz_vals.append(float(parts[3]))
    assert len(fz_vals) == len(DISTANCES), f"Expected {len(DISTANCES)}, got {len(fz_vals)}"
    return fz_vals, mesh_str


def main():
    write_topology()
    write_multi_gro()
    rows = []

    cases = [("ref_cutoff4", "Cut-off", 4.0, 0.0, 0.0)]
    for fs in (0.12, 0.06):
        for rc in CUTOFFS:
            cases.append((f"ljpme_fs{fs:.2f}_rtol0.01_rc{rc:.1f}", "PME", rc, fs, 0.01))
    for rc in (1.0, 1.5):
        cases.append((f"ljpme_fs0.12_rtol0.001_rc{rc:.1f}", "PME", rc, 0.12, 0.001))
        cases.append((f"ljpme_fs0.06_rtol0.001_rc{rc:.1f}", "PME", rc, 0.06, 0.001))

    for tag, vdwtype, rc, fs, rtol in cases:
        fz_vals, mesh_str = eval_case(tag, vdwtype, rc, fs, rtol)
        f_at_2 = fz_vals[DISTANCES.index(2.0)]
        f_at_3 = fz_vals[DISTANCES.index(3.0)]
        print(f"GROMACS {tag:34s} | F(2nm)={f_at_2:+.4e} F(3nm)={f_at_3:+.4e} | {mesh_str}", flush=True)
        for d, fz in zip(DISTANCES, fz_vals):
            rows.append(("gromacs_2026.2", tag, vdwtype, rc, fs, rtol, mesh_str, d, fz))

    with open(OUTCSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["engine", "case", "method", "rc_nm", "fs_nm", "rtol", "mesh_info", "d_nm", "fz_kJ_mol_nm"])
        w.writerows(rows)
    print(f"Wrote {len(rows)} rows to {OUTCSV}")


if __name__ == "__main__":
    main()
