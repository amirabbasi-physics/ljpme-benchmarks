#!/usr/bin/env python3
"""
Panel A (moving-atom sweep, Δd = 0.01 nm, 361 points in [0.40, 4.00] nm):
Records BOTH fz1 (fixed atom 1 at z0) AND -fz2 (moving atom 2 at z0 + d) so that
the full grid-period self-force oscillation (matching Carlson et al. Fig. S5a!)
and phase-independent max oscillation amplitude are captured cleanly.
"""
import csv
import os
import subprocess
import sys
import struct

GMX = "/net/storage/abbaa90/gromacs-gpu/bin/gmx"
WORKDIR = "/tmp/pd-s6/panel_a_osc"
OUTCSV = os.path.join(WORKDIR, "panel_a_osc_gromacs.csv")
os.makedirs(WORKDIR, exist_ok=True)

C6 = 0.0062647225
C12 = 9.847044e-6
SIGMA = (C12 / C6) ** (1.0 / 6.0)
EPSILON = (C6 * C6) / (4.0 * C12)
X0, Y0, Z0 = 5.013, 5.017, 5.011
DISTANCES = [round(0.40 + 0.01 * i, 4) for i in range(361)]
CUTOFFS = [0.9, 1.0, 1.2, 1.5, 2.0, 2.5]


def run_cmd(cmd):
    p = subprocess.run(cmd, cwd=WORKDIR, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if p.returncode != 0:
        print("FAILED:", " ".join(cmd))
        print(p.stdout[-2000:])
        sys.exit(1)
    return p.stdout


def write_top_and_traj():
    top = os.path.join(WORKDIR, "ar2.top")
    with open(top, "w") as f:
        f.write(f"""[ defaults ]
1 2 no 1.0 1.0

[ atomtypes ]
AR 18 39.948 0.0 A {SIGMA:.12f} {EPSILON:.12f}

[ moleculetype ]
AR 1

[ atoms ]
1 AR 1 AR AR 1 0.0 39.948

[ system ]
Two Argon atoms

[ molecules ]
AR 2
""")
    # Multi-frame .gro trajectory for gmx mdrun -rerun!
    g96_frames = []
    gro0 = os.path.join(WORKDIR, "frame0.gro")
    traj_gro = os.path.join(WORKDIR, "traj.gro")
    for idx, d in enumerate(DISTANCES):
        frame = (
            f"d={d:.4f} t={idx:.3f}\n"
            f"    2\n"
            f"    1AR      AR    1{X0:8.4f}{Y0:8.4f}{Z0:8.4f}\n"
            f"    2AR      AR    2{X0:8.4f}{Y0:8.4f}{Z0 + d:8.4f}\n"
            f"  10.00000  10.00000  20.00000\n"
        )
        if idx == 0:
            with open(gro0, "w") as f:
                f.write(frame)
        g96_frames.append(frame)
    with open(traj_gro, "w") as f:
        f.write("".join(g96_frames))
    # Convert to trr for precision? Actually gmx mdrun -rerun reads .gro directly with 0.0001 nm precision!
    return top, gro0, traj_gro


def parse_forces_from_dump(trr_path):
    out = run_cmd([GMX, "dump", "-f", trr_path])
    frames = []
    cur = []
    in_f = False
    for line in out.splitlines():
        s = line.strip()
        if s.startswith("f ("):
            in_f = True
            cur = []
        elif in_f and s.startswith("f["):
            # f[    0]={ 1.23e-04,  0.00e+00, -3.45e-03}
            inside = s.split("{")[1].split("}")[0]
            fz = float(inside.split(",")[2])
            cur.append(fz)
            if len(cur) == 2:
                frames.append((cur[0], cur[1]))
                in_f = False
    return frames


def eval_case(top, gro0, traj_gro, tag, vdwtype, rc, fs, rtol):
    mdp = os.path.join(WORKDIR, f"{tag}.mdp")
    if vdwtype == "Cut-off":
        vdw_str = f"vdwtype = Cut-off\nrvdw = {rc:.4f}\nvdw-modifier = None"
    else:
        vdw_str = f"""vdwtype = PME
lj-pme-comb-rule = Geometric
rvdw = {rc:.4f}
fourierspacing = {fs:.4f}
ewald-rtol-lj = {rtol:g}
pme-order = 4"""
    with open(mdp, "w") as f:
        f.write(f"""integrator = md
nsteps = 0
cutoff-scheme = Verlet
verlet-buffer-tolerance = -1
rlist = {rc + 0.1:.4f}
pbc = xyz
coulombtype = Cut-off
rcoulomb = {rc:.4f}
{vdw_str}
DispCorr = no
nstfout = 1
""")
    tpr = os.path.join(WORKDIR, f"{tag}.tpr")
    run_cmd([GMX, "grompp", "-f", mdp, "-c", gro0, "-p", top, "-o", tpr, "-maxwarn", "5"])
    run_cmd([GMX, "mdrun", "-s", tpr, "-rerun", traj_gro, "-o", f"{tag}.trr", "-ntmpi", "1", "-ntomp", "4", "-nb", "cpu"])
    frames = parse_forces_from_dump(os.path.join(WORKDIR, f"{tag}.trr"))
    assert len(frames) == len(DISTANCES), f"Expected {len(DISTANCES)}, got {len(frames)}"
    return frames


def main():
    top, gro0, traj_gro = write_top_and_traj()
    rows = []
    # Exact ref
    ref_frames = eval_case(top, gro0, traj_gro, "ref_exact_rc4", "Cut-off", 4.0, 0.0, 0.0)
    ref_f = [f1 for f1, f2 in ref_frames]
    for d, (f1, f2) in zip(DISTANCES, ref_frames):
        rows.append(("gromacs_2026.2", "ref_exact_rc4", "ExactLJ", 4.0, 0.0, 0.0, "none", d, f1, -f2))

    for fs, rtol in ((0.12, 0.01), (0.06, 0.01), (0.12, 0.001)):
        for rc in CUTOFFS:
            tag = f"ljpme_fs{fs}_rtol{rtol}_rc{rc}"
            frames = eval_case(top, gro0, traj_gro, tag, "PME", rc, fs, rtol)
            errs2 = [abs(-f2 - fr) for d, (f1, f2), fr in zip(DISTANCES, frames, ref_f) if d >= 1.5]
            neg2 = sum(1 for d, (f1, f2) in zip(DISTANCES, frames) if d > rc and (-f2) < 0)
            mesh = "84x84x168" if fs == 0.12 else "168x168x336"
            print(f"GMX {tag:<32s} | max|err_atom2|(d>=1.5)={max(errs2):.3e} | neg_pts={neg2:3d} | {mesh}")
            sys.stdout.flush()
            for d, (f1, f2) in zip(DISTANCES, frames):
                rows.append(("gromacs_2026.2", tag, "LJPME_P4", rc, fs, rtol, mesh, d, f1, -f2))

    with open(OUTCSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["engine", "case", "method", "rc_nm", "fs_nm", "rtol", "mesh_info", "d_nm", "fz1_fixed", "neg_fz2_moving"])
        w.writerows(rows)
    print(f"Wrote {len(rows)} rows to {OUTCSV}")


if __name__ == "__main__":
    main()
