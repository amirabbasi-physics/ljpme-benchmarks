#!/usr/bin/env python3
"""
Panel B (Carlson et al. JPCL 2024 SI Fig. S5b):
1. Generate and equilibrate shared 4,096 SPC/E water configurations:
   - bulk_4096.gro    : 4.967 x 4.967 x 4.967 nm cubic box (rho = 0.999 g/cm^3)
   - droplet_4096.gro : 10.0  x 10.0  x 10.0  nm cubic box (relaxed water droplet in vacuum)
2. Benchmark GROMACS 2026.2 GPU NVT (300 K, dt = 2 fs, SETTLE) across rvdw in
   {0.9, 1.0, 1.25, 1.5, 1.75, 2.0} nm for:
   - force-switch (rvdw-switch = rvdw - 0.1, Coulomb PME fs=0.12, full GPU -pme gpu -update gpu)
   - LJPME fs=0.12 nm, ewald-rtol-lj=0.01 (-nb gpu -pme auto -> CPU PME fallback)
   - LJPME fs=0.06 nm, ewald-rtol-lj=0.01 (-nb gpu -pme auto -> CPU PME fallback)
"""
import csv
import math
import os
import re
import subprocess
import sys

GMX = os.environ.get("GMX_BIN", "gmx")
WORKDIR = os.environ.get("PD_S6_PANEL_B_DIR", "/tmp/pd-s6/panel_b")
OUTCSV = os.path.join(WORKDIR, "panel_b_gromacs.csv")
os.makedirs(WORKDIR, exist_ok=True)

# Harmonized SPC/E parameters (GROMACS spce.itp & PD tutorials/T06)
SIGMA_O = 0.316557
EPS_O   = 0.650194
Q_O     = -0.8476
Q_H     =  0.4238
M_O     = 15.9994
M_H     =  1.0080
D_OH    = 0.1
D_HH    = 0.1632993161855452

L_BULK    = 4.967
L_DROPLET = 10.0
CUTOFFS   = [0.9, 1.0, 1.25, 1.5, 1.75, 2.0]
NTOMP     = int(os.environ.get("GMX_NTOMP", "10"))


def write_topology(path, n_mol=4096):
    text = f"""[ defaults ]
; nbfunc comb-rule gen-pairs fudgeLJ fudgeQQ
1 2 yes 0.5 0.8333333333

[ atomtypes ]
OW  8  {M_O:.6f}  0.0000  A  {SIGMA_O:.8f}  {EPS_O:.8f}
HW  1  {M_H:.6f}  0.0000  A  0.00000000    0.00000000

[ moleculetype ]
SOL  2

[ atoms ]
1  OW  1  SOL  OW   1  {Q_O: .6f}  {M_O:.6f}
2  HW  1  SOL  HW1  1  {Q_H: .6f}  {M_H:.6f}
3  HW  1  SOL  HW2  1  {Q_H: .6f}  {M_H:.6f}

[ settles ]
1  1  {D_OH:.10f}  {D_HH:.16f}

[ exclusions ]
1 2 3
2 1 3
3 1 2

[ system ]
SPC/E 4096 water

[ molecules ]
SOL  {n_mol}
"""
    with open(path, "w") as f:
        f.write(text)


def write_initial_lattice_gro(path, n_side=16, L=L_BULK):
    n_mol = n_side ** 3
    n_atoms = 3 * n_mol
    spacing = L / n_side
    th = 2.0 * math.asin(D_HH / (2.0 * D_OH))
    # Water in xz-plane: O at origin, H1 along +x, H2 at angle th
    h1_dx, h1_dy, h1_dz = D_OH, 0.0, 0.0
    h2_dx, h2_dy, h2_dz = D_OH * math.cos(th), 0.0, D_OH * math.sin(th)
    lines = [f"SPC/E {n_mol} initial lattice", f"{n_atoms:5d}"]
    atom_id = 0
    mol_id = 0
    for ix in range(n_side):
        for iy in range(n_side):
            for iz in range(n_side):
                mol_id += 1
                ox = (ix + 0.5) * spacing
                oy = (iy + 0.5) * spacing
                oz = (iz + 0.5) * spacing
                # Alternate flip to avoid overlapping H with neighbor O
                s = 1.0 if ((ix + iy + iz) % 2 == 0) else -1.0
                for name, dx, dy, dz in (
                    ("OW", 0.0, 0.0, 0.0),
                    ("HW1", s * h1_dx, h1_dy, s * h1_dz),
                    ("HW2", s * h2_dx, h2_dy, s * h2_dz),
                ):
                    atom_id += 1
                    lines.append(
                        f"{mol_id % 100000:5d}{'SOL':<5s}{name:>5s}{atom_id % 100000:5d}"
                        f"{ox + dx:8.3f}{oy + dy:8.3f}{oz + dz:8.3f}"
                    )
    lines.append(f"  {L:10.5f}  {L:10.5f}  {L:10.5f}")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def read_gro(path):
    with open(path) as f:
        lines = f.read().splitlines()
    n_atoms = int(lines[1].strip())
    atoms = []
    for line in lines[2:2 + n_atoms]:
        resnr = int(line[0:5])
        resname = line[5:10].strip()
        atomname = line[10:15].strip()
        atomnr = int(line[15:20])
        x = float(line[20:28])
        y = float(line[28:36])
        z = float(line[36:44])
        vx = float(line[44:52]) if len(line) >= 68 else 0.0
        vy = float(line[52:60]) if len(line) >= 68 else 0.0
        vz = float(line[60:68]) if len(line) >= 68 else 0.0
        atoms.append([resnr, resname, atomname, atomnr, x, y, z, vx, vy, vz])
    box = [float(v) for v in lines[2 + n_atoms].split()[:3]]
    return atoms, box


def unwrap_waters_and_write_gro(atoms, box, path, shift=(0.0, 0.0, 0.0), new_box=None, wrap_o=True):
    Lx, Ly, Lz = box
    out_box = box if new_box is None else new_box
    lines = ["SPC/E 4096 whole molecules", f"{len(atoms):5d}"]
    for m in range(0, len(atoms), 3):
        o, h1, h2 = atoms[m], atoms[m + 1], atoms[m + 2]
        ox, oy, oz = o[4], o[5], o[6]
        if wrap_o:
            ox = ox % Lx
            oy = oy % Ly
            oz = oz % Lz
        def unwrap(hx, hy, hz, ox0, oy0, oz0):
            dx = hx - ox0; dx -= Lx * round(dx / Lx)
            dy = hy - oy0; dy -= Ly * round(dy / Ly)
            dz = hz - oz0; dz -= Lz * round(dz / Lz)
            return ox + dx, oy + dy, oz + dz
        h1x, h1y, h1z = unwrap(h1[4], h1[5], h1[6], o[4], o[5], o[6])
        h2x, h2y, h2z = unwrap(h2[4], h2[5], h2[6], o[4], o[5], o[6])
        for a, (px, py, pz) in ((o, (ox, oy, oz)), (h1, (h1x, h1y, h1z)), (h2, (h2x, h2y, h2z))):
            lines.append(
                f"{a[0] % 100000:5d}{a[1]:<5s}{a[2]:>5s}{a[3] % 100000:5d}"
                f"{px + shift[0]:8.3f}{py + shift[1]:8.3f}{pz + shift[2]:8.3f}"
                f"{a[7]:8.4f}{a[8]:8.4f}{a[9]:8.4f}"
            )
    lines.append(f"  {out_box[0]:10.5f}  {out_box[1]:10.5f}  {out_box[2]:10.5f}")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def run_cmd(cmd, cwd=WORKDIR):
    p = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if p.returncode != 0:
        print("COMMAND FAILED:", " ".join(cmd))
        print(p.stdout[-3000:])
        sys.exit(1)
    return p.stdout


def setup_shared_systems():
    top_path = os.path.join(WORKDIR, "spce_4096.top")
    write_topology(top_path, 4096)

    bulk_gro = os.path.join(WORKDIR, "bulk_4096.gro")
    drop_gro = os.path.join(WORKDIR, "droplet_4096.gro")
    if os.path.exists(bulk_gro) and os.path.exists(drop_gro):
        print("Shared bulk_4096.gro and droplet_4096.gro already exist; reusing.")
        return top_path, bulk_gro, drop_gro

    print("Building and equilibrating bulk_4096.gro (4.967^3 nm)...")
    init_gro = os.path.join(WORKDIR, "init_bulk.gro")
    write_initial_lattice_gro(init_gro, 16, L_BULK)

    em_mdp = os.path.join(WORKDIR, "em.mdp")
    with open(em_mdp, "w") as f:
        f.write("""integrator = steep
nsteps = 500
emtol = 500.0
cutoff-scheme = Verlet
pbc = xyz
coulombtype = PME
rcoulomb = 1.0
vdwtype = Cut-off
vdw-modifier = Force-switch
rvdw-switch = 0.9
rvdw = 1.0
fourierspacing = 0.12
DispCorr = no
""")
    run_cmd([GMX, "grompp", "-f", em_mdp, "-c", init_gro, "-p", top_path, "-o", "em.tpr", "-maxwarn", "2"])
    run_cmd([GMX, "mdrun", "-s", "em.tpr", "-deffnm", "em", "-ntmpi", "1", "-ntomp", str(NTOMP), "-nb", "gpu"])

    eq_mdp = os.path.join(WORKDIR, "eq_bulk.mdp")
    with open(eq_mdp, "w") as f:
        f.write("""integrator = md
dt = 0.002
nsteps = 15000
cutoff-scheme = Verlet
pbc = xyz
coulombtype = PME
rcoulomb = 1.0
vdwtype = Cut-off
vdw-modifier = Force-switch
rvdw-switch = 0.9
rvdw = 1.0
fourierspacing = 0.12
DispCorr = no
tcoupl = V-rescale
tc-grps = System
tau-t = 0.2
ref-t = 300.0
gen-vel = yes
gen-temp = 300.0
gen-seed = 2024
nstxout = 0
nstvout = 0
nstenergy = 0
nstlog = 5000
""")
    run_cmd([GMX, "grompp", "-f", eq_mdp, "-c", "em.gro", "-p", top_path, "-o", "eq_bulk.tpr", "-maxwarn", "2"])
    run_cmd([GMX, "mdrun", "-s", "eq_bulk.tpr", "-deffnm", "eq_bulk", "-ntmpi", "1", "-ntomp", str(NTOMP),
             "-nb", "gpu", "-pme", "gpu", "-update", "gpu"])
    atoms_b, box_b = read_gro(os.path.join(WORKDIR, "eq_bulk.gro"))
    unwrap_waters_and_write_gro(atoms_b, box_b, bulk_gro, shift=(0.0, 0.0, 0.0), new_box=[L_BULK]*3, wrap_o=True)

    print("Building and equilibrating droplet_4096.gro (10.0^3 nm)...")
    drop_init = os.path.join(WORKDIR, "init_droplet.gro")
    shift = 0.5 * (L_DROPLET - L_BULK)
    unwrap_waters_and_write_gro(atoms_b, box_b, drop_init, shift=(shift, shift, shift), new_box=[L_DROPLET]*3, wrap_o=True)

    eq_drop_mdp = os.path.join(WORKDIR, "eq_drop.mdp")
    with open(eq_drop_mdp, "w") as f:
        f.write("""integrator = md
dt = 0.002
nsteps = 25000
cutoff-scheme = Verlet
pbc = xyz
coulombtype = PME
rcoulomb = 1.0
vdwtype = Cut-off
vdw-modifier = Force-switch
rvdw-switch = 0.9
rvdw = 1.0
fourierspacing = 0.12
DispCorr = no
tcoupl = V-rescale
tc-grps = System
tau-t = 0.2
ref-t = 300.0
gen-vel = no
comm-mode = Linear
nstcomm = 100
nstxout = 0
nstvout = 0
nstenergy = 0
nstlog = 5000
""")
    run_cmd([GMX, "grompp", "-f", eq_drop_mdp, "-c", drop_init, "-p", top_path, "-o", "eq_drop.tpr", "-maxwarn", "2"])
    run_cmd([GMX, "mdrun", "-s", "eq_drop.tpr", "-deffnm", "eq_drop", "-ntmpi", "1", "-ntomp", str(NTOMP),
             "-nb", "gpu", "-pme", "gpu", "-update", "gpu"])
    atoms_d, box_d = read_gro(os.path.join(WORKDIR, "eq_drop.gro"))
    unwrap_waters_and_write_gro(atoms_d, box_d, drop_gro, shift=(0.0, 0.0, 0.0), new_box=[L_DROPLET]*3, wrap_o=True)
    print("Shared systems ready:", bulk_gro, drop_gro)
    return top_path, bulk_gro, drop_gro


def parse_gmx_log(log_path):
    ns_day = None
    hr_ns = None
    mesh = "unknown"
    pme_loc = "unknown"
    with open(log_path) as f:
        text = f.read()
    m = re.search(r"Performance:\s+([0-9.]+)\s+([0-9.]+)", text)
    if m:
        ns_day = float(m.group(1))
        hr_ns = float(m.group(2))
    m_grid = re.search(r"fourier grid\s*=\s*(\d+)\s*x\s*(\d+)\s*x\s*(\d+)", text)
    if not m_grid:
        m_grid = re.search(r"Using a Gaussian width.*?grid:\s*(\d+)\s*x\s*(\d+)\s*x\s*(\d+)", text, re.S)
    if not m_grid:
        m_grid = re.search(r"Calculating fourier grid dimensions for X Y Z\s+Using a fourier grid of (\d+)x(\d+)x(\d+)", text)
    if m_grid:
        mesh = f"{m_grid.group(1)}x{m_grid.group(2)}x{m_grid.group(3)}"
    if "PME: on GPU" in text or "PP-PME" in text and "PME on GPU" in text:
        pme_loc = "GPU"
    elif "PME: on CPU" in text or "PME GPU does not support" in text or "running PME on CPU" in text:
        pme_loc = "CPU"
    else:
        m_task = re.search(r"On host.*?(?:PME.*?)(GPU|CPU)", text)
        if m_task:
            pme_loc = m_task.group(1)
    return ns_day, hr_ns, mesh, pme_loc


def bench_gmx_case(system_name, gro_path, top_path, mode, rc, fs, nsteps):
    tag = f"gmx_{system_name}_{mode}_rc{rc:.2f}"
    mdp_path = os.path.join(WORKDIR, f"{tag}.mdp")
    if mode == "fswitch":
        vdw_block = f"""vdwtype = Cut-off
vdw-modifier = Force-switch
rvdw-switch = {rc - 0.1:.4f}
rvdw = {rc:.4f}
fourierspacing = 0.12"""
        mdrun_extra = ["-nb", "gpu", "-pme", "gpu", "-update", "gpu"]
    else:
        vdw_block = f"""vdwtype = PME
lj-pme-comb-rule = Geometric
rvdw = {rc:.4f}
fourierspacing = {fs:.4f}
ewald-rtol-lj = 0.01"""
        # GROMACS 2026.2 does not support GPU LJPME; -pme auto runs NB on GPU & PME on CPU
        mdrun_extra = ["-nb", "gpu", "-pme", "auto"]

    mdp = f"""integrator = md
dt = 0.002
nsteps = {nsteps}
cutoff-scheme = Verlet
pbc = xyz
coulombtype = PME
rcoulomb = {rc:.4f}
ewald-rtol = 1e-5
pme-order = 4
{vdw_block}
DispCorr = no
tcoupl = V-rescale
tc-grps = System
tau-t = 0.2
ref-t = 300.0
gen-vel = no
nstxout = 0
nstvout = 0
nstfout = 0
nstxout-compressed = 0
nstenergy = 0
nstlog = 0
nstcalcenergy = 100
"""
    with open(mdp_path, "w") as f:
        f.write(mdp)

    tpr = os.path.join(WORKDIR, f"{tag}.tpr")
    grompp_out = run_cmd([GMX, "grompp", "-f", mdp_path, "-c", gro_path, "-p", top_path, "-o", tpr, "-maxwarn", "2"])
    # Parse grid from grompp stdout
    m_grid = re.search(r"Using a fourier grid of (\d+)x(\d+)x(\d+)", grompp_out)
    mesh_grompp = f"{m_grid.group(1)}x{m_grid.group(2)}x{m_grid.group(3)}" if m_grid else "unknown"

    run_cmd([GMX, "mdrun", "-s", tpr, "-deffnm", tag, "-ntmpi", "1", "-ntomp", str(NTOMP),
             "-pin", "on", "-notunepme", "-resethway", "-noconfout", "-nsteps", str(nsteps)] + mdrun_extra)
    log_path = os.path.join(WORKDIR, f"{tag}.log")
    ns_day, hr_ns, mesh_log, pme_loc = parse_gmx_log(log_path)
    mesh = mesh_grompp if mesh_grompp != "unknown" else mesh_log
    if pme_loc == "unknown":
        pme_loc = "GPU" if mode == "fswitch" else "CPU"
    steps_s = ns_day / (0.002 * 86.4) if ns_day else 0.0
    print(f"GMX2026.2 {system_name:<12s} {mode:<12s} rc={rc:.2f} | {steps_s:8.1f} steps/s | {ns_day:7.2f} ns/d | {hr_ns:7.4f} h/ns | mesh={mesh} ({pme_loc})")
    sys.stdout.flush()
    return {
        "engine": "gromacs_2026.2_gpu",
        "system": system_name,
        "mode": mode,
        "rc_nm": f"{rc:.2f}",
        "fs_nm": f"{fs:.2f}",
        "mesh": mesh,
        "pme_device": pme_loc,
        "nsteps": nsteps,
        "steps_per_s": f"{steps_s:.2f}",
        "ns_per_day": f"{ns_day:.4f}",
        "hour_per_ns": f"{hr_ns:.6f}",
    }


def main():
    top_path, bulk_gro, drop_gro = setup_shared_systems()
    rows = []
    for sys_name, gro_path in (("bulk_4096", bulk_gro), ("droplet_4096", drop_gro)):
        for mode, fs in (("fswitch", 0.12), ("ljpme_fs012", 0.12), ("ljpme_fs006", 0.06)):
            for rc in CUTOFFS:
                if mode == "fswitch":
                    nsteps = 20000
                elif mode == "ljpme_fs012":
                    nsteps = 10000 if sys_name == "bulk_4096" else 4000
                else:
                    nsteps = 4000 if sys_name == "bulk_4096" else 800
                rows.append(bench_gmx_case(sys_name, gro_path, top_path, mode, rc, fs, nsteps))

    with open(OUTCSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} rows to {OUTCSV}")


if __name__ == "__main__":
    main()
