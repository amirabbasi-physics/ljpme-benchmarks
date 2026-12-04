#!/usr/bin/env python3
"""
Panel C (Carlson et al. JPCL 2024 SI Fig. S5c & Table S6):
1. Build and equilibrate a shared 2,673-water SPC/E planar liquid-vapor slab in
   4.50 x 4.50 x 16.00 nm (same slab thickness ~3.96 nm & Lz = 16.0 nm as Carlson
   et al. Table S4a/c's 2,165 waters in 4.05 x 4.05 x 16.0 nm, with Lx = 4.50 nm
   so rc = 2.0 nm + skin = 0.15 nm fits cleanly across all engines).
2. Measure gamma_lv = (Lz / 2) * <Pzz - (Pxx + Pyy)/2> with 10-block SEM in
   GROMACS 2026.2 GPU for:
   - Finite cutoffs: rc=0.90 nm (Potential-shift-Verlet), rc=1.00, 1.50, 2.00 nm (Force-switch)
   - LJPME exact Fig. S5c setting: rc=1.00 nm, fs=0.10 nm, ewald-rtol-lj=0.001
   - LJPME relaxed setting:        rc=1.00 nm, fs=0.12 nm, ewald-rtol-lj=0.01
"""
import csv
import math
import os
import re
import statistics
import subprocess
import sys

GMX = os.environ.get("GMX_BIN", "gmx")
WORKDIR = os.environ.get("PD_S6_PANEL_C_DIR", "/tmp/pd-s6/panel_c")
OUTCSV = os.path.join(WORKDIR, "panel_c_gromacs.csv")
os.makedirs(WORKDIR, exist_ok=True)

SIGMA_O = 0.316557
EPS_O   = 0.650194
Q_O     = -0.8476
Q_H     =  0.4238
M_O     = 15.9994
M_H     =  1.0080
D_OH    = 0.1
D_HH    = 0.1632993161855452

LX, LY, LZ = 4.50, 4.50, 16.00
NX, NY, NZ = 15, 15, 12   # 2,700 SPC/E waters -> 4.00 nm liquid slab + 12.0 nm vapor gap!
N_MOL = NX * NY * NZ
NTOMP = int(os.environ.get("GMX_NTOMP", "10"))


def write_topology(path):
    text = f"""[ defaults ]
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
SPC/E {N_MOL} water slab

[ molecules ]
SOL  {N_MOL}
"""
    with open(path, "w") as f:
        f.write(text)


def write_init_slab_gro(path):
    n_atoms = 3 * N_MOL
    slab_z = 4.20
    dx, dy, dz = LX / NX, LY / NY, slab_z / NZ
    z_start = 0.5 * (LZ - slab_z)
    th = 2.0 * math.asin(D_HH / (2.0 * D_OH))
    h1_dx, h1_dz = D_OH, 0.0
    h2_dx, h2_dz = D_OH * math.cos(th), D_OH * math.sin(th)
    lines = [f"SPC/E {N_MOL} initial slab", f"{n_atoms:5d}"]
    atom_id = 0
    mol_id = 0
    for ix in range(NX):
        for iy in range(NY):
            for iz in range(NZ):
                mol_id += 1
                ox = (ix + 0.5) * dx
                oy = (iy + 0.5) * dy
                oz = z_start + (iz + 0.5) * dz
                s = 1.0 if ((ix + iy + iz) % 2 == 0) else -1.0
                for name, ddx, ddy, ddz in (
                    ("OW", 0.0, 0.0, 0.0),
                    ("HW1", s * h1_dx, 0.0, s * h1_dz),
                    ("HW2", s * h2_dx, 0.0, s * h2_dz),
                ):
                    atom_id += 1
                    lines.append(
                        f"{mol_id % 100000:5d}{'SOL':<5s}{name:>5s}{atom_id % 100000:5d}"
                        f"{ox + ddx:8.3f}{oy + ddy:8.3f}{oz + ddz:8.3f}"
                    )
    lines.append(f"  {LX:10.5f}  {LY:10.5f}  {LZ:10.5f}")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def read_gro(path):
    with open(path) as f:
        lines = f.read().splitlines()
    n_atoms = int(lines[1].strip())
    atoms = []
    for line in lines[2:2 + n_atoms]:
        atoms.append([
            int(line[0:5]), line[5:10].strip(), line[10:15].strip(), int(line[15:20]),
            float(line[20:28]), float(line[28:36]), float(line[36:44]),
            float(line[44:52]) if len(line) >= 68 else 0.0,
            float(line[52:60]) if len(line) >= 68 else 0.0,
            float(line[60:68]) if len(line) >= 68 else 0.0,
        ])
    box = [float(v) for v in lines[2 + n_atoms].split()[:3]]
    return atoms, box


def unwrap_and_center_slab_gro(in_gro, out_gro):
    atoms, box = read_gro(in_gro)
    Lx, Ly, Lz = box
    # Circular z-COM of oxygens so slab sits cleanly at Lz/2
    twopi_L = 2.0 * math.pi / Lz
    s = sum(math.sin(atoms[m][6] * twopi_L) for m in range(0, len(atoms), 3))
    c = sum(math.cos(atoms[m][6] * twopi_L) for m in range(0, len(atoms), 3))
    z_com = math.atan2(s, c) / twopi_L
    z_shift = 0.5 * Lz - z_com

    lines = [f"SPC/E {len(atoms)//3} equilibrated centered slab", f"{len(atoms):5d}"]
    for m in range(0, len(atoms), 3):
        o, h1, h2 = atoms[m], atoms[m + 1], atoms[m + 2]
        ox = o[4] % Lx
        oy = o[5] % Ly
        oz = (o[6] + z_shift) % Lz
        def unwrap(hx, hy, hz):
            dx = hx - o[4]; dx -= Lx * round(dx / Lx)
            dy = hy - o[5]; dy -= Ly * round(dy / Ly)
            dz = hz - o[6]; dz -= Lz * round(dz / Lz)
            return ox + dx, oy + dy, oz + dz
        h1x, h1y, h1z = unwrap(h1[4], h1[5], h1[6])
        h2x, h2y, h2z = unwrap(h2[4], h2[5], h2[6])
        for a, (px, py, pz) in ((o, (ox, oy, oz)), (h1, (h1x, h1y, h1z)), (h2, (h2x, h2y, h2z))):
            lines.append(
                f"{a[0] % 100000:5d}{a[1]:<5s}{a[2]:>5s}{a[3] % 100000:5d}"
                f"{px:8.3f}{py:8.3f}{pz:8.3f}{a[7]:8.4f}{a[8]:8.4f}{a[9]:8.4f}"
            )
    lines.append(f"  {Lx:10.5f}  {Ly:10.5f}  {Lz:10.5f}")
    with open(out_gro, "w") as f:
        f.write("\n".join(lines) + "\n")


def run_cmd(cmd, stdin_text=None):
    p = subprocess.run(cmd, cwd=WORKDIR, input=stdin_text, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if p.returncode != 0:
        print("COMMAND FAILED:", " ".join(cmd))
        print(p.stdout[-3000:])
        sys.exit(1)
    return p.stdout


def setup_shared_slab():
    top_path = os.path.join(WORKDIR, "spce_slab.top")
    write_topology(top_path)
    slab_gro = os.path.join(WORKDIR, "slab_2700.gro")
    if os.path.exists(slab_gro):
        print("Reusing existing", slab_gro)
        return top_path, slab_gro

    print(f"Building and equilibrating shared {N_MOL}-water SPC/E slab ({LX}x{LY}x{LZ} nm)...")
    init_gro = os.path.join(WORKDIR, "init_slab.gro")
    write_init_slab_gro(init_gro)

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

    eq_mdp = os.path.join(WORKDIR, "eq_slab.mdp")
    with open(eq_mdp, "w") as f:
        f.write("""integrator = md
dt = 0.002
nsteps = 100000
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
comm-mode = Linear
nstcomm = 100
nstxout = 0
nstvout = 0
nstenergy = 0
nstlog = 10000
""")
    run_cmd([GMX, "grompp", "-f", eq_mdp, "-c", "em.gro", "-p", top_path, "-o", "eq_slab.tpr", "-maxwarn", "2"])
    run_cmd([GMX, "mdrun", "-s", "eq_slab.tpr", "-deffnm", "eq_slab", "-ntmpi", "1", "-ntomp", str(NTOMP),
             "-nb", "gpu", "-pme", "gpu", "-update", "gpu"])
    unwrap_and_center_slab_gro(os.path.join(WORKDIR, "eq_slab.gro"), slab_gro)
    print("Shared slab ready:", slab_gro)
    return top_path, slab_gro


def parse_xvg(path):
    # Returns list of (time_ps, val) skipping comments
    vals = []
    with open(path) as f:
        for line in f:
            s = line.strip()
            if not s or s[0] in ("#", "@"):
                continue
            toks = s.split()
            vals.append((float(toks[0]), [float(x) for x in toks[1:]]))
    return vals


def block_mean_sem(xs, nblocks=10):
    n = len(xs)
    bsz = n // nblocks
    means = [statistics.mean(xs[b * bsz:(b + 1) * bsz]) for b in range(nblocks)]
    mean = statistics.mean(means)
    sem = statistics.stdev(means) / math.sqrt(nblocks) if nblocks > 1 else 0.0
    return mean, sem


def run_gmx_gamma(tag, slab_gro, top_path, mode, rc, fs=0.12, rtol_lj=0.01, eq_ps=100.0, prod_ps=3000.0):
    nsteps = int(round((eq_ps + prod_ps) / 0.002))
    if mode == "pshift":
        vdw_block = f"""vdwtype = Cut-off
vdw-modifier = Potential-shift-Verlet
rvdw = {rc:.4f}
fourierspacing = 0.12"""
        mdrun_extra = ["-nb", "gpu", "-pme", "gpu", "-update", "gpu"]
    elif mode == "fswitch":
        vdw_block = f"""vdwtype = Cut-off
vdw-modifier = Force-switch
rvdw-switch = {rc - 0.1:.4f}
rvdw = {rc:.4f}
fourierspacing = 0.12"""
        mdrun_extra = ["-nb", "gpu", "-pme", "gpu", "-update", "gpu"]
    elif mode == "ljpme":
        vdw_block = f"""vdwtype = PME
lj-pme-comb-rule = Geometric
rvdw = {rc:.4f}
fourierspacing = {fs:.4f}
ewald-rtol-lj = {rtol_lj:g}"""
        mdrun_extra = ["-nb", "gpu", "-pme", "auto"]
    else:
        raise ValueError(mode)

    mdp_path = os.path.join(WORKDIR, f"{tag}.mdp")
    with open(mdp_path, "w") as f:
        f.write(f"""integrator = md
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
comm-mode = Linear
nstcomm = 100
nstxout = 0
nstvout = 0
nstfout = 0
nstxout-compressed = 0
nstcalcenergy = 50
nstenergy = 50
nstlog = 50000
""")
    tpr = os.path.join(WORKDIR, f"{tag}.tpr")
    grompp_out = run_cmd([GMX, "grompp", "-f", mdp_path, "-c", slab_gro, "-p", top_path, "-o", tpr, "-maxwarn", "2"])
    m_grid = re.search(r"Using a fourier grid of (\d+)x(\d+)x(\d+)", grompp_out)
    mesh = f"{m_grid.group(1)}x{m_grid.group(2)}x{m_grid.group(3)}" if m_grid else "unknown"

    run_cmd([GMX, "mdrun", "-s", tpr, "-deffnm", tag, "-ntmpi", "1", "-ntomp", str(NTOMP),
             "-pin", "on", "-notunepme", "-noconfout"] + mdrun_extra)

    # Extract Pressure tensor & #Surf*SurfTen & Temperature via gmx energy
    # In GROMACS, #Surf*SurfTen is in bar*nm = 0.1 mN/m for 2 interfaces -> gamma_lv [mN/m] = (#Surf*SurfTen) * 0.1 / 2 = 0.05 * (#Surf*SurfTen)
    # Cross-check with (Lz/2) * (Pres-ZZ - 0.5*(Pres-XX + Pres-YY)) * 0.1 [bar*nm -> mN/m]
    xvg = os.path.join(WORKDIR, f"{tag}_energy.xvg")
    run_cmd([GMX, "energy", "-f", f"{tag}.edr", "-o", xvg, "-b", f"{eq_ps:.1f}"],
            stdin_text="Temperature\nPres-XX\nPres-YY\nPres-ZZ\n#Surf*SurfTen\n0\n")
    data = parse_xvg(xvg)
    temps = [v[0] for _, v in data]
    gammas_p = [0.5 * LZ * (v[3] - 0.5 * (v[1] + v[2])) * 0.1 for _, v in data]
    gammas_s = [0.05 * v[4] for _, v in data]
    max_diff = max(abs(a - b) for a, b in zip(gammas_p, gammas_s))

    g_mean, g_sem = block_mean_sem(gammas_p, nblocks=10)
    t_mean = statistics.mean(temps)

    # Parse performance from log
    with open(os.path.join(WORKDIR, f"{tag}.log")) as f:
        log_txt = f.read()
    m_perf = re.search(r"Performance:\s+([0-9.]+)\s+([0-9.]+)", log_txt)
    ns_day = float(m_perf.group(1)) if m_perf else 0.0

    rc_inv2 = 0.0 if mode == "ljpme" else 1.0 / (rc * rc)
    print(f"GMX2026.2 {tag:<28s} | gamma = {g_mean:6.2f} ± {g_sem:4.2f} mN/m | T = {t_mean:6.2f} K | {ns_day:6.1f} ns/d | mesh={mesh} | chk={max_diff:.1e}")
    sys.stdout.flush()
    return {
        "engine": "gromacs_2026.2_gpu",
        "case": tag,
        "mode": mode,
        "rc_nm": f"{rc:.2f}",
        "rc_inv2": f"{rc_inv2:.6f}",
        "fs_nm": f"{fs:.2f}",
        "rtol_lj": f"{rtol_lj:g}",
        "mesh": mesh,
        "prod_ns": f"{prod_ps / 1000.0:.2f}",
        "n_samples": len(gammas_p),
        "gamma_mNm": f"{g_mean:.4f}",
        "gamma_sem_mNm": f"{g_sem:.4f}",
        "T_K": f"{t_mean:.3f}",
        "ns_per_day": f"{ns_day:.2f}",
    }


def main():
    top_path, slab_gro = setup_shared_slab()
    cases = [
        ("gmx_pshift_rc0.90",           "pshift",  0.90, 0.12, 0.0,   100.0, 3000.0),
        ("gmx_fswitch_rc1.00",          "fswitch", 1.00, 0.12, 0.0,   100.0, 3000.0),
        ("gmx_fswitch_rc1.50",          "fswitch", 1.50, 0.12, 0.0,   100.0, 3000.0),
        ("gmx_fswitch_rc2.00",          "fswitch", 2.00, 0.12, 0.0,   100.0, 3000.0),
        # Exact Fig. S5c LJPME setting (CPU PME fallback -> 1.0 ns)
        ("gmx_ljpme_fs0.10_rt1e-3_rc1", "ljpme",   1.00, 0.10, 0.001, 100.0, 1000.0),
        ("gmx_ljpme_fs0.12_rt1e-2_rc1", "ljpme",   1.00, 0.12, 0.01,  100.0, 1000.0),
    ]
    rows = []
    for args in cases:
        rows.append(run_gmx_gamma(args[0], slab_gro, top_path, *args[1:]))
        with open(OUTCSV, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    print(f"Wrote {len(rows)} rows to {OUTCSV}")


if __name__ == "__main__":
    main()
