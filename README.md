# Long-Range Lennard-Jones Dispersion Benchmarks (Carlson *et al.* JPCL 2024, SI Section S6)

[![Benchmark Report PDF](https://img.shields.io/badge/3--Package%20Report-3--Page%20PDF-0B3C5D)](report/report.pdf)
[![Settings Guide PDF](https://img.shields.io/badge/Settings%20Guide-2--Page%20PDF-0072B2)](report/dispersion_settings_guide.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Reproducibility scripts, raw CSV outputs, plotting code, vector figures, and two companion PDF reports comparing long-range $1/r^6$ dispersion solvers on GPU:

- **[`report/report.pdf`](report/report.pdf) (3 pages):** Parameter-matched evaluation of long-range $1/r^6$ dispersion accuracy, NVT throughput (`steps/s`), and liquid–vapor surface tension across **ParticleDynamics v1.2.0**, **OpenMM 8.4 + NVIDIA cuPotential 0.3.5**, and **GROMACS 2026.2 GPU**.
- **[`report/dispersion_settings_guide.pdf`](report/dispersion_settings_guide.pdf) (2 pages):** Parameter sweep of **ParticleDynamics v1.2.0 `DispersionESP`** across 5 cutoffs ($0.70\text{–}1.50\text{ nm}$) and 8 tolerances ($10^{-3}\text{–}10^{-6}$, window orders $P = 5\text{–}8$) with phase-invariant relative force-error horizons $R_{\mathrm{acc}}(1\%, 5\%)$, universal $(r/r_c)^7$ scaling, `Float32`/`Float64` parity, and a recommended settings table across bulk water, planar slabs, and vacuum droplets.

Software builds evaluated on a single **NVIDIA GeForce RTX 3090 (24 GiB, CUDA 13.0)** + **Intel Core i9-10900 (10 cores / 20 threads)**:

1. **ParticleDynamics v1.2.0** (Julia 1.13.4, `CUDA.jl` 6.5.1, `LLVM.jl` 10.8.2; FP32 + deterministic `:fixed64` force accumulation, `:df64` SETTLE, single-tile fused GPU dual-mesh `DispersionESP` with $B_2 * g$ windows & fewest-PSWF radial split, plus `DispersionPME`)
2. **OpenMM 8.4 + NVIDIA cuPotential 0.3.5** (`CUDA` mixed precision, `Prolate` and `PME` GPU LJPME kernels at fixed `ewaldErrorTolerance = 5e-4`)
3. **GROMACS 2026.2 GPU** (`-nb gpu -pme gpu -update gpu -notunepme` for force-switch; `-nb gpu -pme auto` → 10-thread CPU PME fallback for LJPME)

All tests reproduce **Panels A, B, and C** of Carlson, Schullian, Becker, and Netz, *"Modeling Water Interactions with Graphene and Graphite via Force Fields Consistent with Experimental Contact Angles"*, *J. Phys. Chem. Lett.* **2024**, *15* (24), 6325–6333 (SI Section S6, Fig. S5 & Table S6; [doi:10.1021/acs.jpclett.4c01143](https://doi.org/10.1021/acs.jpclett.4c01143)). All throughput numbers are reported in **`steps/s`** at $\Delta t = 2\text{ fs}$.

---

## Key Results Summary

### Fairness & Parameter-Matching Protocol
Because each package exposes different reciprocal-space controls, every reported speedup is stratified into four accuracy regimes (full protocol in Table 1 of [`report/report.pdf`](report/report.pdf)):

- **Stratum I — Iso-Grid vs. GROMACS LJPME (`P = 4`):** ParticleDynamics `DispersionPME` matches the exact GROMACS grids (`42³`/`84³`/`168³`), order `P = 4`, `ewald-rtol-lj = 0.01`, and `CSVR` ($\tau_T = 0.2\text{ ps}$) thermostat matching GROMACS `V-rescale`. Force errors agree to 4 significant digits, isolating pure GPU dual-mesh vs. CPU-PME speed.
- **Stratum II — Iso-Tolerance vs. OpenMM + cuPotential (`tol = 5e-4`):** `cuPotential 0.3.5` fixes `ewaldErrorTolerance = 5e-4` under `LangevinMiddle` ($\gamma = 1\text{ ps}^{-1}$). ParticleDynamics `DispersionESP` is matched at `tol = 5e-4` (`P = 5`, `40³`/`80³`) with `BAOABFast` ($\gamma = 1\text{ ps}^{-1}$).
- **Stratum III — Default & Zero-Artifact `DispersionESP` Tiers:** ParticleDynamics default `tol = 1e-4` (`P = 6`, `30³`/`60³`) and `tol = 1e-5` (`P = 7`, `36³`/`70³`) measure spectral elimination of long-range force oscillations on GPU. Promoting from `P = 5` to `P = 6` reduces the mesh volume by `2.37×`, making default `tol = 1e-4` both faster and `4.91×` more accurate than `tol = 5e-4`.
- **Stratum IV — Matched Force-Switch Baselines & Thermostat Control:** ParticleDynamics is timed against both GROMACS `fswitch` (iso-grid `PME fs=0.12`, `CSVR`) and `cuPotential` `prolate_fswitch` (`ESP tol=5e-4`, `BAOABFast`). At $r_c = 1.0\text{ nm}$, `CSVR` and `BAOABFast` agree within `0.60–2.24%` across all six bulk and droplet configurations (median `0.62%` across all 36 cutoff pairs).

### Unified Accuracy–Throughput Matrix ($r_c = 1.0\text{ nm}$, plus Bulk $r_c = 1.5\text{ nm}$)

| Engine & Mode | Stratum | Panel A $\max\lvert\Delta F\rvert$ ($d\ge 1.5\text{ nm}$) | Panel A RMSE | $N_{\mathrm{neg}}$ ($d > 1.0\text{ nm}$) | Bulk $r_c=1.0$ (steps/s) | Bulk $r_c=1.5$ (steps/s) | Droplet $r_c=1.0$ (steps/s) | Accuracy-Conditioned Comparison |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| GROMACS 2026.2 GPU `fswitch` | Trunc. ref. | — | — | — | **10,622** | **6,451** | 8,648 | Full-GPU truncated baseline (no long-range LJ) |
| OpenMM + cuPotential `prolate_fswitch` | Trunc. ref. | — | — | — | 9,086 | 2,777 | *crash* | Fails bulk $r_c \ge 1.75\text{ nm}$ & all droplets |
| ParticleDynamics `fswitch_pme_fs0.12` (CSVR) | Iso-GMX | — | — | — | 8,476 | 5,093 | 8,003 | 79.8% (bulk) / 92.5% (droplet) of GMX `fswitch` |
| ParticleDynamics `fswitch_tol5e-4` (BAOAB) | Iso-cuPo | — | — | — | 9,177 | 5,567 | **10,410** | 1.01× (1.0) / 2.00× (1.5) vs. cuPo; 1.20× GMX drop |
| GROMACS 2026.2 LJPME `fs=0.12` (CPU PME) | Iso-Grid | 5.44e-3 | 3.90e-3 | 129 | 2,266 | 1,890 | 300 | Coarse $P=4$ LJPME (`84×84×168` Panel A) |
| GROMACS 2026.2 LJPME `fs=0.06` (CPU PME) | Iso-Grid | 5.68e-4 | 4.07e-4 | 94 | 284 | 298 | 19.6 | Fine $P=4$ LJPME (`168×168×336`); CPU-bound |
| OpenMM + cuPotential `prolate_ljpme5e4` | Iso-Tol | 5.45e-3 | 3.07e-3 | 120 | 8,238 | 2,518 | *crash* | Fixed `tol=5e-4`; matches GMX `0.12` error |
| OpenMM + cuPotential `pme_ljpme5e4` | Iso-Tol | 9.43e-4 | 5.44e-4 | 101 | 7,149 | 2,460 | *crash* | 5.8× tighter than cuPo Prolate at same tol |
| ParticleDynamics `DispersionPME fs=0.12` | Iso-Grid | 5.44e-3 | 3.90e-3 | 129 | 8,064 | 5,149 | 6,471 | **3.56×** (bulk) / **21.6×** (drop) vs. GMX at 1.0× error |
| ParticleDynamics `DispersionPME fs=0.06` | Iso-Grid | 5.68e-4 | 4.07e-4 | 94 | 6,009 | 4,084 | 1,485 | **21.1×** (bulk) / **75.9×** (drop) vs. GMX at 1.0× error |
| **ParticleDynamics `DispersionESP tol=5e-4` ($P=5$)** | **Iso-Tol** | **2.74e-5** | **1.11e-5** | **32** | **7,506** | **5,506** | **6,745** | **198×** less err vs. cuPo Prol; **2.19×** faster at $r_c=1.5$ |
| **ParticleDynamics `DispersionESP tol=1e-4` ($P=6$)** | **Default** | **5.60e-6** | **2.23e-6** | **2** | **8,384** | **5,317** | **6,878** | **1.02×** cuPo (**973×** less err); **29.5×**/**351×** GMX `0.06` |
| **ParticleDynamics `DispersionESP tol=1e-5` ($P=7$)** | **Zero-Art.** | **1.44e-6** | **4.93e-7** | **0** | **4,947** | **4,853** | **5,423** | **3,775×** less err; **17.4×** (bulk) / **277×** (drop) vs. GMX `0.06` |

*(Panel A units: $\text{kJ/(mol}\cdot\text{nm)}$; GROMACS `fs=0.12, rtol=0.001` gives $\max\lvert\Delta F\rvert = 2.50\times 10^{-2}$, RMSE $1.79\times 10^{-2}$, $N_{\mathrm{neg}} = 142$.)*

### Panel C — Pure SPC/E Water Surface Tension (2,700 waters, $4.50 \times 4.50 \times 16.00\text{ nm}$, 300 K)

- **Finite-cutoff $r_c^{-2}\to 0$ weighted linear fits (force-switch):** ParticleDynamics $\gamma_\infty = 61.15 \pm 0.84\text{ mN/m}$ (`61.36 ± 0.69 mN/m` including potential-shift $0.90\text{ nm}$), GROMACS $\gamma_\infty = 62.11 \pm 0.85\text{ mN/m}$. Both agree within $0.9\sigma$ of Carlson *et al.* Table S6 ($\gamma_\infty = 61.88\text{ mN/m}$).
- **Direct lattice dispersion ($r_c^{-2} = 0$):**
  - GROMACS 2026.2 LJPME (exact Fig. S5c: `fs=0.10, rtol=1e-3, rc=1.0`): `60.66 ± 0.66 mN/m` at `554 steps/s`
  - GROMACS 2026.2 LJPME (`fs=0.12, rtol=1e-2, rc=1.0`): `61.21 ± 0.99 mN/m` at `806 steps/s`
  - OpenMM 8.4 + cuPotential 0.3.5: **crashes** (`CUDA __trap()` inside `cupo_cell_list_execute`)
  - ParticleDynamics `DispersionPME` (exact Fig. S5c `45×45×160, rtol=1e-3, rc=1.0`): `61.88 ± 0.37 mN/m` at **`7,047 steps/s`** (**12.7×** faster than GROMACS Fig. S5c)
  - ParticleDynamics `DispersionESP tol=1e-4, rc=1.0`: `62.12 ± 0.81 mN/m` at **`6,997 steps/s`** (**12.6×** faster)
  - ParticleDynamics `DispersionESP tol=5e-4, rc=1.0`: `61.72 ± 0.32 mN/m` at **`7,459 steps/s`** (**13.5×** faster)
  - ParticleDynamics `DispersionESP tol=5e-4, rc=0.7`: `60.91 ± 0.45 mN/m` at **`7,328 steps/s`** (**13.2×** faster)

---

## Figures

| Panel A — Two-Argon LJ Forces | Panel B — Bulk & Droplet Step Rate |
| :---: | :---: |
| ![Panel A](figures/s6_fig1_panel_a_argon_forces.png) | ![Panel B](figures/s6_fig2_panel_b_walltime.png) |

| Joint Speed–Accuracy Pareto Frontier | Panel C — SPC/E Surface Tension |
| :---: | :---: |
| ![Pareto Frontier](figures/s6_fig4_speed_accuracy_pareto.png) | ![Panel C](figures/s6_fig3_panel_c_surface_tension.png) |

---

## ParticleDynamics `DispersionESP` Settings Guide ([`report/dispersion_settings_guide.pdf`](report/dispersion_settings_guide.pdf))

Using a phase-invariant worst-case two-particle relative force error $\varepsilon_{\mathrm{rel}}(R_{\max})$ (8 sub-grid shifts against the exact `Float64` periodic $1/r^6$ lattice sum), the $5\%$-accurate horizon collapses across cutoffs onto $R_{\mathrm{acc}}(5\%)/r_c \approx 1.67$ (`tol=1e-3`, $P=5$), $2.36$ (`tol=1e-4`, $P=6$ default), $2.91$ (`tol=1e-5`, $P=7$), and $3.36$ (`tol=3e-6`, $P=8$), with production `Float32` (`:fixed64`) matching `Float64` identically through $P=7$.

| Relative Force Error & Universal Scaling | GPU Throughput vs. 5%-Accurate Horizon |
| :---: | :---: |
| ![Error and Scaling](figures/guide_fig1_error_and_scaling.png) | ![Pareto Throughput](figures/guide_fig2_pareto_throughput.png) |

| Target Accurate Distance $R_{\mathrm{acc}}(5\%)$ | Recommended Setting (`DispersionESP`) | $P$ | $R_{\mathrm{acc}}(1\%)$ / $R_{\mathrm{acc}}(5\%)$ / $R_{\mathrm{att}}$ | $\varepsilon_{\mathrm{rel}}(2.5\text{ nm})$ | Bulk / Slab / Droplet (steps/s) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Thermodynamics only | `(real_cutoff=0.70, tolerance=1e-3)` | 5 | `0.76 / 1.12 / 2.14 nm` | `1,212%` | `10,168 / 10,690 / 8,171` |
| $\ge 1.9\text{ nm}$ (fast slab) | `(real_cutoff=0.85, tolerance=1e-4)` | 6 | `1.40 / 1.98 / 3.36 nm` | `19.1%` | `9,073 / 9,002 / 6,387` |
| $\ge 2.4\text{ nm}$ (default) | `(real_cutoff=1.00, tolerance=1e-4)` | 6 | `1.64 / 2.46 / 3.94 nm` | `5.44%` | `8,238 / 8,074 / 6,608` |
| **$\ge 2.7\text{ nm}$ (sweet spot)** | **`(real_cutoff=1.20, tolerance=1e-4)`** | **6** | **`1.96 / 2.78 / >=4.0 nm`** | **`3.77%`** | **`7,020 / 8,503 / 5,949`** |
| $\ge 3.0\text{ nm}$ (compact $r_c$) | `(real_cutoff=1.00, tolerance=1e-5)` | 7 | `2.40 / 3.02 / >=4.0 nm` | `1.74%` | `4,763 / 7,242 / 5,266` |
| $\ge 3.4\text{ nm}$ (thick films) | `(real_cutoff=1.50, tolerance=1e-4)` | 6 | `2.44 / 3.44 / >=4.0 nm` | `1.29%` | `5,232 / 6,477 / 6,390` |
| $\ge 4.0\text{ nm}$ (reference) | `(real_cutoff=1.20, tolerance=3e-6)` | 8 | `3.36 / >=4.0 / >=4.0 nm` | `0.19%` | `4,153 / 6,436 / 5,168` |

---

## Repository Layout

```text
ljpme-benchmarks/
├── README.md
├── LICENSE
├── report/
│   ├── report.tex                         # 3-page 3-package comparison LaTeX source
│   ├── report.pdf                         # Compiled 3-page scientific report
│   ├── dispersion_settings_guide.tex      # 2-page DispersionESP settings guide LaTeX source
│   └── dispersion_settings_guide.pdf      # Compiled 2-page practitioner settings guide
├── figures/
│   ├── s6_fig1_panel_a_argon_forces.{png,pdf}
│   ├── s6_fig2_panel_b_walltime.{png,pdf}
│   ├── s6_fig3_panel_c_surface_tension.{png,pdf}
│   ├── s6_fig4_speed_accuracy_pareto.{png,pdf}
│   ├── guide_fig1_error_and_scaling.{png,pdf}
│   └── guide_fig2_pareto_throughput.{png,pdf}
├── results/
│   ├── panel_a_{gromacs,openmm_cupotential,pd}.csv
│   ├── panel_a_osc_{gromacs,openmm_cupotential,pd}.csv
│   ├── panel_b_{gromacs,openmm_cupotential,pd}.csv
│   ├── panel_c_{gromacs,pd}.csv
│   ├── openmm_cupotential_failures.txt    # Verified cuPotential 0.3.5 failure logs
│   ├── guide_force_summary.csv            # 80-setting phase-invariant force-error horizons
│   ├── guide_force_curves.csv             # Dense relative-error profiles vs. distance
│   └── guide_throughput.csv               # 174 RTX 3090 timings (bulk, slab, droplet)
└── scripts/
    ├── panel_a_{gromacs.py,openmm_cupotential.py,pd.jl}
    ├── panel_a_osc_{gromacs.py,openmm_cupotential.py,pd.jl}
    ├── panel_b_{gromacs.py,openmm_cupotential.py,pd.jl}
    ├── panel_c_{gromacs.py,openmm_cupotential.py,pd.jl}
    ├── make_s6_figures.py                 # Regenerates Section S6 figures from results/
    ├── guide_force_error_sweep.jl         # Phase-invariant two-Argon sweep (ParticleDynamics)
    ├── guide_throughput_sweep.jl          # Self-contained bulk/slab/droplet sweep
    └── make_guide_figures.py              # Regenerates settings-guide figures from results/
```

---

## Reproducing the Figures and Reports

### 1. Regenerate all figures from the archived CSVs
```bash
python3 scripts/make_s6_figures.py
python3 scripts/make_guide_figures.py
```

### 2. Recompile both PDF reports
```bash
cd report
pdflatex -interaction=nonstopmode report.tex && pdflatex -interaction=nonstopmode report.tex
pdflatex -interaction=nonstopmode dispersion_settings_guide.tex && pdflatex -interaction=nonstopmode dispersion_settings_guide.tex
```

### 3. Re-run raw simulations (requires NVIDIA GPU + GROMACS 2026.2, OpenMM 8.4 + `nv_openmm_plugin` 0.3.5, and ParticleDynamics v1.2.0)
```bash
# Panel A (Two-Argon LJ force accuracy)
python3 scripts/panel_a_osc_gromacs.py
python3 scripts/panel_a_osc_openmm_cupotential.py
julia --project=/path/to/ParticleDynamics scripts/panel_a_osc_pd.jl

# Panel B (4,096-water bulk & droplet NVT throughput — run GROMACS first to generate shared .gro files)
python3 scripts/panel_b_gromacs.py
python3 scripts/panel_b_openmm_cupotential.py
julia --project=/path/to/ParticleDynamics scripts/panel_b_pd.jl

# Panel C (2,700-water planar slab surface tension — run GROMACS first to generate shared slab_2700.gro)
python3 scripts/panel_c_gromacs.py
python3 scripts/panel_c_openmm_cupotential.py
julia --project=/path/to/ParticleDynamics scripts/panel_c_pd.jl
```

## Citation
If you use these benchmarks or scripts, please cite the original Carlson *et al.* paper:
> S. R. Carlson, O. Schullian, M. R. Becker, and R. R. Netz, "Modeling Water Interactions with Graphene and Graphite via Force Fields Consistent with Experimental Contact Angles," *J. Phys. Chem. Lett.* **2024**, *15* (24), 6325–6333. https://doi.org/10.1021/acs.jpclett.4c01143
