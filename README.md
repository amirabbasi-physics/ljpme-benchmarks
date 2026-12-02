# Long-Range Lennard-Jones Dispersion Benchmarks (Carlson *et al.* JPCL 2024, SI Section S6)

[![Benchmark Report PDF](https://img.shields.io/badge/3--Package%20Report-3--Page%20PDF-0B3C5D)](report/report.pdf)
[![Settings Guide PDF](https://img.shields.io/badge/Settings%20Guide-2--Page%20PDF-0072B2)](report/dispersion_settings_guide.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Reproducibility bundle, raw benchmark data, plotting code, vector figures, and **two companion scientific PDF reports**:

- **[`report/report.pdf`](report/report.pdf) (3 pages):** Fair, parameter-matched evaluation of long-range $1/r^6$ dispersion (LJPME) accuracy, throughput, and liquid–vapor surface tension across **ParticleDynamics v1.0.5**, **OpenMM 8.4 + NVIDIA cuPotential 0.3.5**, and **GROMACS 2026.2 GPU**.
- **[`report/dispersion_settings_guide.pdf`](report/dispersion_settings_guide.pdf) (2 pages):** Comprehensive sweep of **ParticleDynamics v1.0.5 `DispersionESP`** across 5 cutoffs ($0.70\text{–}1.50\text{ nm}$) and 8 tolerances ($10^{-3}\text{–}10^{-6}$, $P=4\text{–}8$) with phase-invariant relative force-error horizons $R_{\mathrm{acc}}(1\%, 5\%)$, universal $(r/r_c)^7$ scaling, `Float32`/`Float64` parity, and a practical recommended settings table across bulk water, planar slabs, and vacuum droplets.

Evaluated across **three modern GPU MD packages**:

1. **ParticleDynamics v1.0.5** (Julia 1.12.7, `CUDA.jl` 6.5.1, FP32 + deterministic `:fixed64` force accumulation, `:df64` SETTLE, fused GPU dual-mesh `DispersionESP` & `DispersionPME`)
2. **OpenMM 8.4 + NVIDIA cuPotential 0.3.5** (`CUDA` mixed precision, `Prolate` and `PME` GPU LJPME kernels at fixed `ewaldErrorTolerance = 5e-4`)
3. **GROMACS 2026.2 GPU** (`-nb gpu -pme gpu -update gpu -notunepme` for force-switch; `-nb gpu -pme auto` → 10-thread CPU PME fallback for LJPME)

All benchmarks reproduce **Panels A, B, and C** of Carlson, Schullian, Becker, and Netz, *"Modeling Water Interactions with Graphene and Graphite via Force Fields Consistent with Experimental Contact Angles"*, *J. Phys. Chem. Lett.* **2024**, *15* (24), 6325–6333 (SI Section S6, Fig. S5 & Table S6; [doi:10.1021/acs.jpclett.4c01143](https://doi.org/10.1021/acs.jpclett.4c01143)) on a single **NVIDIA GeForce RTX 3090 (24 GiB, CUDA 13.0)** + **Intel Core i9-10900 (10 cores / 20 threads)**.

---

## Key Results Summary

### Fairness & Parameter-Matching Protocol
Because each package exposes different reciprocal-space controls, every reported speedup is stratified into four explicit accuracy regimes (full matrix in Table 1 of [`report/report.pdf`](report/report.pdf)):

- **Stratum I — Iso-Grid vs. GROMACS LJPME (`P = 4`):** ParticleDynamics `DispersionPME` uses the exact GROMACS grids (`42³`/`84³`/`168³`), order `P = 4`, `ewald-rtol-lj = 0.01`, and `CSVR` ($\tau_T = 0.2\text{ ps}$) thermostat matching GROMACS `V-rescale`. Force errors match to 4 significant digits, isolating pure GPU dual-mesh vs. CPU-PME speedup.
- **Stratum II — Iso-Tolerance vs. OpenMM + cuPotential (`tol = 5e-4`):** `cuPotential 0.3.5` hardcodes `ewaldErrorTolerance = 5e-4` under `LangevinMiddle` ($\gamma = 1\text{ ps}^{-1}$). ParticleDynamics `DispersionESP` is matched at `tol = 5e-4` (`P = 4`) with `BAOABFast` ($\gamma = 1\text{ ps}^{-1}$).
- **Stratum III — Production & Zero-Artifact `DispersionESP` Tiers:** ParticleDynamics default `tol = 1e-4` (`P = 6`) and high-accuracy `tol = 1e-5` (`P = 7`) quantify spectral elimination of long-range force oscillations at full GPU speed.
- **Stratum IV — Matched Force-Switch Baselines & Thermostat Control:** ParticleDynamics is benchmarked against both GROMACS `fswitch` (iso-grid `PME fs=0.12`, `CSVR`) and `cuPotential` `prolate_fswitch` (`ESP tol=5e-4`, `BAOABFast`). At $r_c = 1.0\text{ nm}$, `CSVR` and `BAOABFast` agree within `0.1–1.2%` across all six bulk and droplet configurations (median `0.8%` across all 36 cutoff pairs), confirming thermostat choice is not a confounder.

### Unified Accuracy–Throughput Highlights ($r_c = 1.0\text{ nm}$, plus Bulk $r_c = 1.5\text{ nm}$)

| Engine & Mode | Stratum | Panel A $\max\lvert\Delta F\rvert$ ($d\ge 1.5\text{ nm}$) | Panel A RMSE | $N_{\mathrm{neg}}$ ($d > 1.0\text{ nm}$) | Bulk $r_c=1.0$ (ns/day) | Bulk $r_c=1.5$ (ns/day) | Droplet $r_c=1.0$ (ns/day) | Accuracy-Conditioned Comparison |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| GROMACS 2026.2 GPU `fswitch` | Trunc. ref. | — | — | — | **1,835.5** | **1,114.7** | 1,494.4 | Full-GPU truncated baseline (no long-range LJ) |
| OpenMM + cuPotential `prolate_fswitch` | Trunc. ref. | — | — | — | 1,570.0 | 479.8 | *crash* | Fails bulk $r_c \ge 1.75\text{ nm}$ & all droplets |
| ParticleDynamics `fswitch_pme_fs0.12` (CSVR) | Iso-GMX | — | — | — | 1,627.5 | 1,000.2 | 1,453.5 | 88.7% (bulk) / 97.3% (droplet) of GMX `fswitch` |
| ParticleDynamics `fswitch_tol5e-4` (BAOAB) | Iso-cuPo | — | — | — | 1,720.5 | 1,047.8 | **1,686.2** | 1.10× (1.0) / 2.18× (1.5) vs. cuPo; 1.13× GMX drop |
| GROMACS 2026.2 LJPME `fs=0.12` (CPU PME) | Iso-Grid | 5.44e-3 | 3.90e-3 | 129 | 391.6 | 326.5 | 51.8 | Coarse $P=4$ LJPME (`84×84×168` Panel A) |
| GROMACS 2026.2 LJPME `fs=0.06` (CPU PME) | Iso-Grid | 5.68e-4 | 4.07e-4 | 94 | 49.1 | 51.4 | 3.38 | Fine $P=4$ LJPME (`168×168×336`); CPU-bound |
| OpenMM + cuPotential `prolate_ljpme5e4` | Iso-Tol | 5.45e-3 | 3.07e-3 | 120 | 1,423.5 | 435.2 | *crash* | Fixed `tol=5e-4`; matches GMX `0.12` error |
| OpenMM + cuPotential `pme_ljpme5e4` | Iso-Tol | 9.43e-4 | 5.44e-4 | 101 | 1,235.3 | 425.0 | *crash* | 5.8× tighter than cuPo Prolate at same tol |
| ParticleDynamics `DispersionPME fs=0.12` | Iso-Grid | 5.44e-3 | 3.90e-3 | 129 | 1,561.9 | 963.0 | 1,176.6 | **3.99×** (bulk) / **22.7×** (drop) vs. GMX at 1.0× error |
| ParticleDynamics `DispersionPME fs=0.06` | Iso-Grid | 5.68e-4 | 4.07e-4 | 94 | 1,096.3 | 757.7 | 196.0 | **22.3×** (bulk) / **58.0×** (drop) vs. GMX at 1.0× error |
| **ParticleDynamics `DispersionESP tol=5e-4`** | **Iso-Tol** | **2.33e-3** | **1.73e-3** | **119** | **1,692.9** | **1,037.7** | **1,587.1** | **1.19×** (1.0) / **2.38×** (1.5) vs. cuPo at **2.34×** less error |
| **ParticleDynamics `DispersionESP tol=1e-4`** | **Default** | **3.20e-5** | **1.93e-5** | **43** | **1,489.0** | **976.9** | **1,228.0** | **1.05×** cuPo (**170×** less err); **30.3×**/**363×** GMX `0.06` |
| **ParticleDynamics `DispersionESP tol=1e-5`** | **Zero-Art.** | **2.22e-6** | **1.04e-6** | **0** | **1,114.4** | **888.1** | **998.7** | **2,446×** less err; **22.7×** (bulk) / **295×** (drop) vs. GMX `0.06` |

*(Panel A units: $\text{kJ/(mol}\cdot\text{nm)}$; note GROMACS `fs=0.12, rtol=0.001` yields $\max\lvert\Delta F\rvert = 2.50\times 10^{-2}$, RMSE $1.79\times 10^{-2}$, $N_{\mathrm{neg}} = 142$.)*

### Panel C — Pure SPC/E Water Surface Tension (2,700 waters, $4.50 \times 4.50 \times 16.00\text{ nm}$, 300 K)

- **Finite-cutoff $r_c^{-2}\to 0$ linear fits:** ParticleDynamics force-switch $\gamma_\infty = 61.68 \pm 0.67\text{ mN/m}$, GROMACS force-switch $\gamma_\infty = 62.11 \pm 0.85\text{ mN/m}$ — both agree within $0.3\sigma$ of Carlson *et al.* Table S6 ($\gamma_\infty = 61.88\text{ mN/m}$).
- **Direct lattice dispersion ($r_c^{-2} = 0$):**
  - GROMACS 2026.2 LJPME (exact Fig. S5c: `fs=0.10, rtol=1e-3, rc=1.0`): `60.66 ± 0.66 mN/m` at `95.7 ns/day`
  - GROMACS 2026.2 LJPME (`fs=0.12, rtol=1e-2, rc=1.0`): `61.21 ± 0.99 mN/m` at `139.2 ns/day`
  - OpenMM 8.4 + cuPotential 0.3.5: **crashes** (`CUDA __trap()` inside `cupo_cell_list_execute`)
  - ParticleDynamics `DispersionPME` (exact Fig. S5c `45×45×160, rtol=1e-3, rc=1.0`): `61.66 ± 0.42 mN/m` at **`1,119.1 ns/day`** (**11.7×** faster than GROMACS)
  - ParticleDynamics `DispersionESP tol=1e-4, rc=1.0`: `61.21 ± 0.65 mN/m` at **`1,180.5 ns/day`** (**12.3×** faster)
  - ParticleDynamics `DispersionESP tol=5e-4, rc=1.0`: `62.53 ± 0.44 mN/m` at **`1,414.1 ns/day`** (**14.8×** faster)
  - ParticleDynamics `DispersionESP tol=5e-4, rc=0.7`: `62.92 ± 0.43 mN/m` at **`1,573.2 ns/day`** (**16.4×** faster)

---

## Figures

| Panel A — Two-Argon LJ Forces | Panel B — Bulk & Droplet Wall Time |
| :---: | :---: |
| ![Panel A](figures/s6_fig1_panel_a_argon_forces.png) | ![Panel B](figures/s6_fig2_panel_b_walltime.png) |

| Joint Speed–Accuracy Pareto Frontier | Panel C — SPC/E Surface Tension |
| :---: | :---: |
| ![Pareto Frontier](figures/s6_fig4_speed_accuracy_pareto.png) | ![Panel C](figures/s6_fig3_panel_c_surface_tension.png) |

---

## ParticleDynamics `DispersionESP` Settings Guide ([`report/dispersion_settings_guide.pdf`](report/dispersion_settings_guide.pdf))

Using a phase-invariant worst-case two-particle relative force error $\varepsilon_{\mathrm{rel}}(R_{\max})$ (8 sub-grid shifts against the exact `Float64` periodic $1/r^6$ lattice sum), the $5\%$-accurate horizon collapses universally across cutoffs onto $R_{\mathrm{acc}}(5\%)/r_c \approx 1.82$ (`tol=1e-4`, $P=6$), $2.81$ (`tol=3e-5`, $P=7$), and $3.04$ (`tol=3e-6`, $P=8$), with production `Float32` (`:fixed64`) matching `Float64` out to $3\text{–}4\text{ nm}$.

| Relative Force Error & Universal Scaling | GPU Throughput vs. 5%-Accurate Horizon |
| :---: | :---: |
| ![Error and Scaling](figures/guide_fig1_error_and_scaling.png) | ![Pareto Throughput](figures/guide_fig2_pareto_throughput.png) |

| Target Accurate Distance $R_{\mathrm{acc}}(5\%)$ | Recommended Setting (`DispersionESP`) | $P$ | $R_{\mathrm{acc}}(1\%)$ / $R_{\mathrm{acc}}(5\%)$ / $R_{\mathrm{att}}$ | $\varepsilon_{\mathrm{rel}}(2.5\text{ nm})$ | Bulk / Slab / Droplet (ns/day) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Thermodynamics only | `(real_cutoff=0.70, tolerance=5e-4)` | 4 | `0.70 / 0.70 / 1.00 nm` | `5.6e4%` | `1,981 / 1,867 / 1,468` |
| $\ge 1.5\text{ nm}$ (fast slab) | `(real_cutoff=0.85, tolerance=1e-4)` | 6 | `1.16 / 1.52 / 2.40 nm` | `132%` | `1,288 / 1,518 / 1,108` |
| $\ge 1.8\text{ nm}$ (default) | `(real_cutoff=1.00, tolerance=1e-4)` | 6 | `1.38 / 1.78 / 2.80 nm` | `47.5%` | `1,399 / 1,369 / 1,166` |
| $\ge 2.3\text{ nm}$ (thin films) | `(real_cutoff=0.85, tolerance=3e-5)` | 7 | `1.86 / 2.36 / 3.72 nm` | `6.79%` | `1,149 / 1,403 / 990` |
| **$\ge 2.8\text{ nm}$ (sweet spot)** | **`(real_cutoff=1.00, tolerance=3e-5)`** | **7** | **`2.26 / 2.86 / >4.0 nm`** | **`2.16%`** | **`1,082 / 1,291 / 1,031`** |
| $\ge 3.5\text{ nm}$ (thick slabs) | `(real_cutoff=1.20, tolerance=3e-6)` | 8 | `2.92 / 3.80 / >4.0 nm` | `0.30%` | `912 / 1,003 / 902` |
| $\ge 4.0\text{ nm}$ (reference) | `(real_cutoff=1.50, tolerance=3e-5)` | 7 | `3.24 / >4.0 / >4.0 nm` | `0.29%` | `871 / 664 / 801` |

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

### 3. Re-run raw simulations (requires NVIDIA GPU + GROMACS 2026.2, OpenMM 8.4 + `nv_openmm_plugin` 0.3.5, and ParticleDynamics v1.0.5)
```bash
# Panel A (Two-Argon LJ force accuracy)
python3 scripts/panel_a_osc_gromacs.py
python3 scripts/panel_a_osc_openmm_cupotential.py
julia --project=/path/to/ParticleDynamics scripts/panel_a_osc_pd.jl

# Panel B (4,096-water bulk & droplet NVT wall time — run GROMACS first to generate shared .gro files)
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
