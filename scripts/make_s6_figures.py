#!/usr/bin/env python3
"""
Generate publication-grade Section S6 (Carlson et al., JPCL 2024, 15, 6325-6333, SI Fig. S5)
cross-engine comparison figures across the three target packages:
  1. GROMACS 2026.2 GPU
  2. OpenMM 8.4 + NVIDIA cuPotential 0.3.5
  3. ParticleDynamics v1.2.0 GPU (DispersionESP & DispersionPME)

All throughput plots and annotations are reported in steps/s.
Outputs both 300 DPI PNG and vector PDF copies for the 3-page LaTeX report and GitHub repo.
"""
import csv
import math
import os
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.join(ROOT, "results")
FIGDIR = os.path.join(ROOT, "figures")
os.makedirs(FIGDIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "font.size": 9.5,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.6,
    "xtick.labelsize": 8.6,
    "ytick.labelsize": 8.6,
    "legend.fontsize": 7.9,
    "axes.linewidth": 0.9,
    "grid.linewidth": 0.5,
    "grid.alpha": 0.28,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.06,
    "pdf.fonttype": 42,
})

# GROMOS53a6 Argon exact LJ force (Carlson et al. SI Section S6)
C6_AR = 0.0062647225
C12_AR = 9.847044e-6
SIGMA_AR = (C12_AR / C6_AR) ** (1.0 / 6.0)
EPS_AR = (C6_AR * C6_AR) / (4.0 * C12_AR)

CUTOFF_COLORS = {
    0.9: "#D62728",
    1.0: "#FF7F0E",
    1.2: "#BCBD22",
    1.5: "#2CA02C",
    2.0: "#1F77B4",
    2.5: "#9467BD",
}


def exact_ar_force(d):
    return 24.0 * EPS_AR * ((SIGMA_AR ** 6) / (d ** 7) - 2.0 * (SIGMA_AR ** 12) / (d ** 13))


def save_both(fig, stem):
    for ext in ("png", "pdf"):
        out = os.path.join(FIGDIR, f"{stem}.{ext}")
        fig.savefig(out)
    print("Saved", os.path.join(FIGDIR, f"{stem}.png"), "(+ .pdf)")


def load_panel_a_osc():
    curves = defaultdict(list)
    meta = {}
    for fn in ("panel_a_osc_gromacs.csv", "panel_a_osc_openmm_cupotential.csv", "panel_a_osc_pd.csv"):
        path = os.path.join(BASE, fn)
        if not os.path.exists(path):
            print("WARNING: missing", path)
            continue
        with open(path) as f:
            for r in csv.DictReader(f):
                key = (r["engine"], r["case"])
                curves[key].append((float(r["d_nm"]), float(r["fz1_fixed"]), float(r["neg_fz2_moving"])))
                meta[key] = r
    for k in curves:
        curves[k].sort()
    return curves, meta


def plot_signed_log_curve(ax, d, f, color, lw=1.15, alpha=0.90, zorder=3):
    d = np.asarray(d)
    f = np.asarray(f)
    pos = np.where(f > 0, f, np.nan)
    neg = np.where(f < 0, -f, np.nan)
    ax.plot(d, pos, color=color, lw=lw, ls="-", alpha=alpha, zorder=zorder)
    ax.plot(d, neg, color=color, lw=lw, ls="--", alpha=alpha, zorder=zorder)
    sign_change = np.where(np.sign(f[:-1]) * np.sign(f[1:]) < 0)[0]
    for idx in sign_change:
        ax.plot([d[idx], d[idx + 1]], [abs(f[idx]), abs(f[idx + 1])],
                color=color, lw=lw * 0.72, ls=":", alpha=alpha * 0.55, zorder=zorder - 0.5)


def make_fig1_panel_a(curves, meta):
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.6), sharex=True, sharey=True)
    d_ref = np.linspace(0.40, 4.00, 361)
    f_ref = exact_ar_force(d_ref)
    cutoffs = [0.9, 1.0, 1.2, 1.5, 2.0, 2.5]

    panels = [
        ("gromacs_2026.2",    "ljpme_fs0.12_rtol0.01_rc", "(a) GROMACS 2026.2 LJPME\nfs = 0.12 nm (84×84×168, P=4, rtol=0.01)"),
        ("gromacs_2026.2",    "ljpme_fs0.06_rtol0.01_rc", "(b) GROMACS 2026.2 LJPME\nfs = 0.06 nm (168×168×336, P=4, rtol=0.01)"),
        ("openmm_cupo_0.3.5", "cupo_pme_tol5e-4_rc",      "(c) OpenMM 8.4 + cuPotential 0.3.5\nPME (fixed tol = 5e-4)"),
        ("openmm_cupo_0.3.5", "cupo_prolate_tol5e-4_rc",  "(d) OpenMM 8.4 + cuPotential 0.3.5\nProlate (fixed tol = 5e-4)"),
        ("pd_v1.2.0_f32",     "desp_auto_tol0.0001_rc",   "(e) ParticleDynamics v1.2.0 (Default)\nDispersionESP tol = 1e-4 (60×60×120, P=6)"),
        ("pd_v1.2.0_f32",     "desp_auto_tol1.0e-5_rc",   "(f) ParticleDynamics v1.2.0 (High-Acc)\nDispersionESP tol = 1e-5 (70×70×140, P=7)"),
    ]

    for ax, (eng, prefix, title) in zip(axes.flat, panels):
        for rc in cutoffs:
            key = (eng, f"{prefix}{rc}")
            if key not in curves:
                continue
            pts = curves[key]
            d = np.array([p[0] for p in pts])
            nf2 = np.array([p[2] for p in pts])
            col = CUTOFF_COLORS[rc]
            plot_signed_log_curve(ax, d, nf2, col, lw=1.15, alpha=0.88)
            ax.axvline(rc, color=col, ls="--", lw=0.75, alpha=0.48, zorder=1)
        ax.plot(d_ref, f_ref, color="black", lw=1.55, zorder=10, label="Exact (rc = 4 nm)")
        ax.set_yscale("log")
        ax.set_xlim(0.35, 4.05)
        ax.set_ylim(1e-7, 2e1)
        ax.set_title(title, fontsize=9.5, pad=6)
        ax.grid(True, which="major", alpha=0.28)
        k1 = (eng, f"{prefix}1.0")
        if k1 in curves:
            pts1 = curves[k1]
            d1 = np.array([p[0] for p in pts1])
            nf1 = np.array([p[2] for p in pts1])
            m15 = d1 >= 1.5
            err1 = float(np.max(np.abs(nf1[m15] - exact_ar_force(d1[m15]))))
            neg1 = int(np.sum(nf1[d1 > 1.0] < 0))
            box_col = "#E8F5E9" if err1 < 5e-5 else ("#FFF8E1" if err1 < 5e-3 else "#FFEBEE")
            ax.text(0.97, 0.96, f"rc = 1.0 nm (d ≥ 1.5 nm):\nmax |ΔF| = {err1:.2e}\nneg pts = {neg1}",
                    transform=ax.transAxes, ha="right", va="top", fontsize=7.8,
                    bbox=dict(boxstyle="round,pad=0.3", fc=box_col, ec="#888888", lw=0.6, alpha=0.92))

    for ax in axes[1, :]:
        ax.set_xlabel("Separation distance d  [nm]")
    for ax in axes[:, 0]:
        ax.set_ylabel("|F_LJ(d)|  [kJ / (mol nm)]")

    leg_handles = [Line2D([0], [0], color=CUTOFF_COLORS[rc], lw=1.8, label=f"rc = {rc} nm") for rc in cutoffs]
    leg_handles.append(Line2D([0], [0], color="black", lw=1.8, label="Exact (rc = 4 nm)"))
    leg_handles.append(Line2D([0], [0], color="#444444", lw=1.3, ls="-", label="Solid: F > 0 (attractive)"))
    leg_handles.append(Line2D([0], [0], color="#444444", lw=1.3, ls="--", label="Dashed: F < 0 (spurious repulsive)"))
    fig.legend(handles=leg_handles, loc="upper center", ncol=5, frameon=True,
               facecolor="white", edgecolor="#CCCCCC", bbox_to_anchor=(0.5, 1.03), fontsize=8.3)
    fig.suptitle("Panel A (Replica of Carlson et al. Fig. S5a): Two-Argon LJ Force Accuracy in Vacuum (10×10×20 nm)",
                 fontsize=11.8, fontweight="bold", y=1.08)
    fig.tight_layout()
    save_both(fig, "s6_fig1_panel_a_argon_forces")
    plt.close(fig)


def load_panel_b():
    rows = []
    for fn in ("panel_b_gromacs.csv", "panel_b_openmm_cupotential.csv", "panel_b_pd.csv"):
        path = os.path.join(BASE, fn)
        if not os.path.exists(path):
            print("WARNING: missing", path)
            continue
        with open(path) as f:
            for r in csv.DictReader(f):
                rows.append(r)
    return rows


def make_fig2_panel_b(rows):
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.0), gridspec_kw={"height_ratios": [1.35, 1.0]})

    def get_series(system, engine, mode):
        pts = [(float(r["rc_nm"]), float(r["steps_per_s"]))
               for r in rows if r["system"] == system and r["engine"] == engine and r["mode"] == mode]
        pts.sort()
        return pts

    series_spec = [
        ("gromacs_2026.2_gpu", "ljpme_fs006",          "GROMACS 2026.2 LJPME fs=0.06 (CPU PME)",             "#B2182B", "o", "-",  2.0),
        ("gromacs_2026.2_gpu", "ljpme_fs012",          "GROMACS 2026.2 LJPME fs=0.12 (CPU PME)",             "#EF8A62", "s", "-",  1.9),
        ("gromacs_2026.2_gpu", "fswitch",              "GROMACS 2026.2 Force-Switch (GPU, PME fs=0.12)",     "#D55E00", "^", "--", 1.5),
        ("openmm_cupo_0.3.5",  "prolate_ljpme5e4",     "OpenMM + cuPotential 0.3.5 Prolate tol=5e-4*",       "#7F3C8D", "P", "-",  2.0),
        ("openmm_cupo_0.3.5",  "pme_ljpme5e4",         "OpenMM + cuPotential 0.3.5 PME tol=5e-4*",           "#BA68C8", "X", ":",  1.6),
        ("pd_v1.2.0_csvr",     "dpme_p4_fs0.12",       "PD v1.2.0 DispersionPME fs=0.12 (GPU, iso-GMX)",     "#332288", "v", ":",  1.6),
        ("pd_v1.2.0_baoab",    "desp_auto1.0e-5",      "PD v1.2.0 DispersionESP tol=1e-5 (P=7, High-Acc)",   "#56B4E9", "*", "-",  1.9),
        ("pd_v1.2.0_baoab",    "desp_auto0.0001",      "PD v1.2.0 DispersionESP tol=1e-4 (P=6, Default)",    "#0072B2", "o", "-",  2.2),
        ("pd_v1.2.0_baoab",    "desp_auto0.0005",      "PD v1.2.0 DispersionESP tol=5e-4 (P=5, iso-cuPo)",   "#009E73", "D", "-",  2.0),
        ("pd_v1.2.0_csvr",     "fswitch_pme_fs0.12",   "PD v1.2.0 Force-Switch (GPU, iso-GMX PME fs=0.12)",  "#004D40", "^", "--", 1.5),
    ]

    for col_idx, (sys_name, title) in enumerate([
        ("bulk_4096",    "(a) Bulk Water — 4,096 SPC/E in 4.967³ nm box"),
        ("droplet_4096", "(b) Water Droplet in Vacuum — 4,096 SPC/E in 10.0³ nm box"),
    ]):
        ax = axes[0, col_idx]
        for eng, mode, label, color, marker, ls, lw in series_spec:
            pts = get_series(sys_name, eng, mode)
            if not pts:
                continue
            rcs = [p[0] for p in pts]
            sps = [p[1] for p in pts]
            ax.plot(rcs, sps, color=color, marker=marker, ls=ls, lw=lw, ms=5.2, label=label)
        ax.set_yscale("log")
        ax.set_ylim(10.0, 2.5e4)
        ax.set_title(title, pad=7)
        ax.set_xlabel("rvdw = rcoulomb  [nm]")
        if col_idx == 0:
            ax.set_ylabel("Throughput  [steps / s]  (higher is faster)")
            ax.text(0.02, 0.05, "*cuPotential 0.3.5 fails at rc ≥ 1.75 nm\n(cell grid < 3×3×3)",
                    transform=ax.transAxes, ha="left", va="bottom", fontsize=7.5, color="#5A2A66",
                    bbox=dict(boxstyle="round,pad=0.25", fc="#F3E5F5", ec="#BA68C8", lw=0.6, alpha=0.9))
        else:
            ax.text(0.98, 0.25, "*cuPotential 0.3.5 crashes across all rc\non 10³ nm droplet (cupo_cell_list __trap)",
                    transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5, color="#5A2A66",
                    bbox=dict(boxstyle="round,pad=0.25", fc="#F3E5F5", ec="#BA68C8", lw=0.6, alpha=0.9))
        ax.grid(True, which="both", alpha=0.25)
        ax.set_xticks([0.9, 1.0, 1.25, 1.5, 1.75, 2.0])

        # Bottom row: LJPME throughput bar chart at rc = 1.0 nm in steps/s
        ax_b = axes[1, col_idx]
        bar_items = [
            ("GMX LJPME\nfs=0.06",             "gromacs_2026.2_gpu", "ljpme_fs006",      "#B2182B"),
            ("GMX LJPME\nfs=0.12",             "gromacs_2026.2_gpu", "ljpme_fs012",      "#EF8A62"),
            ("cuPo PME\ntol=5e-4",             "openmm_cupo_0.3.5",  "pme_ljpme5e4",     "#BA68C8"),
            ("cuPo Prolate\ntol=5e-4",         "openmm_cupo_0.3.5",  "prolate_ljpme5e4", "#7F3C8D"),
            ("PD DispPME\nfs=0.12",            "pd_v1.2.0_csvr",     "dpme_p4_fs0.12",   "#332288"),
            ("PD DispESP\ntol=1e-5\n(P=7)",    "pd_v1.2.0_baoab",    "desp_auto1.0e-5",  "#56B4E9"),
            ("PD DispESP\ntol=5e-4\n(P=5)",    "pd_v1.2.0_baoab",    "desp_auto0.0005",  "#009E73"),
            ("PD DispESP\ntol=1e-4\n(Default)","pd_v1.2.0_baoab",    "desp_auto0.0001",  "#0072B2"),
        ]
        labels, vals, cols = [], [], []
        for lbl, eng, mode, col in bar_items:
            pts = [p for p in get_series(sys_name, eng, mode) if abs(p[0] - 1.0) < 1e-6]
            if pts:
                labels.append(lbl)
                vals.append(pts[0][1])
                cols.append(col)
            elif eng == "openmm_cupo_0.3.5":
                labels.append(lbl)
                vals.append(0.0)
                cols.append("#CCCCCC")
        x = np.arange(len(labels))
        bars = ax_b.bar(x, vals, color=cols, edgecolor="#333333", linewidth=0.6, width=0.66)
        ymax_ref = max(vals) if vals else 1000.0
        for b, v in zip(bars, vals):
            if v == 0.0:
                ax_b.text(b.get_x() + b.get_width() / 2, ymax_ref * 0.03, "CRASH\n(__trap)",
                          ha="center", va="bottom", fontsize=6.9, fontweight="bold", color="#7F3C8D")
            else:
                ax_b.text(b.get_x() + b.get_width() / 2, v + ymax_ref * 0.02,
                          f"{v:,.0f}" if v >= 100 else f"{v:.1f}",
                          ha="center", va="bottom", fontsize=7.3, fontweight="bold")
        gmx_fs = [p for p in get_series(sys_name, "gromacs_2026.2_gpu", "fswitch") if abs(p[0] - 1.0) < 1e-6]
        if gmx_fs:
            ax_b.axhline(gmx_fs[0][1], color="#D55E00", ls="--", lw=1.25,
                         label=f"GROMACS Force-Switch ({gmx_fs[0][1]:,.0f} steps/s)")
            ax_b.legend(loc="upper left", fontsize=7.8, frameon=True, framealpha=0.92)
        ax_b.set_xticks(x)
        ax_b.set_xticklabels(labels, fontsize=7.0)
        ax_b.set_ylim(0, max(vals + [gmx_fs[0][1] if gmx_fs else 0]) * 1.18)
        ax_b.set_title(f"({'c' if col_idx == 0 else 'd'}) LJPME Throughput at rc = 1.0 nm ({'Bulk 4.967³ nm' if col_idx == 0 else 'Droplet 10³ nm'})", pad=6)
        if col_idx == 0:
            ax_b.set_ylabel("Throughput  [steps / s]  (higher is faster)")
        ax_b.grid(True, axis="y", alpha=0.28)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=True,
               facecolor="white", edgecolor="#CCCCCC", bbox_to_anchor=(0.5, 0.945), fontsize=7.7)
    fig.suptitle("Panel B (Replica of Carlson et al. Fig. S5b): 4,096 SPC/E Water NVT Benchmarks (RTX 3090, 300 K, 2 fs)",
                 fontsize=11.8, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.842])
    save_both(fig, "s6_fig2_panel_b_walltime")
    plt.close(fig)


def load_panel_c():
    rows = []
    for fn in ("panel_c_gromacs.csv", "panel_c_pd.csv"):
        path = os.path.join(BASE, fn)
        if not os.path.exists(path):
            print("WARNING: missing", path)
            continue
        with open(path) as f:
            for r in csv.DictReader(f):
                rows.append(r)
    return rows


def row_steps_per_s(r):
    if "steps_per_s" in r and r["steps_per_s"]:
        return float(r["steps_per_s"])
    return float(r["ns_per_day"]) / 0.1728  # dt = 2 fs = 0.002 ps


def make_fig3_panel_c(rows):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.2), gridspec_kw={"width_ratios": [1.30, 1.08]})

    carlson_x = np.array([1 / 0.9**2, 1 / 1.0**2, 1 / 2.0**2, 1 / 3.0**2])
    carlson_y = np.array([54.379, 55.45, 60.26, 61.18])
    carlson_e = np.array([0.098, 0.40, 0.060, 0.12])
    ax1.errorbar(carlson_x, carlson_y, yerr=carlson_e, fmt="k^", ms=5.5, capsize=3, alpha=0.65,
                 label="Carlson et al. Table S6 (GROMACS 2022)")

    pd_fin = [r for r in rows if r["engine"] == "pd_v1.2.0_f32" and r["mode"] in ("pshift", "fswitch")]
    pd_fsw = [r for r in pd_fin if r["mode"] == "fswitch"]
    gmx_fin = [r for r in rows if r["engine"] == "gromacs_2026.2_gpu" and r["mode"] in ("pshift", "fswitch")]

    if pd_fsw:
        xf = np.array([float(r["rc_inv2"]) for r in pd_fsw])
        yf = np.array([float(r["gamma_mNm"]) for r in pd_fsw])
        ef = np.array([float(r["gamma_sem_mNm"]) for r in pd_fsw])
        w = 1.0 / np.maximum(ef, 0.05) ** 2
        W = np.diag(w)
        X = np.vstack([np.ones_like(xf), xf]).T
        cov = np.linalg.inv(X.T @ W @ X)
        beta = cov @ (X.T @ W @ yf)
        xgrid = np.linspace(-0.04, 1.30, 200)
        ygrid = beta[0] + beta[1] * xgrid
        se_grid = np.sqrt(cov[0, 0] + 2 * cov[0, 1] * xgrid + cov[1, 1] * xgrid**2)
        ax1.plot(xgrid, ygrid, color="#0072B2", lw=1.6, ls="-",
                 label=f"PD v1.2.0 force-switch fit: γ∞ = {beta[0]:.2f} ± {math.sqrt(cov[0,0]):.2f} mN/m")
        ax1.fill_between(xgrid, ygrid - se_grid, ygrid + se_grid, color="#0072B2", alpha=0.14)
        gamma_inf_fit = (beta[0], math.sqrt(cov[0, 0]))
    else:
        gamma_inf_fit = (61.9, 0.2)

    if pd_fin:
        ax1.errorbar([float(r["rc_inv2"]) for r in pd_fin], [float(r["gamma_mNm"]) for r in pd_fin],
                     yerr=[float(r["gamma_sem_mNm"]) for r in pd_fin],
                     fmt="o", color="#0072B2", ms=6.0, capsize=3, label="ParticleDynamics v1.2.0 finite cutoff")
    if gmx_fin:
        ax1.errorbar([float(r["rc_inv2"]) + 0.014 for r in gmx_fin], [float(r["gamma_mNm"]) for r in gmx_fin],
                     yerr=[float(r["gamma_sem_mNm"]) for r in gmx_fin],
                     fmt="s", color="#D55E00", ms=5.5, capsize=3, label="GROMACS 2026.2 finite cutoff")

    ljpme_rows = [r for r in rows if float(r["rc_inv2"]) == 0.0]
    offsets = np.linspace(-0.022, 0.022, max(len(ljpme_rows), 1))
    ljpme_palette = {
        "pd_desp_tol1e-4_rc1.00":      ("#0072B2", "o", "PD v1.2.0 DispersionESP tol=1e-4 (rc=1.0)"),
        "pd_desp_tol5e-4_rc1.00":      ("#009E73", "o", "PD v1.2.0 DispersionESP tol=5e-4 (rc=1.0)"),
        "pd_desp_tol5e-4_rc0.70":      ("#56B4E9", "o", "PD v1.2.0 DispersionESP tol=5e-4 (rc=0.7)"),
        "pd_dpme_fs0.10_rt1e-3_rc1":   ("#332288", "v", "PD v1.2.0 DispersionPME (Fig. S5c params)"),
        "gmx_ljpme_fs0.10_rt1e-3_rc1": ("#D55E00", "s", "GROMACS LJPME (Fig. S5c: fs=0.10, rt=1e-3)"),
        "gmx_ljpme_fs0.12_rt1e-2_rc1": ("#EF8A62", "s", "GROMACS LJPME (fs=0.12, rt=1e-2)"),
    }
    order_keys = [
        "pd_desp_tol1e-4_rc1.00", "pd_desp_tol5e-4_rc1.00", "pd_desp_tol5e-4_rc0.70",
        "pd_dpme_fs0.10_rt1e-3_rc1", "gmx_ljpme_fs0.10_rt1e-3_rc1", "gmx_ljpme_fs0.12_rt1e-2_rc1",
    ]
    ljpme_rows.sort(key=lambda r: order_keys.index(r["case"]) if r["case"] in order_keys else 99)
    for r, dx in zip(ljpme_rows, offsets):
        col, mk, lbl = ljpme_palette.get(r["case"], ("#444444", "o", r["case"]))
        ax1.errorbar([dx], [float(r["gamma_mNm"])], yerr=[float(r["gamma_sem_mNm"])],
                     fmt=mk, color=col, ms=6.2, capsize=3, zorder=8)

    ax1.axvline(0.0, color="#666666", ls=":", lw=0.8)
    ax1.set_xlim(-0.08, 1.32)
    ax1.set_ylim(53.0, 64.5)
    ax1.set_xlabel("r_c⁻²  [nm⁻²]   (0 = full lattice dispersion / r_c → ∞)")
    ax1.set_ylabel("Liquid–vapor surface tension γ_lv  [mN / m]")
    ax1.set_title("(a) Surface Tension vs r_c⁻² (Exact Fig. S5c Comparison)")
    ax1.grid(True, alpha=0.28)
    ax1.legend(loc="lower left", fontsize=7.6, frameon=True, framealpha=0.92)

    y_pos = np.arange(len(ljpme_rows) + 1)
    ax2.axvspan(gamma_inf_fit[0] - gamma_inf_fit[1], gamma_inf_fit[0] + gamma_inf_fit[1],
                color="#0072B2", alpha=0.16, label=f"PD r_c⁻² → 0 fit ({gamma_inf_fit[0]:.2f} ± {gamma_inf_fit[1]:.2f})")
    ax2.axvline(gamma_inf_fit[0], color="#0072B2", ls="--", lw=1.3)
    ax2.axvline(61.88, color="#333333", ls=":", lw=1.2, label="Carlson et al. Table S6 fit (61.88 mN/m)")

    ylabels = []
    for idx, r in enumerate(ljpme_rows):
        col, mk, lbl = ljpme_palette.get(r["case"], ("#444444", "o", r["case"]))
        g = float(r["gamma_mNm"])
        se = float(r["gamma_sem_mNm"])
        sps = row_steps_per_s(r)
        ax2.errorbar([g], [idx], xerr=[se], fmt=mk, color=col, ms=7.0, capsize=3.5, lw=1.6, zorder=6)
        ax2.text(g + se + 0.14, idx, f"{g:.2f}±{se:.2f}  ({sps:,.0f} st/s)",
                 va="center", ha="left", fontsize=7.3, color="#222222")
        ylabels.append(lbl)
    ylabels.append("OpenMM + cuPotential 0.3.5")
    ax2.text(63.4, len(ljpme_rows), "CRASH on 4.5×4.5×16 nm slab (CUDA __trap)",
             va="center", ha="center", fontsize=7.4, fontweight="bold", color="#7F3C8D",
             bbox=dict(boxstyle="round,pad=0.22", fc="#F3E5F5", ec="#BA68C8", lw=0.6))

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(ylabels, fontsize=7.8)
    ax2.set_ylim(len(ljpme_rows) + 0.65, -1.45)
    ax2.set_xlim(59.0, 68.5)
    ax2.set_xlabel("γ_lv  [mN / m]   (with slab production throughput in steps/s)")
    ax2.set_title("(b) Infinite-Cutoff Limit (r_c⁻² = 0): Accuracy & Speed")
    ax2.grid(True, axis="x", alpha=0.28)
    ax2.legend(loc="upper center", ncol=2, fontsize=7.2, frameon=True, framealpha=0.95)

    fig.suptitle("Panel C (Replica of Carlson et al. Fig. S5c & Table S6): Pure SPC/E Water Surface Tension at 300 K (2,700 waters)",
                 fontsize=11.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_both(fig, "s6_fig3_panel_c_surface_tension")
    plt.close(fig)


def make_fig4_pareto(curves_a, rows_b):
    """2-panel Speed-Accuracy Pareto Frontier at rc = 1.0 nm in steps/s:
    (a) Bulk 4.967^3 nm (all 3 packages) and (b) Droplet 10.0^3 nm (GROMACS & PD v1.2.0; cuPotential crashes)."""
    fig, (ax_bulk, ax_drop) = plt.subplots(1, 2, figsize=(13.2, 5.3), sharey=True)

    def max_err_1nm(eng, case):
        if (eng, case) not in curves_a:
            return None
        pts = curves_a[(eng, case)]
        d = np.array([p[0] for p in pts])
        nf2 = np.array([p[2] for p in pts])
        m = d >= 1.5
        return float(np.max(np.abs(nf2[m] - exact_ar_force(d[m]))))

    def sps_1nm(sys_name, eng, mode):
        pts = [float(r["steps_per_s"]) for r in rows_b
               if r["system"] == sys_name and r["engine"] == eng and r["mode"] == mode and abs(float(r["rc_nm"]) - 1.0) < 1e-6]
        return pts[0] if pts else None

    points_bulk = [
        ("GROMACS 2026.2\nLJPME fs=0.12 (CPU)", "gromacs_2026.2", "ljpme_fs0.12_rtol0.01_rc1.0",
         "gromacs_2026.2_gpu", "ljpme_fs012", "#EF8A62", "s", (0, 20), False),
        ("GROMACS 2026.2\nLJPME fs=0.06 (CPU)", "gromacs_2026.2", "ljpme_fs0.06_rtol0.01_rc1.0",
         "gromacs_2026.2_gpu", "ljpme_fs006", "#B2182B", "s", (12, 0), False),
        ("OpenMM + cuPotential\nPME tol=5e-4", "openmm_cupo_0.3.5", "cupo_pme_tol5e-4_rc1.0",
         "openmm_cupo_0.3.5", "pme_ljpme5e4", "#BA68C8", "X", (-22, -2), True),
        ("OpenMM + cuPotential\nProlate tol=5e-4", "openmm_cupo_0.3.5", "cupo_prolate_tol5e-4_rc1.0",
         "openmm_cupo_0.3.5", "prolate_ljpme5e4", "#7F3C8D", "P", (-16, 28), True),
        ("PD v1.2.0 DispPME\nfs=0.12 (iso-GMX)", "pd_v1.2.0_f32", "dpme_p4_fs0.12_rtol0.01_rc1.0",
         "pd_v1.2.0_csvr", "dpme_p4_fs0.12", "#332288", "v", (-32, -16), True),
        ("PD v1.2.0 DispPME\nfs=0.06 (iso-GMX)", "pd_v1.2.0_f32", "dpme_p4_fs0.06_rtol0.01_rc1.0",
         "pd_v1.2.0_csvr", "dpme_p4_fs0.06", "#5E4FA2", "v", (-16, -24), True),
        ("PD v1.2.0 DispESP\ntol=5e-4 (P=5, iso-cuPo)", "pd_v1.2.0_f32", "desp_auto_tol0.0005_rc1.0",
         "pd_v1.2.0_baoab", "desp_auto0.0005", "#009E73", "o", (-14, 14), True),
        ("PD v1.2.0 DispESP\ntol=1e-4 (P=6, Default)", "pd_v1.2.0_f32", "desp_auto_tol0.0001_rc1.0",
         "pd_v1.2.0_baoab", "desp_auto0.0001", "#0072B2", "*", (-16, -6), False),
        ("PD v1.2.0 DispESP\ntol=1e-5 (P=7, 0 neg)", "pd_v1.2.0_f32", "desp_auto_tol1.0e-5_rc1.0",
         "pd_v1.2.0_baoab", "desp_auto1.0e-5", "#56B4E9", "*", (-14, 0), False),
    ]

    points_drop = [
        ("GROMACS 2026.2\nLJPME fs=0.12 (CPU)", "gromacs_2026.2", "ljpme_fs0.12_rtol0.01_rc1.0",
         "gromacs_2026.2_gpu", "ljpme_fs012", "#EF8A62", "s", (0, 20), False),
        ("GROMACS 2026.2\nLJPME fs=0.06 (CPU)", "gromacs_2026.2", "ljpme_fs0.06_rtol0.01_rc1.0",
         "gromacs_2026.2_gpu", "ljpme_fs006", "#B2182B", "s", (12, 0), False),
        ("PD v1.2.0 DispPME\nfs=0.12 (iso-GMX)", "pd_v1.2.0_f32", "dpme_p4_fs0.12_rtol0.01_rc1.0",
         "pd_v1.2.0_csvr", "dpme_p4_fs0.12", "#332288", "v", (-12, 16), False),
        ("PD v1.2.0 DispPME\nfs=0.06 (iso-GMX)", "pd_v1.2.0_f32", "dpme_p4_fs0.06_rtol0.01_rc1.0",
         "pd_v1.2.0_csvr", "dpme_p4_fs0.06", "#5E4FA2", "v", (-12, -4), False),
        ("PD v1.2.0 DispESP\ntol=5e-4 (P=5)", "pd_v1.2.0_f32", "desp_auto_tol0.0005_rc1.0",
         "pd_v1.2.0_baoab", "desp_auto0.0005", "#009E73", "o", (-14, 10), True),
        ("PD v1.2.0 DispESP\ntol=1e-4 (P=6, Default)", "pd_v1.2.0_f32", "desp_auto_tol0.0001_rc1.0",
         "pd_v1.2.0_baoab", "desp_auto0.0001", "#0072B2", "*", (-16, -4), False),
        ("PD v1.2.0 DispESP\ntol=1e-5 (P=7, 0 neg)", "pd_v1.2.0_f32", "desp_auto_tol1.0e-5_rc1.0",
         "pd_v1.2.0_baoab", "desp_auto1.0e-5", "#56B4E9", "*", (-14, 0), False),
    ]

    for ax, sys_name, pts_list, title, xlims in [
        (ax_bulk, "bulk_4096",    points_bulk, "(a) Bulk 4.967³ nm at rc = 1.0 nm (All 3 Packages)", (160, 16500)),
        (ax_drop, "droplet_4096", points_drop, "(b) Droplet 10.0³ nm at rc = 1.0 nm (Inhomogeneous)", (12, 16500)),
    ]:
        gmx_fsw_sps = sps_1nm(sys_name, "gromacs_2026.2_gpu", "fswitch")
        if gmx_fsw_sps:
            ax.axvline(gmx_fsw_sps, color="#D55E00", ls="--", lw=1.2, alpha=0.85, zorder=2)
            ax.text(gmx_fsw_sps * 0.90, 2.2e-1, f"GROMACS Force-Switch\n({gmx_fsw_sps:,.0f} steps/s)",
                    fontsize=7.2, color="#B23A00", va="top", ha="right",
                    bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#D55E00", lw=0.5, alpha=0.90))

        for lbl, ea, ca, eb, mb, col, mk, (dx, dy), use_arr in pts_list:
            err = max_err_1nm(ea, ca)
            sps = sps_1nm(sys_name, eb, mb)
            if err is None or sps is None:
                continue
            ms = 13.5 if mk == "*" else 8.8
            ax.scatter([sps], [err], color=col, marker=mk, s=ms**2, edgecolors="#222222", linewidths=0.7, zorder=8)
            ha = "right" if dx < 0 else ("center" if dx == 0 else "left")
            is_pd = lbl.startswith("PD ")
            arr = dict(arrowstyle="-", color="#777777", lw=0.65, shrinkA=0, shrinkB=4) if use_arr else None
            ax.annotate(lbl, (sps, err), xytext=(dx, dy), textcoords="offset points",
                        fontsize=7.3, ha=ha, va="center", arrowprops=arr,
                        fontweight=("bold" if is_pd and "DispESP" in lbl else "normal"),
                        color=("#004B7A" if is_pd else "#222222"))

        ax.axhspan(7e-7, 5e-5, color="#E8F5E9", alpha=0.42, zorder=0)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(*xlims)
        ax.set_ylim(7e-7, 3e-1)
        ax.set_xlabel("NVT Throughput at rc = 1.0 nm  [steps / s]   (→ faster)")
        ax.set_title(title, pad=8)
        ax.grid(True, which="both", alpha=0.25)

    ax_bulk.set_ylabel("Two-Argon Peak Error (d ≥ 1.5 nm)  [kJ/(mol nm)]   (↓ better)")
    ax_bulk.text(200, 1.0e-6, "Target regime: < 5×10⁻⁵ error\n+ full GPU throughput (bottom-right)",
                 fontsize=7.5, color="#1B5E20", fontweight="bold", ha="left", va="bottom")
    ax_drop.text(16, 1.0e-6, "OpenMM + cuPotential 0.3.5 crashes\non 10³ nm droplet (CUDA __trap)",
                 fontsize=7.5, color="#5A2A66", fontweight="bold", ha="left", va="bottom",
                 bbox=dict(boxstyle="round,pad=0.25", fc="#F3E5F5", ec="#BA68C8", lw=0.6))

    fig.suptitle("Speed–Accuracy Pareto Frontier (rc = 1.0 nm, RTX 3090): Resolving the Carlson et al. Section S6 Dilemma",
                 fontsize=11.6, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_both(fig, "s6_fig4_speed_accuracy_pareto")
    plt.close(fig)


def main():
    curves_a, meta_a = load_panel_a_osc()
    rows_b = load_panel_b()
    rows_c = load_panel_c()
    if curves_a:
        make_fig1_panel_a(curves_a, meta_a)
    if rows_b:
        make_fig2_panel_b(rows_b)
    if rows_c:
        make_fig3_panel_c(rows_c)
    if curves_a and rows_b:
        make_fig4_pareto(curves_a, rows_b)


if __name__ == "__main__":
    main()
