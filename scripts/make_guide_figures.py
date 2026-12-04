#!/usr/bin/env python3
"""
Generate two high-contrast scientific figures for the ParticleDynamics v1.2.0
long-range 1/r^6 dispersion settings guide directly from:
  - results/guide_force_curves.csv
  - results/guide_force_summary.csv
  - results/guide_throughput.csv

All throughput values are reported in steps/s.

Usage:
    python3 scripts/make_guide_figures.py
"""
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RES  = ROOT / "results"
FIGS = ROOT / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

# Colorblind-safe scientific palette
C_P5   = "#94A3B8"   # DispersionESP tol=1e-3 (P=5) - slate
C_P6   = "#0284C7"   # DispersionESP tol=1e-4 (P=6, default) - ocean blue
C_P7   = "#0B3C5D"   # DispersionESP tol=1e-5 (P=7) - deep navy
C_P8   = "#009E73"   # DispersionESP tol=3e-6 (P=8) - teal-green
C_PME1 = "#EA580C"   # DispersionPME h=0.12 (GROMACS default) - orange-red
C_PME2 = "#B91C1C"   # DispersionPME h=0.06 (GROMACS refined) - crimson

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.6,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.8,
    "axes.edgecolor": "#94A3B8",
    "axes.linewidth": 0.85,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.2,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
})


def load_csv(name):
    with open(RES / name, newline="") as f:
        return list(csv.DictReader(f))


def make_fig1():
    """
    Fig 1 (2 panels):
      (a) Worst-case relative 1/r^6 force error vs pair separation r (rc = 1.00 nm, Float32)
          for 4 DispersionESP order tiers (P=5..8) vs 2 DispersionPME (GROMACS-style) grids.
      (b) Universal dimensionless horizon collapse R_acc(5%)/r_c across cutoffs
          (r_c = 0.70..1.20 nm) vs DispersionESP tolerance/order, with Float64 check.
    """
    curves = load_csv("guide_force_curves.csv")
    summary = load_csv("guide_force_summary.csv")

    by_curve = defaultdict(list)
    for r in curves:
        by_curve[(r["precision"], r["tag"])].append(r)

    fig, (axA, axB) = plt.subplots(
        1, 2, figsize=(11.2, 4.15), gridspec_kw={"width_ratios": [1.18, 1.0]}
    )

    # ---- Panel (a): Relative error vs distance at rc = 1.00 nm ----
    specs = [
        ("f32", "dpme_p4_fs0.12_rt0.01_rc1.00", "DispersionPME (h=0.12 nm, P=4)", C_PME1, "--", 1.7),
        ("f32", "dpme_p4_fs0.06_rt0.01_rc1.00", "DispersionPME (h=0.06 nm, P=4)", C_PME2, ":",  1.9),
        ("f32", "desp_rc1.00_tol1e-03",         "DispersionESP tol=1e-3 (P=5)",   C_P5,   "-",  1.6),
        ("f32", "desp_rc1.00_tol1e-04",         "DispersionESP tol=1e-4 (P=6, default)", C_P6, "-", 2.3),
        ("f32", "desp_rc1.00_tol1e-05",         "DispersionESP tol=1e-5 (P=7)",   C_P7,   "-",  2.2),
        ("f32", "desp_rc1.00_tol3e-06",         "DispersionESP tol=3e-6 (P=8)",   C_P8,   "-",  2.1),
    ]

    axA.axhspan(100.0, 2e5, color="#FEF2F2", alpha=0.65, zorder=0)
    axA.axhline(100.0, color="#DC2626", ls="-.", lw=0.95, alpha=0.8, zorder=1)
    axA.axhline(5.0,   color="#334155", ls="--", lw=0.9,  alpha=0.75, zorder=1)
    axA.axhline(1.0,   color="#64748B", ls=":",  lw=0.85, alpha=0.7, zorder=1)

    for prec, tag, lbl, col, ls, lw in specs:
        rows = sorted(by_curve[(prec, tag)], key=lambda x: float(x["d_nm"]))
        ds = np.array([float(r["d_nm"]) for r in rows])
        re_raw = np.array([float(r["max_rel_err"]) * 100.0 for r in rows])
        re_cum = np.maximum.accumulate(re_raw)
        axA.semilogy(ds, re_cum, color=col, ls=ls, lw=lw, label=lbl, zorder=3)

    axA.text(3.96, 145.0, "100% (repulsive sign flips)", ha="right", va="bottom",
             fontsize=7.1, color="#B91C1C", fontweight="bold")
    axA.text(3.96, 5.8, "5% target", ha="right", va="bottom",
             fontsize=7.2, color="#334155", fontweight="bold")
    axA.text(3.96, 1.18, "1% target", ha="right", va="bottom",
             fontsize=7.1, color="#475569")

    # Power-law slope guide in open lower-right whitespace
    d_ref = np.array([2.90, 3.80])
    y_ref = 0.018 * (d_ref / 2.90) ** 7
    axA.semilogy(d_ref, y_ref, color="#334155", lw=1.2, ls="-", alpha=0.8, zorder=2)
    axA.text(3.45, 0.032, r"slope $\propto (r/r_c)^7$", fontsize=7.6, color="#334155",
             ha="center", va="top", fontweight="bold")

    axA.set_xlim(1.00, 4.00)
    axA.set_ylim(8e-3, 1.5e5)
    axA.set_xlabel(r"Pair separation $r$ (nm)  [at $r_c = 1.00\ \mathrm{nm}$, worst of 8 grid phases]")
    axA.set_ylabel(r"Cumulative max relative error $\varepsilon_{\mathrm{rel}}(r)$ (%)")
    axA.set_title(r"(a) Long-Range $1/r^6$ Relative Force Error vs. Distance ($r_c = 1.00\ \mathrm{nm}$)")
    axA.grid(True, which="major", alpha=0.25, zorder=0)
    axA.spines["top"].set_visible(False)
    axA.spines["right"].set_visible(False)
    axA.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1",
               framealpha=0.96, handlelength=2.2)

    # ---- Panel (b): Universal dimensionless horizon R_acc(5%) / r_c ----
    tols_order = [1e-3, 5e-4, 1e-4, 1e-5, 3e-6]
    x_pos = np.arange(len(tols_order))
    x_lbls = [
        "1e-3\n(P=5)",
        "5e-4\n(P=5)",
        "1e-4\n(P=6, def.)",
        "1e-5\n(P=7)",
        "3e-6\n(P=8)",
    ]

    by_sum = {(r["precision"], r["method"], float(r["rc_nm"]), float(r["tol"])): r for r in summary}
    by_tag = {(r["precision"], r["tag"]): r for r in summary}

    rc_styles = [
        (0.70, "o", "#38BDF8", r"$r_c = 0.70\ \mathrm{nm}$"),
        (0.85, "s", "#0284C7", r"$r_c = 0.85\ \mathrm{nm}$"),
        (1.00, "D", "#0B3C5D", r"$r_c = 1.00\ \mathrm{nm}$"),
        (1.20, "^", "#009E73", r"$r_c = 1.20\ \mathrm{nm}$"),
    ]
    for rc, mk, col, lbl in rc_styles:
        ys = [float(by_sum[("f32", "DispersionESP", rc, t)]["R_acc_5pct_nm"]) / rc for t in tols_order]
        axB.plot(x_pos, ys, marker=mk, ms=6.0, lw=1.6, color=col, label=lbl, alpha=0.92, zorder=3)

    ys_f64 = [float(by_sum[("f64", "DispersionESP", 1.00, t)]["R_acc_5pct_nm"]) / 1.00 for t in tols_order]
    axB.plot(x_pos, ys_f64, marker="o", ms=9.5, mfc="none", mec="#DC2626", mew=1.5, ls="none",
             label=r"Float64 check ($r_c=1.00\ \mathrm{nm}$)", zorder=5)

    r5_pme06 = float(by_tag[("f32", "dpme_p4_fs0.06_rt0.01_rc1.00")]["R_acc_5pct_nm"]) / 1.00
    axB.axhline(r5_pme06, color=C_PME2, ls=":", lw=1.4, zorder=2)
    axB.text(4.28, r5_pme06 + 0.06, r"PME $h=0.06\ \mathrm{nm}$ ($1.16\,r_c$)",
             ha="right", va="bottom", fontsize=7.2, color=C_PME2, fontweight="bold")

    for i, t in enumerate(tols_order):
        vals = [float(by_sum[("f32", "DispersionESP", rc, t)]["R_acc_5pct_nm"]) / rc for rc, _, _, _ in rc_styles]
        m = float(np.mean(vals))
        y_top = max(max(vals), ys_f64[i])
        axB.text(i, y_top + 0.14, f"{m:.2f}×", ha="center", va="bottom",
                 fontsize=7.8, fontweight="bold", color="#0B3C5D")

    axB.set_xticks(x_pos)
    axB.set_xticklabels(x_lbls)
    axB.set_xlim(-0.35, 4.35)
    axB.set_ylim(0.85, 4.25)
    axB.set_xlabel("DispersionESP tolerance & B₂*g window order $P$")
    axB.set_ylabel(r"Normalized 5%-accurate horizon  $R_{\mathrm{acc}}(5\%) / r_c$")
    axB.set_title(r"(b) Universal Horizon Scaling & Float32/Float64 Parity")
    axB.grid(True, axis="y", alpha=0.28, zorder=0)
    axB.spines["top"].set_visible(False)
    axB.spines["right"].set_visible(False)
    axB.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1",
               framealpha=0.96, fontsize=7.1)

    fig.tight_layout(w_pad=2.2)
    for ext in ("pdf", "png"):
        out = FIGS / f"guide_fig1_error_and_scaling.{ext}"
        fig.savefig(out, bbox_inches="tight")
        print("Saved", out)
    plt.close(fig)


def make_fig2():
    """
    Fig 2 (2 panels): Speed-vs-Accurate-Horizon Pareto Frontier (in steps/s)
      (a) Interfacial planar slab (2,700 SPC/E waters, 4.5x4.5x16 nm)
      (b) Bulk liquid (4,096 waters, 4.967^3 nm) & Vacuum droplet (4,096 waters, 10^3 nm)
    """
    summary = load_csv("guide_force_summary.csv")
    tp_rows = load_csv("guide_throughput.csv")

    f32 = {r["tag"]: r for r in summary if r["precision"] == "f32"}
    tp  = {(r["system"], r["tag"]): float(r["steps_per_s"]) for r in tp_rows}

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(11.2, 4.35))

    rc_list = [0.70, 0.85, 1.00, 1.20, 1.50]
    rc_colors = {
        0.70: "#38BDF8",
        0.85: "#0284C7",
        1.00: "#0B3C5D",
        1.20: "#009E73",
        1.50: "#7C3AED",
    }
    rc_markers = {0.70: "o", 0.85: "s", 1.00: "D", 1.20: "^", 1.50: "P"}
    keep_tols = [1e-3, 1e-4, 1e-5, 3e-6]

    def pareto_front(pts):
        s = sorted(pts, key=lambda p: (-p[0], -p[1]))
        front, best_y = [], -1.0
        for p in s:
            if p[1] > best_y:
                front.append(p)
                best_y = p[1]
        return sorted(front, key=lambda p: p[0])

    # ---- Panel (a): Planar Slab (2,700 waters, 4.5x4.5x16 nm) ----
    slab_pts = []
    for rc in rc_list:
        xs, ys = [], []
        for tol in keep_tols:
            tag = f"desp_rc{rc:.2f}_tol{tol:.0e}"
            x = float(f32[tag]["R_acc_5pct_nm"])
            y = tp[("slab_2700", tag)]
            xs.append(x); ys.append(y)
            slab_pts.append((x, y, tag))
        axL.plot(xs, ys, marker=rc_markers[rc], ms=6.0, lw=1.45, color=rc_colors[rc],
                 alpha=0.88, label=rf"ESP $r_c={rc:.2f}\ \mathrm{{nm}}$", zorder=3)

    pf_slab = pareto_front(slab_pts)
    axL.plot([p[0] for p in pf_slab], [p[1] for p in pf_slab],
             color="#0B3C5D", lw=2.6, ls="-", alpha=0.22, zorder=2)

    pme_slab = [
        ("dpme_p4_fs0.12_rt0.01_rc1.00", "GPU PME h=0.12 (rc=1.0)", C_PME1, "v", (8, -14)),
        ("dpme_p4_fs0.06_rt0.01_rc1.00", "GPU PME h=0.06 (rc=1.0)", C_PME2, "X", (8, 8)),
        ("dpme_p4_fs0.06_rt0.01_rc1.50", "GPU PME h=0.06 (rc=1.5)", C_PME2, "X", (8, -10)),
    ]
    for tag, lbl, col, mk, offset in pme_slab:
        x = float(f32[tag]["R_acc_5pct_nm"])
        y = tp[("slab_2700", tag)]
        axL.scatter([x], [y], marker=mk, s=66, color=col, edgecolor="white", lw=0.7, zorder=5)
        axL.annotate(lbl, (x, y), xytext=offset, textcoords="offset points",
                     fontsize=7.0, color=col, fontweight="bold",
                     bbox=dict(facecolor="white", alpha=0.82, edgecolor="none", pad=0.8))

    # Reference lines in steps/s
    fs_slab = tp[("slab_2700", "fswitch_rc1.00_tol5e-4")]
    axL.axhline(fs_slab, color="#475569", ls="--", lw=1.05, alpha=0.75, zorder=1)
    axL.text(4.14, fs_slab - 180, f"Truncated fswitch rc=1.0 ({fs_slab:,.0f} steps/s)",
             ha="right", va="top", fontsize=7.0, color="#475569")

    gmx_slab_sps = 95.7 / 0.1728  # 553.8 steps/s at dt=2 fs
    axL.axhline(gmx_slab_sps, color="#B91C1C", ls="-.", lw=1.1, alpha=0.82, zorder=1)
    axL.text(4.14, gmx_slab_sps + 180, f"GROMACS LJPME slab ({gmx_slab_sps:.0f} steps/s, R5%=1.0 nm)",
             ha="right", va="bottom", fontsize=7.0, color="#B91C1C", fontweight="bold")

    slab_callouts = [
        ("desp_rc0.70_tol1e-03", "0.70 / 1e-3", (8, 10)),
        ("desp_rc0.85_tol1e-04", "0.85 / 1e-4", (4, 14)),
        ("desp_rc1.00_tol1e-04", "1.00 / 1e-4\n(default)", (-48, -42)),
        ("desp_rc1.20_tol1e-04", "1.20 / 1e-4\n(sweet spot)", (14, -4)),
        ("desp_rc1.20_tol3e-06", "1.20 / 3e-6\n(R5%=4.0 nm)", (-70, -28)),
    ]
    for tag, txt, off in slab_callouts:
        x = float(f32[tag]["R_acc_5pct_nm"])
        y = tp[("slab_2700", tag)]
        axL.annotate(txt, (x, y), xytext=off, textcoords="offset points",
                     fontsize=7.0, fontweight="bold", color="#0F172A",
                     arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.65))

    axL.set_xlim(0.80, 4.20)
    axL.set_ylim(0, 13400)
    axL.set_xlabel(r"5%-accurate dispersion force horizon $R_{\mathrm{acc}}(5\%)$ (nm)   [$\geq 4.0$ = scan limit]")
    axL.set_ylabel("GPU throughput on RTX 3090 (steps/s)")
    axL.set_title("(a) Planar Water Slab (2,700 SPC/E, 4.5×4.5×16 nm)")
    axL.grid(True, alpha=0.25, zorder=0)
    axL.spines["top"].set_visible(False)
    axL.spines["right"].set_visible(False)
    axL.legend(loc="upper right", frameon=True, facecolor="white",
               edgecolor="#CBD5E1", framealpha=0.96, fontsize=6.9, ncol=2)

    # ---- Panel (b): Bulk (4,096) & Vacuum Droplet (4,096, 10^3 nm) Pareto Frontiers ----
    bulk_pts, drop_pts = [], []
    for rc in rc_list:
        for tol in keep_tols:
            tag = f"desp_rc{rc:.2f}_tol{tol:.0e}"
            x = float(f32[tag]["R_acc_5pct_nm"])
            bulk_pts.append((x, tp[("bulk_4096", tag)], tag))
            drop_pts.append((x, tp[("droplet_4096", tag)], tag))

    pf_bulk = pareto_front(bulk_pts)
    pf_drop = pareto_front(drop_pts)

    axR.scatter([p[0] for p in bulk_pts], [p[1] for p in bulk_pts],
                s=20, color="#0072B2", alpha=0.20, zorder=2)
    axR.scatter([p[0] for p in drop_pts], [p[1] for p in drop_pts],
                s=20, marker="s", color="#009E73", alpha=0.20, zorder=2)

    axR.plot([p[0] for p in pf_bulk], [p[1] for p in pf_bulk],
             color="#0072B2", lw=2.3, marker="o", ms=6.2,
             label="Bulk 4,096 water (ESP Pareto front)", zorder=4)
    axR.plot([p[0] for p in pf_drop], [p[1] for p in pf_drop],
             color="#009E73", lw=2.3, ls="--", marker="s", ms=5.8,
             label=r"Vacuum droplet $10^3\ \mathrm{nm}^3$ (ESP Pareto front)", zorder=4)

    for sys_k, col, mk, lbl, off in [
        ("bulk_4096",    C_PME2, "X", "GPU PME h=0.06\n(bulk)",    (8, -18)),
        ("droplet_4096", C_PME2, "X", "GPU PME h=0.06 (droplet)", (10, -3)),
    ]:
        tag = "dpme_p4_fs0.06_rt0.01_rc1.00"
        x = float(f32[tag]["R_acc_5pct_nm"])
        y = tp[(sys_k, tag)]
        axR.scatter([x], [y], marker=mk, s=70, color=col, edgecolor="white", lw=0.7, zorder=5)
        axR.annotate(lbl, (x, y), xytext=off, textcoords="offset points",
                     fontsize=7.0, color=col, fontweight="bold",
                     bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=0.8))

    fs_bulk = tp[("bulk_4096", "fswitch_rc1.00_tol5e-4")]
    axR.axhline(fs_bulk, color="#475569", ls="--", lw=1.05, alpha=0.72, zorder=1)
    axR.text(4.14, fs_bulk + 180, f"Truncated fswitch bulk ({fs_bulk:,.0f} steps/s)",
             ha="right", va="bottom", fontsize=7.0, color="#475569")

    gmx_drop_12 = 51.8 / 0.1728  # 299.8 steps/s
    gmx_drop_06 = 3.38 / 0.1728  # 19.6 steps/s
    axR.axhline(gmx_drop_12, color="#B91C1C", ls="-.", lw=1.05, alpha=0.8, zorder=1)
    axR.text(4.14, gmx_drop_12 + 180,
             f"GROMACS LJPME droplet: {gmx_drop_12:.0f} steps/s (h=0.12) / {gmx_drop_06:.0f} steps/s (h=0.06)",
             ha="right", va="bottom", fontsize=6.8, color="#B91C1C", fontweight="bold")

    for tag, sys_k, txt, off in [
        ("desp_rc0.85_tol1e-04", "bulk_4096",    "0.85 / 1e-4", (4, 16)),
        ("desp_rc1.00_tol1e-04", "bulk_4096",    "1.00 / 1e-4\n(8,238 st/s)", (16, -2)),
        ("desp_rc1.00_tol1e-04", "droplet_4096", "1.00 / 1e-4\n(6,608 st/s)", (4, -38)),
        ("desp_rc1.50_tol1e-04", "droplet_4096", "1.50 / 1e-4\n(6,390 st/s)", (-14, 18)),
        ("desp_rc1.20_tol3e-06", "droplet_4096", "1.20 / 3e-6", (-52, -26)),
    ]:
        x = float(f32[tag]["R_acc_5pct_nm"])
        y = tp[(sys_k, tag)]
        axR.annotate(txt, (x, y), xytext=off, textcoords="offset points",
                     fontsize=7.0, fontweight="bold", color="#0F172A",
                     arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.65))

    axR.set_xlim(0.80, 4.20)
    axR.set_ylim(0, 13400)
    axR.set_xlabel(r"5%-accurate dispersion force horizon $R_{\mathrm{acc}}(5\%)$ (nm)")
    axR.set_ylabel("GPU throughput on RTX 3090 (steps/s)")
    axR.set_title(r"(b) Bulk Liquid & Vacuum Droplet (4,096 SPC/E Waters)")
    axR.grid(True, alpha=0.25, zorder=0)
    axR.spines["top"].set_visible(False)
    axR.spines["right"].set_visible(False)
    axR.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1",
               framealpha=0.96, fontsize=7.1)

    fig.tight_layout(w_pad=2.2)
    for ext in ("pdf", "png"):
        out = FIGS / f"guide_fig2_pareto_throughput.{ext}"
        fig.savefig(out, bbox_inches="tight")
        print("Saved", out)
    plt.close(fig)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
