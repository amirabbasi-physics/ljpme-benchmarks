#!/usr/bin/env julia
# Phase-invariant two-particle long-range 1/r^6 dispersion force-error sweep
# for ParticleDynamics v1.0.5 (DispersionESP across rc & tolerance, plus
# DispersionPME GROMACS-style reference grids) in both Float32 (:fixed64)
# and Float64.
#
# Key methodological design:
#   1. Exact reference is the periodic Float64 1/r^6 dispersion lattice sum
#      F_{6,exact}^{PBC}(d) summed over images n in [-4, 4]^3 inside the
#      10 x 10 x 20 nm box (eliminating finite-box periodic-image bias and
#      short-range C12/r^12 truncation artifacts for d > rc).
#   2. At every pair separation d in [rc + 0.02, 4.00] nm (step 0.02 nm),
#      both atoms are rigidly translated across M = 8 uniform sub-grid phases
#      delta_m = (m/8)*h_z (m = 0..7) so worst-case mesh aliasing and
#      single-atom self-force oscillations are captured completely without
#      phase luck.
#
# Outputs:
#   - guide_force_summary.csv : worst-case max relative error eps_rel(R_max),
#       accurate force horizons R_acc(1%, 5%, 10%), repulsion-free horizon R_att,
#       and max absolute error for every (method, precision, rc, tol).
#   - guide_force_curves.csv  : phase-maximized relative & absolute error profiles
#       and worst-case signed force min_m F_z^(m)(d) vs separation d.
#
# Usage:
#     julia --project=/path/to/ParticleDynamics scripts/guide_force_error_sweep.jl [out_dir]

using CUDA
using Printf
using ParticleDynamics
using ParticleDynamics: SimulationCore, Electrostatics

CUDA.allowscalar(false)

const SC = SimulationCore
const ES = Electrostatics

const OUTDIR = length(ARGS) >= 1 ? ARGS[1] : "/tmp/pd-disp-guide/out"
mkpath(OUTDIR)

# Carlson et al. (JPCL 2024, SI Fig. S5a) Argon LJ parameters
const C6      = 0.0062647225       # kJ mol^-1 nm^6
const C12     = 9.847044e-6        # kJ mol^-1 nm^12
const SIGMA   = (C12 / C6)^(1 / 6)
const EPSILON = (C6 * C6) / (4.0 * C12)

const BOX = (10.0, 10.0, 20.0)
const X0 = 0.013
const Y0 = 0.017
const Z0 = -4.989

# Pair separations from 0.72 to 4.00 nm (step 0.02 nm, 165 separations)
const DISTANCES = [round(0.72 + 0.02 * i; digits=4) for i in 0:164]
const N_PHASES  = 8
const RMAX_GRID = [1.5, 2.0, 2.5, 3.0, 3.5, 4.0]

# Exact Float64 periodic lattice-sum 1/r^6 dispersion force on atom 1 along +z
# (positive = attractive pull toward atom 2 at +d).
function exact_pbc_disp6_fz(d::Float64; Lx::Float64=BOX[1], Ly::Float64=BOX[2], Lz::Float64=BOX[3], nimg::Int=4)
    fz = 0.0
    for nx in -nimg:nimg
        dx = nx * Lx
        dx2 = dx * dx
        for ny in -nimg:nimg
            dy = ny * Ly
            dxy2 = dx2 + dy * dy
            for nz in -nimg:nimg
                dz = d + nz * Lz
                r2 = dxy2 + dz * dz
                r2 == 0.0 && continue
                inv_r2 = 1.0 / r2
                inv_r8 = inv_r2 * inv_r2 * inv_r2 * inv_r2
                fz += 6.0 * C6 * inv_r8 * dz
            end
        end
    end
    return fz
end

function compute_metrics(dists::Vector{Float64}, max_abs::Vector{Float64},
                         min_fz::Vector{Float64}, fref::Vector{Float64}, rc::Float64)
    # Strictly outside cutoff (d >= rc + 0.015 nm) where only reciprocal 1/r^6 acts
    tail_idx = findall(d -> d >= rc + 0.015, dists)
    eps_at = Dict{Float64,Float64}()
    for Rmax in RMAX_GRID
        idxs = [i for i in tail_idx if dists[i] <= Rmax + 1e-9]
        eps_at[Rmax] = isempty(idxs) ? NaN : maximum(max_abs[i] / abs(fref[i]) for i in idxs)
    end

    # Largest distance R in [rc, 4.0] where phase-worst relative error <= tau for all d in (rc, R]
    function horizon_for(tau::Float64)
        last_ok = rc
        for i in tail_idx
            rel = max_abs[i] / abs(fref[i])
            if rel <= tau
                last_ok = dists[i]
            else
                return last_ok
            end
        end
        return last_ok
    end

    # Largest distance R in [rc, 4.0] where worst-case force stays strictly attractive (min_fz > 0)
    r_att = rc
    n_flip_dists = count(i -> min_fz[i] <= 0.0, tail_idx)
    for i in tail_idx
        if min_fz[i] > 0.0
            r_att = dists[i]
        else
            break
        end
    end

    idx15 = findall(d -> d >= max(1.5, rc + 0.015) - 1e-9, dists)
    max_abs_15 = isempty(idx15) ? NaN : maximum(max_abs[i] for i in idx15)
    rms_abs_15 = isempty(idx15) ? NaN : sqrt(sum(max_abs[i]^2 for i in idx15) / length(idx15))

    return (
        eps_15 = eps_at[1.5], eps_20 = eps_at[2.0], eps_25 = eps_at[2.5],
        eps_30 = eps_at[3.0], eps_35 = eps_at[3.5], eps_40 = eps_at[4.0],
        r_acc_1pct  = horizon_for(0.01),
        r_acc_5pct  = horizon_for(0.05),
        r_acc_10pct = horizon_for(0.10),
        r_att       = r_att,
        n_flip_dists = n_flip_dists,
        max_abs_15  = max_abs_15,
        rms_abs_15  = rms_abs_15,
    )
end

function eval_case(::Type{T}, tag::String, method::String, rc::Float64,
                   tol::Float64, fs_req::Float64, dforce::DispersionForce,
                   fref::Vector{Float64}; force_accum::Symbol=:fixed64) where {T}
    fa = (T === Float32 ? force_accum : :auto)
    st = build_simulation(; N=2, box=T.(BOX), cutoff=T(rc), skin=T(0.15),
                          cap=Int32(8), neigh_interval=1, use_neighborlist=true,
                          spatial_reorder=false, epsilon=T(EPSILON), sigma=T(SIGMA),
                          gamma=T(0.0), temperature=T(0.0), nonbonded=:lj,
                          nonbonded_backend=:cluster,
                          force_accumulation=fa,
                          precision=(T === Float32 ? :f32 : :f64), dt=T(0.002))
    SC.attach_dispersion!(st, dforce)
    m = ES.solver_mesh(st.dispersion)
    p_ord = st.dispersion.spec.window.order
    hx = BOX[1] / m[1]
    hz = BOX[3] / m[3]

    nd = length(DISTANCES)
    max_abs = fill(NaN, nd)
    min_fz  = fill(NaN, nd)
    max_fz  = fill(NaN, nd)

    rx_buf = Vector{T}(undef, 2)
    ry_buf = Vector{T}(undef, 2)
    rz_buf = Vector{T}(undef, 2)
    rx_buf .= T(X0)
    ry_buf .= T(Y0)
    copyto!(st.rx, rx_buf)
    copyto!(st.ry, ry_buf)

    for (idx, d) in enumerate(DISTANCES)
        d < rc + 0.015 && continue
        fr = fref[idx]
        worst_err = 0.0
        lo_f = Inf
        hi_f = -Inf
        for p in 0:(N_PHASES - 1)
            z1 = Z0 + (p / N_PHASES) * hz
            rz_buf[1] = T(z1)
            rz_buf[2] = T(z1 + d)
            copyto!(st.rz, rz_buf)
            SC.evaluate_forces_into_f!(st, false)
            fz1 = Float64(Array(st.fz)[1])
            err = abs(fz1 - fr)
            if err > worst_err
                worst_err = err
            end
            if fz1 < lo_f
                lo_f = fz1
            end
            if fz1 > hi_f
                hi_f = fz1
            end
        end
        max_abs[idx] = worst_err
        min_fz[idx]  = lo_f
        max_fz[idx]  = hi_f
    end

    met = compute_metrics(DISTANCES, max_abs, min_fz, fref, rc)
    @printf("%-6s %-26s rc=%.2f P=%d h=%.3f (%3dx%3dx%3d) | R1%%=%4.2f R5%%=%4.2f R10%%=%4.2f Ratt=%4.2f | eps2.5=%8.2e maxdF15=%8.2e\n",
            string(T), tag, rc, p_ord, hx, m[1], m[2], m[3],
            met.r_acc_1pct, met.r_acc_5pct, met.r_acc_10pct, met.r_att, met.eps_25, met.max_abs_15)
    flush(stdout)

    st = nothing; GC.gc(); CUDA.reclaim()
    return (
        precision = (T === Float32 ? "f32" : "f64"),
        tag = tag, method = method, rc = rc, tol = tol, fs_req = fs_req,
        order = p_ord, mesh = "$(m[1])x$(m[2])x$(m[3])", h_eff = hx,
        met = met, max_abs = max_abs, min_fz = min_fz, max_fz = max_fz,
    )
end

function main()
    fref = [exact_pbc_disp6_fz(d) for d in DISTANCES]

    # Reference check: Float64 DispersionESP(tol=1e-8) vs exact periodic 1/r^6 sum
    chk = eval_case(Float64, "sanity_esp_tol1e-8", "DispersionESP", 1.0, 1e-8, 0.0,
                    DispersionESP(real_cutoff=1.0, tolerance=1e-8), fref)
    @printf("Reference sanity check (Float64 ESP tol=1e-8 vs exact 1/r^6 PBC sum): max_abs(d>=1.5)=%.3e, eps(4.0nm)=%.3e\n\n",
            chk.met.max_abs_15, chk.met.eps_40)

    esp_cutoffs = [0.70, 0.85, 1.00, 1.20, 1.50]
    esp_tols    = [1e-3, 5e-4, 2e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6]

    results = Any[]

    # 1. DispersionESP in Float32 (production GPU :fixed64) across all 5 cutoffs x 8 tolerances
    for rc in esp_cutoffs
        for tol in esp_tols
            df = DispersionESP(real_cutoff=rc, tolerance=tol)
            tag = @sprintf("desp_rc%.2f_tol%.0e", rc, tol)
            push!(results, eval_case(Float32, tag, "DispersionESP", rc, tol, 0.0, df, fref))
        end
    end

    # 2. DispersionESP in Float64 at rc = 0.70, 1.00, 1.50 nm (exposes Float32 arithmetic floor)
    for rc in (0.70, 1.00, 1.50)
        for tol in esp_tols
            df = DispersionESP(real_cutoff=rc, tolerance=tol)
            tag = @sprintf("desp_rc%.2f_tol%.0e", rc, tol)
            push!(results, eval_case(Float64, tag, "DispersionESP", rc, tol, 0.0, df, fref))
        end
    end

    # 3. DispersionPME (GROMACS-style B-spline reference) in Float32
    pme_presets = [
        ("dpme_p4_fs0.12_rt0.01",  4, 0.12, 0.01),
        ("dpme_p4_fs0.10_rt0.001", 4, 0.10, 0.001),
        ("dpme_p4_fs0.06_rt0.01",  4, 0.06, 0.01),
        ("dpme_p5_fs0.10_rt0.001", 5, 0.10, 0.001),
    ]
    for rc in (0.90, 1.00, 1.20, 1.50)
        for (pname, ord, fs, rtol) in pme_presets
            df = DispersionPME(real_cutoff=rc, real_space_tolerance=rtol, mesh_spacing=fs, order=ord)
            tag = @sprintf("%s_rc%.2f", pname, rc)
            push!(results, eval_case(Float32, tag, "DispersionPME", rc, rtol, fs, df, fref))
        end
    end

    sum_path = joinpath(OUTDIR, "guide_force_summary.csv")
    open(sum_path, "w") do io
        println(io, "precision,tag,method,rc_nm,tol,fs_req_nm,order,mesh,h_eff_nm," *
                    "eps_rel_1.5,eps_rel_2.0,eps_rel_2.5,eps_rel_3.0,eps_rel_3.5,eps_rel_4.0," *
                    "R_acc_1pct_nm,R_acc_5pct_nm,R_acc_10pct_nm,R_att_nm,n_flip_dists,max_abs_dF_1.5,rms_abs_dF_1.5")
        for r in results
            m = r.met
            @printf(io, "%s,%s,%s,%.2f,%.6g,%.3f,%d,%s,%.4f,%.6e,%.6e,%.6e,%.6e,%.6e,%.6e,%.4f,%.4f,%.4f,%.4f,%d,%.6e,%.6e\n",
                    r.precision, r.tag, r.method, r.rc, r.tol, r.fs_req, r.order, r.mesh, r.h_eff,
                    m.eps_15, m.eps_20, m.eps_25, m.eps_30, m.eps_35, m.eps_40,
                    m.r_acc_1pct, m.r_acc_5pct, m.r_acc_10pct, m.r_att, m.n_flip_dists, m.max_abs_15, m.rms_abs_15)
        end
    end
    println("Wrote $(length(results)) rows to $sum_path")

    curve_path = joinpath(OUTDIR, "guide_force_curves.csv")
    open(curve_path, "w") do io
        println(io, "precision,tag,method,rc_nm,tol,order,d_nm,fz_exact_pbc,min_fz,max_fz,max_abs_err,max_rel_err")
        for r in results
            keep = (abs(r.rc - 1.00) < 1e-6) ||
                   (r.precision == "f32" && r.method == "DispersionESP" && r.tol in (5e-4, 1e-4, 3e-5, 1e-5, 3e-6))
            keep || continue
            for (d, ae, lo, hi, fr) in zip(DISTANCES, r.max_abs, r.min_fz, r.max_fz, fref)
                isnan(ae) && continue
                re = ae / abs(fr)
                @printf(io, "%s,%s,%s,%.2f,%.6g,%d,%.4f,%.10e,%.10e,%.10e,%.6e,%.6e\n",
                        r.precision, r.tag, r.method, r.rc, r.tol, r.order, d, fr, lo, hi, ae, re)
            end
        end
    end
    println("Wrote dense curves to $curve_path")
end

main()
