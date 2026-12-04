# Panel A (moving-atom sweep, Δd = 0.01 nm, 361 points in [0.40, 4.00] nm):
# ParticleDynamics v1.2.0 (Float32 :fixed64) recording BOTH fz1 (fixed atom 1)
# AND -fz2 (moving atom 2) to capture the full grid-phase oscillation envelope.

using CUDA
using Printf
using ParticleDynamics
using ParticleDynamics: SimulationCore, Electrostatics

CUDA.allowscalar(false)

const SC = SimulationCore
const ES = Electrostatics

const WORKDIR = get(ENV, "PD_S6_PANEL_A_OSC_DIR", "/tmp/pd-s6/panel_a_osc")
const OUTCSV  = joinpath(WORKDIR, "panel_a_osc_pd.csv")
mkpath(WORKDIR)

const C6 = 0.0062647225
const C12 = 9.847044e-6
const SIGMA = (C12 / C6)^(1 / 6)
const EPSILON = (C6 * C6) / (4.0 * C12)
const BOX = (10.0, 10.0, 20.0)
const X0 = 0.013
const Y0 = 0.017
const Z0 = -4.989
const DISTANCES = [round(0.40 + 0.01 * i; digits=4) for i in 0:360]
const CUTOFFS = [0.9, 1.0, 1.2, 1.5, 2.0, 2.5]

function exact_lj_fz(d::Float64)
    return 24.0 * EPSILON * ((SIGMA^6) / (d^7) - 2.0 * (SIGMA^12) / (d^13))
end

function eval_case(tag::String, rc::Float64, dforce::DispersionForce)
    st = build_simulation(; N=2, box=Float32.(BOX), cutoff=Float32(rc), skin=Float32(0.15),
                          cap=Int32(8), neigh_interval=1, use_neighborlist=true,
                          spatial_reorder=false, epsilon=Float32(EPSILON), sigma=Float32(SIGMA),
                          gamma=0.0f0, temperature=0.0f0, nonbonded=:lj,
                          nonbonded_backend=:cluster, force_accumulation=:fixed64,
                          precision=:f32, dt=0.002f0)
    SC.attach_dispersion!(st, dforce)
    m = ES.solver_mesh(st.dispersion)
    p = st.dispersion.spec.window.order
    minfo = "$(m[1])x$(m[2])x$(m[3])_P$(p)"

    fz1s = Vector{Float64}(undef, length(DISTANCES))
    nfz2s = Vector{Float64}(undef, length(DISTANCES))
    for (idx, d) in enumerate(DISTANCES)
        copyto!(st.rx, Float32[X0, X0])
        copyto!(st.ry, Float32[Y0, Y0])
        copyto!(st.rz, Float32[Z0, Z0 + d])
        SC.evaluate_forces_into_f!(st, false)
        fh = Array(st.fz)
        fz1s[idx]  = Float64(fh[1])
        nfz2s[idx] = -Float64(fh[2])
    end
    errs2 = [abs(nf2 - exact_lj_fz(d)) for (d, nf2) in zip(DISTANCES, nfz2s) if d >= 1.5]
    neg2  = count(((d, nf2),) -> d > rc && nf2 < 0, zip(DISTANCES, nfz2s))
    @printf("PD v1.2.0 %-32s | max|err_atom2|(d>=1.5)=%.3e | neg=%3d | %s\n", tag, maximum(errs2), neg2, minfo)
    flush(stdout)
    st = nothing; GC.gc(); CUDA.reclaim()
    return fz1s, nfz2s, minfo
end

function main()
    rows = NamedTuple[]
    # 1. DispersionESP auto-mesh (tol=5e-4, 1e-4 default, 1e-5)
    for tol in (5e-4, 1e-4, 1e-5)
        for rc in CUTOFFS
            df = DispersionESP(real_cutoff=rc, tolerance=tol)
            tag = "desp_auto_tol$(tol)_rc$(rc)"
            f1s, nf2s, minfo = eval_case(tag, rc, df)
            for (d, f1, nf2) in zip(DISTANCES, f1s, nf2s)
                push!(rows, (engine="pd_v1.2.0_f32", case=tag, method="DispersionESP_auto",
                             rc=rc, fs=0.0, rtol=tol, mesh=minfo, d=d, f1=f1, nf2=nf2))
            end
        end
    end
    # 2. DispersionPME P=4 matched to GROMACS (fs=0.12 & 0.06, rtol=0.01) for exact cross-check
    for (fs, mesh) in ((0.12, (84, 84, 168)), (0.06, (168, 168, 336)))
        for rc in CUTOFFS
            df = DispersionPME(real_cutoff=rc, real_space_tolerance=0.01, mesh=mesh, order=4)
            tag = "dpme_p4_fs$(fs)_rtol0.01_rc$(rc)"
            f1s, nf2s, minfo = eval_case(tag, rc, df)
            for (d, f1, nf2) in zip(DISTANCES, f1s, nf2s)
                push!(rows, (engine="pd_v1.2.0_f32", case=tag, method="DispersionPME_P4",
                             rc=rc, fs=fs, rtol=0.01, mesh=minfo, d=d, f1=f1, nf2=nf2))
            end
        end
    end

    open(OUTCSV, "w") do io
        println(io, "engine,case,method,rc_nm,fs_nm,rtol,mesh_info,d_nm,fz1_fixed,neg_fz2_moving")
        for r in rows
            @printf(io, "%s,%s,%s,%.4f,%.4f,%.6g,%s,%.4f,%.12e,%.12e\n",
                    r.engine, r.case, r.method, r.rc, r.fs, r.rtol, r.mesh, r.d, r.f1, r.nf2)
        end
    end
    println("Wrote $(length(rows)) rows to $OUTCSV")
end

main()
