# Panel A (Carlson et al. JPCL 2024 SI Fig. S5a): Two neutral Argon atoms in
# vacuum (10 x 10 x 20 nm box) evaluated with ParticleDynamics v1.2.0
# (DispersionESP & DispersionPME in Float32 and Float64).

using CUDA
using Printf
using ParticleDynamics
using ParticleDynamics: SimulationCore, Electrostatics, Workflow

CUDA.allowscalar(false)

const SC = SimulationCore
const ES = Electrostatics
const WF = Workflow

const WORKDIR = get(ENV, "PD_S6_PANEL_A_DIR", "/tmp/pd-s6/panel_a")
const OUTCSV  = joinpath(WORKDIR, "panel_a_pd.csv")
mkpath(WORKDIR)
const C6 = 0.0062647225
const C12 = 9.847044e-6
const SIGMA = (C12 / C6)^(1 / 6)
const EPSILON = (C6 * C6) / (4.0 * C12)

const BOX = (10.0, 10.0, 20.0)
# ParticleDynamics uses centered box [-L/2, L/2); shift by -L/2 preserving exact fractional offset!
const X0 = 0.013
const Y0 = 0.017
const Z0 = -4.989
const DISTANCES = [round(0.40 + 0.02 * i; digits=4) for i in 0:180]
const CUTOFFS = [0.9, 1.0, 1.2, 1.5, 2.0, 2.5]

function eval_pd_case(::Type{T}, tag::String, method::String, rc::Float64,
                      dforce::DispersionForce; force_accum::Symbol=:fixed64) where {T}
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
    mesh_info = "mesh=$(m[1])x$(m[2])x$(m[3])_P=$(st.dispersion.spec.window.order)_$(T)_$(fa)"

    fzs = Vector{Float64}(undef, length(DISTANCES))
    for (idx, d) in enumerate(DISTANCES)
        copyto!(st.rx, T[X0, X0])
        copyto!(st.ry, T[Y0, Y0])
        copyto!(st.rz, T[Z0, Z0 + d])
        SC.evaluate_forces_into_f!(st, false)
        fzs[idx] = Float64(Array(st.fz)[1])
    end
    f2 = fzs[findfirst(==(2.0), DISTANCES)]
    f3 = fzs[findfirst(==(3.0), DISTANCES)]
    @printf("PD %-10s %-38s | F(2nm)=%+.4e F(3nm)=%+.4e | %s\n", string(T), tag, f2, f3, mesh_info)
    flush(stdout)
    st = nothing; GC.gc(); CUDA.reclaim()
    return fzs, mesh_info
end

function main()
    rows = NamedTuple[]
    d2_idx = findfirst(==(2.0), DISTANCES)

    # 1. Exact real-space reference (rc=4.0 nm, Float64, no dispersion mesh)
    st_ref = build_simulation(; N=2, box=BOX, cutoff=4.0, skin=0.15, cap=Int32(8),
                              use_neighborlist=false, spatial_reorder=false,
                              epsilon=EPSILON, sigma=SIGMA, nonbonded=:lj, precision=:f64, dt=0.002)
    fzs_ref = Vector{Float64}(undef, length(DISTANCES))
    for (idx, d) in enumerate(DISTANCES)
        copyto!(st_ref.rx, Float64[X0, X0])
        copyto!(st_ref.ry, Float64[Y0, Y0])
        copyto!(st_ref.rz, Float64[Z0, Z0 + d])
        SC.evaluate_forces_into_f!(st_ref, false)
        fzs_ref[idx] = Array(st_ref.fz)[1]
    end
    @printf("PD Float64    %-38s | F(2nm)=%+.4e F(3nm)=%+.4e\n", "ref_exact_rc4", fzs_ref[d2_idx], fzs_ref[findfirst(==(3.0), DISTANCES)])
    for (d, fz) in zip(DISTANCES, fzs_ref)
        push!(rows, (engine="pd_v1.2.0_f64", case="ref_exact_rc4", method="ExactLJ", rc=4.0, fs=0.0, rtol=0.0, mesh="none", d=d, fz=fz))
    end

    # 2. DispersionESP default auto-mesh (Float32 fixed64 & Float64) at tol=5e-4, 1e-4 (default), 1e-5
    for (T, eng_tag) in ((Float32, "pd_v1.2.0_f32"), (Float64, "pd_v1.2.0_f64"))
        for tol in (5e-4, 1e-4, 1e-5)
            for rc in CUTOFFS
                df = DispersionESP(real_cutoff=rc, tolerance=tol)
                tag = "desp_auto_tol$(tol)_rc$(rc)"
                fzs, minfo = eval_pd_case(T, tag, "DispersionESP_auto", rc, df)
                for (d, fz) in zip(DISTANCES, fzs)
                    push!(rows, (engine=eng_tag, case=tag, method="DispersionESP_auto", rc=rc, fs=0.0, rtol=tol, mesh=minfo, d=d, fz=fz))
                end
            end
        end
    end

    # 3. DispersionESP at matched GROMACS grids fs=0.12 (84x84x168) and fs=0.06 (168x168x336) (Float32 & Float64)
    for (T, eng_tag) in ((Float32, "pd_v1.2.0_f32"), (Float64, "pd_v1.2.0_f64"))
        for (fs, mesh) in ((0.12, (84, 84, 168)), (0.06, (168, 168, 336)))
            for tol in (5e-4, 1e-4)
                for rc in CUTOFFS
                    df = DispersionESP(real_cutoff=rc, tolerance=tol, mesh=mesh)
                    tag = "desp_fs$(fs)_tol$(tol)_rc$(rc)"
                    fzs, minfo = eval_pd_case(T, tag, "DispersionESP_matched", rc, df)
                    for (d, fz) in zip(DISTANCES, fzs)
                        push!(rows, (engine=eng_tag, case=tag, method="DispersionESP_matched", rc=rc, fs=fs, rtol=tol, mesh=minfo, d=d, fz=fz))
                    end
                end
            end
        end
    end

    # 4. DispersionPME (GROMACS P=4 & OpenMM P=5) at matched fs=0.12 & 0.06, rtol=0.01 (Float32 & Float64)
    for (T, eng_tag) in ((Float32, "pd_v1.2.0_f32"), (Float64, "pd_v1.2.0_f64"))
        for order in (4, 5)
            for (fs, mesh) in ((0.12, (84, 84, 168)), (0.06, (168, 168, 336)))
                for rc in CUTOFFS
                    df = DispersionPME(real_cutoff=rc, real_space_tolerance=0.01, mesh=mesh, order=order)
                    tag = "dpme_p$(order)_fs$(fs)_rtol0.01_rc$(rc)"
                    fzs, minfo = eval_pd_case(T, tag, "DispersionPME_P$(order)", rc, df)
                    for (d, fz) in zip(DISTANCES, fzs)
                        push!(rows, (engine=eng_tag, case=tag, method="DispersionPME_P$(order)", rc=rc, fs=fs, rtol=0.01, mesh=minfo, d=d, fz=fz))
                    end
                end
            end
        end
    end

    open(OUTCSV, "w") do io
        println(io, "engine,case,method,rc_nm,fs_nm,rtol,mesh_info,d_nm,fz_kJ_mol_nm")
        for r in rows
            @printf(io, "%s,%s,%s,%.4f,%.4f,%.6g,%s,%.4f,%.12e\n",
                    r.engine, r.case, r.method, r.rc, r.fs, r.rtol, r.mesh, r.d, r.fz)
        end
    end
    println("Wrote $(length(rows)) rows to $OUTCSV")
end

main()
