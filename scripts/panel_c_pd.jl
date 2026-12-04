# Panel C (Carlson et al. JPCL 2024 SI Fig. S5c & Table S6):
# ParticleDynamics v1.2.0 GPU liquid-vapor surface tension gamma_lv of pure SPC/E water
# on the shared 2,700-water planar slab (4.50 x 4.50 x 16.00 nm, T = 300 K, dt = 2 fs, SETTLE).

using CUDA
using LinearAlgebra
using Printf
using Statistics
using StaticArrays
using ParticleDynamics

CUDA.allowscalar(false)

const SC = ParticleDynamics.SimulationCore
const ES = ParticleDynamics.Electrostatics
const WF = ParticleDynamics.Workflow

const WORKDIR = get(ENV, "PD_S6_PANEL_C_DIR", "/tmp/pd-s6/panel_c")
const OUTCSV  = joinpath(WORKDIR, "panel_c_pd.csv")

const NA_MOL        = 6.02214076e23
const KB_GROMACS    = 0.00831446261815324
const KE_GROMACS    = 138.93545764498226
const KJ_NM2_TO_MNM = 1.0e24 / NA_MOL
const SPCE_SIGMA_NM = 0.316557
const SPCE_EPS_KJ   = 0.650194
const SPCE_MO_U     = 15.9994
const SPCE_MH_U     = 1.008
const SPCE_QO       = -0.8476
const SPCE_QH       =  0.4238
const SPCE_OH_NM    = 0.1
const SPCE_HH_NM    = 0.1632993161855452

function read_gro(path::String)
    lines = readlines(path)
    n_atoms = parse(Int, strip(lines[2]))
    box_toks = split(strip(lines[2 + n_atoms + 1]))
    Lx, Ly, Lz = parse(Float64, box_toks[1]), parse(Float64, box_toks[2]), parse(Float64, box_toks[3])
    pos = Vector{SVector{3,Float64}}(undef, n_atoms)
    vel = Vector{SVector{3,Float64}}(undef, n_atoms)
    for i in 1:n_atoms
        ln = lines[2 + i]
        x = parse(Float64, ln[21:28]) - 0.5 * Lx
        y = parse(Float64, ln[29:36]) - 0.5 * Ly
        z = parse(Float64, ln[37:44]) - 0.5 * Lz
        pos[i] = SVector{3,Float64}(x, y, z)
        if length(ln) >= 68
            vel[i] = SVector{3,Float64}(
                parse(Float64, ln[45:52]),
                parse(Float64, ln[53:60]),
                parse(Float64, ln[61:68]),
            )
        else
            vel[i] = SVector{3,Float64}(0.0, 0.0, 0.0)
        end
    end
    n_mol = n_atoms ÷ 3
    typeids = Vector{Int32}(undef, n_atoms)
    masses  = Vector{Float64}(undef, n_atoms)
    charges = Vector{Float64}(undef, n_atoms)
    waters  = Vector{NTuple{3,Int}}(undef, n_mol)
    excls   = Vector{Tuple{Int32,Int32}}(undef, 3 * n_mol)
    for m in 1:n_mol
        o = 3 * m - 2; h1 = o + 1; h2 = o + 2
        rO = pos[o]; rH1 = pos[h1]; rH2 = pos[h2]
        v1 = rH1 - rO; v2 = rH2 - rO
        v1 = SVector{3,Float64}(v1[1] - Lx * round(v1[1] / Lx), v1[2] - Ly * round(v1[2] / Ly), v1[3] - Lz * round(v1[3] / Lz))
        v2 = SVector{3,Float64}(v2[1] - Lx * round(v2[1] / Lx), v2[2] - Ly * round(v2[2] / Ly), v2[3] - Lz * round(v2[3] / Lz))
        rH1u = rO + v1; rH2u = rO + v2
        com = (SPCE_MO_U * rO + SPCE_MH_U * rH1u + SPCE_MH_U * rH2u) / (SPCE_MO_U + 2.0 * SPCE_MH_U)
        bis = normalize(v1 + v2)
        perp = normalize(v1 - v2 - dot(v1 - v2, bis) * bis)
        half_hh = 0.5 * SPCE_HH_NM
        oh_bis = sqrt(SPCE_OH_NM^2 - half_hh^2)
        h1_rel = oh_bis * bis + half_hh * perp
        h2_rel = oh_bis * bis - half_hh * perp
        com_rel = (SPCE_MH_U * (h1_rel + h2_rel)) / (SPCE_MO_U + 2.0 * SPCE_MH_U)
        rO_new = com - com_rel
        pos[o]  = rO_new
        pos[h1] = rO_new + h1_rel
        pos[h2] = rO_new + h2_rel
        typeids[o] = 1; typeids[h1] = 2; typeids[h2] = 2
        masses[o] = SPCE_MO_U; masses[h1] = SPCE_MH_U; masses[h2] = SPCE_MH_U
        charges[o] = SPCE_QO; charges[h1] = SPCE_QH; charges[h2] = SPCE_QH
        waters[m] = (o, h1, h2)
        excls[3 * m - 2] = (Int32(o), Int32(h1))
        excls[3 * m - 1] = (Int32(o), Int32(h2))
        excls[3 * m]     = (Int32(h1), Int32(h2))
    end
    return (; pos, vel, box=(Lx, Ly, Lz), typeids, masses, charges, waters, excls, n_mol)
end

function zero_com_momentum!(st::SC.SimulationState{T}) where {T}
    SC._engine_boundary!(st.engine, st)
    vx = Float64.(Array(st.vx))
    vy = Float64.(Array(st.vy))
    vz = Float64.(Array(st.vz))
    m  = Float64.(Array(st.mass_particle))
    mtot = sum(m)
    vx .-= sum(m .* vx) / mtot
    vy .-= sum(m .* vy) / mtot
    vz .-= sum(m .* vz) / mtot
    copyto!(st.vx, T.(vx))
    copyto!(st.vy, T.(vy))
    copyto!(st.vz, T.(vz))
    SC.invalidate_forces!(st)
    return st
end

function block_stats(xs::Vector{Float64}; nblocks::Int=10)
    n = length(xs)
    bsz = n ÷ nblocks
    bmeans = [mean(@view xs[((b - 1) * bsz + 1):(b * bsz)]) for b in 1:nblocks]
    return mean(bmeans), std(bmeans) / sqrt(nblocks)
end

function run_pd_gamma(tag::String, data, mode::String, rc::Float64;
                      tol::Float64=1e-4, mesh=nothing, rtol_lj::Float64=0.001,
                      eq_steps::Int=50_000, prod_steps::Int=1_500_000, sample_every::Int=50)
    kT = KB_GROMACS * 300.0
    dt = 0.002
    skin = 0.15

    sys = ParticleSystem(
        data.pos;
        velocities=data.vel,
        box=data.box,
        types=[:O, :H],
        typeids=data.typeids,
        masses=data.masses,
        charges=data.charges,
        topology=Topology(exclusions=data.excls),
    )
    pt = PairTable(
        sigma=[SPCE_SIGMA_NM, 0.0],
        epsilon=[SPCE_EPS_KJ, 0.0],
        cutoff=[rc, rc],
        type_names=[:O, :H],
    )
    allp = Group(:all, AllSelection())
    thermo = ThermodynamicObservable(allp; name=:thermo)
    press  = PressureObservable(name=:press)
    rw = RigidWaterConstraint(data.waters; oh=SPCE_OH_NM, hh=SPCE_HH_NM, settle_mode=:df64)

    forces = Force[]
    if mode == "pshift"
        push!(forces, LennardJones(pair_table=pt, pairs=:neighborlist,
            neighborlist=ClusterPairList(buffer=skin, force_accumulation=:fixed64),
            vdw_modifier=:potential_shift))
        push!(forces, ESP(coulomb_prefactor=KE_GROMACS, real_cutoff=rc, tolerance=1e-4, continuity=:c2))
    elseif mode == "fswitch"
        push!(forces, LennardJones(pair_table=pt, pairs=:neighborlist,
            neighborlist=ClusterPairList(buffer=skin, force_accumulation=:fixed64),
            vdw_modifier=:force_switch, switch_distance=rc - 0.1))
        push!(forces, ESP(coulomb_prefactor=KE_GROMACS, real_cutoff=rc, tolerance=1e-4, continuity=:c2))
    elseif mode == "desp"
        push!(forces, LennardJones(pair_table=pt, pairs=:neighborlist,
            neighborlist=ClusterPairList(buffer=skin, force_accumulation=:fixed64),
            vdw_modifier=:none))
        push!(forces, ESP(coulomb_prefactor=KE_GROMACS, real_cutoff=rc, tolerance=tol, continuity=:c2))
        push!(forces, DispersionESP(real_cutoff=rc, tolerance=tol))
    elseif mode == "dpme"
        push!(forces, LennardJones(pair_table=pt, pairs=:neighborlist,
            neighborlist=ClusterPairList(buffer=skin, force_accumulation=:fixed64),
            vdw_modifier=:none))
        push!(forces, PME(coulomb_prefactor=KE_GROMACS, real_cutoff=rc, real_space_tolerance=1e-5, mesh=mesh, order=4))
        push!(forces, DispersionPME(real_cutoff=rc, real_space_tolerance=rtol_lj, mesh=mesh, order=4))
    else
        error("Unknown mode: $mode")
    end

    sim = Simulation(
        sys;
        groups=Groups(allp),
        observables=[thermo, press],
        precision=:f32,
        seed=2024,
        integrator=Integrator(
            dt=dt, scheme=VelocityVerlet(), forces=forces,
            methods=[ConstantVolume(allp; thermostat=CSVR(kT=kT, tau=0.2))],
            constraints=[rw],
        ),
    )
    prepare!(sim)
    st = state(sim)
    spec = sim.lowlevel_integrator
    dtT = st.dt

    # Per-Hamiltonian branch re-equilibration (100 ps)
    zero_com_momentum!(st)
    SC.step_many!(st, spec, dtT, eq_steps; compute_energy=false)
    zero_com_momentum!(st)

    n_samples = prod_steps ÷ sample_every
    gammas = Vector{Float64}(undef, n_samples)
    temps  = Vector{Float64}(undef, n_samples)
    p_fields = [:surface_tension]

    SC.step!(st, spec, dtT; compute_energy=true)
    CUDA.synchronize()
    t0 = time_ns()
    for s in 1:n_samples
        if sample_every > 1
            SC.step_many!(st, spec, dtT, sample_every - 1; compute_energy=false)
        end
        SC.step!(st, spec, dtT; compute_energy=true)
        ps = WF.sample_observable(sim, press; fields=p_fields)
        ts = WF.sample_observable(sim, thermo; fields=[:temperature])
        gammas[s] = ps.surface_tension * KJ_NM2_TO_MNM
        temps[s]  = ts.temperature / KB_GROMACS
    end
    CUDA.synchronize()
    elapsed = (time_ns() - t0) * 1e-9

    steps_s = prod_steps / elapsed
    ns_day = steps_s * dt * 86.4
    g_mean, g_sem = block_stats(gammas; nblocks=10)
    t_mean = mean(temps)
    em = ES.solver_mesh(st.electrostatics)
    dm = st.dispersion === nothing ? (0, 0, 0) : ES.solver_mesh(st.dispersion)
    dual = st.engine.run.cluster.dual !== nothing
    mesh_str = st.dispersion === nothing ?
        "coul=$(em[1])x$(em[2])x$(em[3])" :
        "lj=$(dm[1])x$(dm[2])x$(dm[3])_dual=$(dual)"
    rc_inv2 = (mode == "desp" || mode == "dpme") ? 0.0 : 1.0 / (rc * rc)

    @printf("PD v1.2.0 %-28s | gamma = %6.2f ± %4.2f mN/m | T = %6.2f K | %7.1f steps/s | %s\n",
            tag, g_mean, g_sem, t_mean, steps_s, mesh_str)
    flush(stdout)

    sim = nothing; st = nothing; GC.gc(); CUDA.reclaim()
    return (engine="pd_v1.2.0_f32", case=tag, mode=mode, rc=rc, rc_inv2=rc_inv2,
            tol=tol, mesh=mesh_str, prod_ns=prod_steps * dt / 1000.0, n_samples=n_samples,
            gamma_mNm=g_mean, gamma_sem=g_sem, T_K=t_mean, steps_s=steps_s, ns_day=ns_day)
end

function main()
    data = read_gro(joinpath(WORKDIR, "slab_2700.gro"))
    rows = NamedTuple[]

    # 1. Finite cutoffs (matching Carlson et al. Table S6 & Fig. S5c linear extrapolation)
    push!(rows, run_pd_gamma("pd_pshift_rc0.90",  data, "pshift",  0.90))
    push!(rows, run_pd_gamma("pd_fswitch_rc1.00", data, "fswitch", 1.00))
    push!(rows, run_pd_gamma("pd_fswitch_rc1.20", data, "fswitch", 1.20))
    push!(rows, run_pd_gamma("pd_fswitch_rc1.50", data, "fswitch", 1.50))
    push!(rows, run_pd_gamma("pd_fswitch_rc2.00", data, "fswitch", 2.00))

    # 2. Direct lattice dispersion (r_c^-2 = 0)
    push!(rows, run_pd_gamma("pd_desp_tol5e-4_rc0.70", data, "desp", 0.70; tol=5e-4))
    push!(rows, run_pd_gamma("pd_desp_tol5e-4_rc1.00", data, "desp", 1.00; tol=5e-4))
    push!(rows, run_pd_gamma("pd_desp_tol1e-4_rc1.00", data, "desp", 1.00; tol=1e-4))
    # Exact Fig. S5c GROMACS LJPME parameters reproduced in PD DispersionPME (fs=0.10 nm -> 45x45x160)
    push!(rows, run_pd_gamma("pd_dpme_fs0.10_rt1e-3_rc1", data, "dpme", 1.00; tol=1e-3, mesh=(45, 45, 160), rtol_lj=0.001))

    open(OUTCSV, "w") do io
        println(io, "engine,case,mode,rc_nm,rc_inv2,tol,mesh,prod_ns,n_samples,gamma_mNm,gamma_sem_mNm,T_K,steps_per_s")
        for r in rows
            @printf(io, "%s,%s,%s,%.2f,%.6f,%.6g,%s,%.2f,%d,%.4f,%.4f,%.3f,%.2f\n",
                    r.engine, r.case, r.mode, r.rc, r.rc_inv2, r.tol, r.mesh,
                    r.prod_ns, r.n_samples, r.gamma_mNm, r.gamma_sem, r.T_K, r.steps_s)
        end
    end
    println("Wrote $(length(rows)) rows to $OUTCSV")
end

main()
