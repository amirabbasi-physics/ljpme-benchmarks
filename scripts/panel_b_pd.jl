# Panel B (Carlson et al. JPCL 2024 SI Fig. S5b):
# ParticleDynamics v1.2.0 GPU NVT wall-time benchmarks on shared bulk_4096.gro (4.967^3 nm)
# and droplet_4096.gro (10.0^3 nm), sweeping rvdw in {0.9, 1.0, 1.25, 1.5, 1.75, 2.0} nm.
# Compares both CSVR (exact match to GROMACS V-rescale) and BAOABFast (exact match to OpenMM Langevin).

using CUDA
using LinearAlgebra
using Printf
using StaticArrays
using ParticleDynamics

CUDA.allowscalar(false)

const SC = ParticleDynamics.SimulationCore
const ES = ParticleDynamics.Electrostatics

const WORKDIR = get(ENV, "PD_S6_PANEL_B_DIR", "/tmp/pd-s6/panel_b")
const OUTCSV  = joinpath(WORKDIR, "panel_b_pd.csv")

const KB_GROMACS    = 0.00831446261815324
const KE_GROMACS    = 138.93545764498226
const SPCE_SIGMA_NM = 0.316557
const SPCE_EPS_KJ   = 0.650194
const SPCE_MO_U     = 15.9994
const SPCE_MH_U     = 1.008
const SPCE_QO       = -0.8476
const SPCE_QH       =  0.4238
const SPCE_OH_NM    = 0.1
const SPCE_HH_NM    = 0.1632993161855452

const CUTOFFS = [0.9, 1.0, 1.25, 1.5, 1.75, 2.0]

function gmx_grid_n(L::Float64, fs::Float64)
    n = ceil(Int, L / fs)
    while true
        m = n
        for p in (2, 3, 5, 7)
            while m % p == 0
                m ÷= p
            end
        end
        m == 1 && return n
        n += 1
    end
end

function read_gro(path::String)
    lines = readlines(path)
    n_atoms = parse(Int, strip(lines[2]))
    box_toks = split(strip(lines[2 + n_atoms + 1]))
    Lx, Ly, Lz = parse(Float64, box_toks[1]), parse(Float64, box_toks[2]), parse(Float64, box_toks[3])
    pos = Vector{SVector{3,Float64}}(undef, n_atoms)
    vel = Vector{SVector{3,Float64}}(undef, n_atoms)
    for i in 1:n_atoms
        ln = lines[2 + i]
        # Shift from [0, L) to PD centered box [-L/2, L/2)
        x = parse(Float64, ln[21:28]) - 0.5 * Lx
        y = parse(Float64, ln[29:36]) - 0.5 * Ly
        z = parse(Float64, ln[37:44]) - 0.5 * Lz
        pos[i] = SVector{3,Float64}(x, y, z)
        if length(ln) >= 68
            vx = parse(Float64, ln[45:52])
            vy = parse(Float64, ln[53:60])
            vz = parse(Float64, ln[61:68])
            vel[i] = SVector{3,Float64}(vx, vy, vz)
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
        o = 3 * m - 2
        h1 = o + 1
        h2 = o + 2
        # Project .gro 0.001-nm rounded water atoms onto exact SPC/E rigid geometry preserving COM & plane
        rO = pos[o]; rH1 = pos[h1]; rH2 = pos[h2]
        v1 = rH1 - rO; v2 = rH2 - rO
        # Unwrap relative to O just in case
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

function bench_pd_case(sys_name::String, data, mode::String, thermostat::Symbol,
                       rc::Float64; fs::Float64=0.0, tol::Float64=1e-4,
                       warmup::Int=2000, nsteps::Int=10000)
    L = data.box[1]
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
    rw = RigidWaterConstraint(data.waters; oh=SPCE_OH_NM, hh=SPCE_HH_NM, settle_mode=:df64)

    forces = Force[]
    if mode == "fswitch"
        push!(forces, LennardJones(
            pair_table=pt, pairs=:neighborlist,
            neighborlist=ClusterPairList(buffer=skin, force_accumulation=:fixed64),
            vdw_modifier=:force_switch, switch_distance=rc - 0.1,
        ))
        push!(forces, ESP(coulomb_prefactor=KE_GROMACS, real_cutoff=rc, tolerance=tol, continuity=:c2))
    elseif mode == "fswitch_pme_matched"
        ng = gmx_grid_n(L, fs)
        mesh = (ng, ng, ng)
        push!(forces, LennardJones(
            pair_table=pt, pairs=:neighborlist,
            neighborlist=ClusterPairList(buffer=skin, force_accumulation=:fixed64),
            vdw_modifier=:force_switch, switch_distance=rc - 0.1,
        ))
        push!(forces, PME(coulomb_prefactor=KE_GROMACS, real_cutoff=rc, real_space_tolerance=1e-5, mesh=mesh, order=4))
    elseif mode == "ljpme_auto"
        push!(forces, LennardJones(
            pair_table=pt, pairs=:neighborlist,
            neighborlist=ClusterPairList(buffer=skin, force_accumulation=:fixed64),
            vdw_modifier=:none,
        ))
        push!(forces, ESP(coulomb_prefactor=KE_GROMACS, real_cutoff=rc, tolerance=tol, continuity=:c2))
        push!(forces, DispersionESP(real_cutoff=rc, tolerance=tol))
    elseif mode == "ljpme_matched"
        ng = gmx_grid_n(L, fs)
        mesh = (ng, ng, ng)
        push!(forces, LennardJones(
            pair_table=pt, pairs=:neighborlist,
            neighborlist=ClusterPairList(buffer=skin, force_accumulation=:fixed64),
            vdw_modifier=:none,
        ))
        push!(forces, ESP(coulomb_prefactor=KE_GROMACS, real_cutoff=rc, tolerance=tol, continuity=:c2, mesh=mesh))
        push!(forces, DispersionESP(real_cutoff=rc, tolerance=tol, mesh=mesh))
    elseif mode == "dpme_matched"
        ng = gmx_grid_n(L, fs)
        mesh = (ng, ng, ng)
        push!(forces, LennardJones(
            pair_table=pt, pairs=:neighborlist,
            neighborlist=ClusterPairList(buffer=skin, force_accumulation=:fixed64),
            vdw_modifier=:none,
        ))
        push!(forces, PME(coulomb_prefactor=KE_GROMACS, real_cutoff=rc, real_space_tolerance=1e-5, mesh=mesh, order=4))
        push!(forces, DispersionPME(real_cutoff=rc, real_space_tolerance=0.01, mesh=mesh, order=4))
    else
        error("Unknown mode: $mode")
    end

    integ = if thermostat === :csvr
        Integrator(dt=dt, scheme=VelocityVerlet(), forces=forces,
                   methods=[ConstantVolume(allp; thermostat=CSVR(kT=kT, tau=0.2))],
                   constraints=[rw])
    else
        Integrator(dt=dt, scheme=BAOABFast(), forces=forces,
                   methods=[Langevin(allp; gamma=1.0, kT=kT)],
                   constraints=[rw])
    end

    sim = Simulation(sys; groups=Groups(allp), precision=:f32, seed=2024, integrator=integ)
    prepare!(sim)
    st = state(sim)
    spec = sim.lowlevel_integrator
    dtT = st.dt

    SC.step_many!(st, spec, dtT, warmup; compute_energy=false)
    CUDA.synchronize()
    # Brief GPU boost-clock lock before timing window
    tw = time_ns()
    while (time_ns() - tw) * 1e-9 < 0.5
        SC.step_many!(st, spec, dtT, 500; compute_energy=false)
        CUDA.synchronize()
    end
    t0 = time_ns()
    SC.step_many!(st, spec, dtT, nsteps; compute_energy=false)
    CUDA.synchronize()
    elapsed = (time_ns() - t0) * 1e-9

    dual_active = st.engine.run.cluster.dual !== nothing
    em = ES.solver_mesh(st.electrostatics)
    dm = st.dispersion === nothing ? (0, 0, 0) : ES.solver_mesh(st.dispersion)
    p_ord = st.dispersion === nothing ? st.electrostatics.spec.window.order : st.dispersion.spec.window.order
    mesh_str = st.dispersion === nothing ?
        "coul=$(em[1])x$(em[2])x$(em[3])_P$(p_ord)" :
        "lj=$(dm[1])x$(dm[2])x$(dm[3]);coul=$(em[1])x$(em[2])x$(em[3])_P$(p_ord)_dual=$(dual_active)"

    steps_s = nsteps / elapsed
    ns_day = steps_s * dt * 86.4
    hr_ns = 24.0 / ns_day
    eng_tag = "pd_v1.2.0_$(thermostat)"
    mode_tag = mode == "ljpme_auto" ? "desp_auto$(tol)" :
               mode == "ljpme_matched" ? "desp_fs$(fs)_tol$(tol)" :
               mode == "dpme_matched" ? "dpme_p4_fs$(fs)" :
               mode == "fswitch_pme_matched" ? "fswitch_pme_fs$(fs)" : "fswitch_tol$(tol)"

    @printf("%-16s %-12s %-20s rc=%.2f | %8.1f steps/s | %7.2f ns/d | %7.4f h/ns | %s\n",
            eng_tag, sys_name, mode_tag, rc, steps_s, ns_day, hr_ns, mesh_str)
    flush(stdout)

    sim = nothing; st = nothing; GC.gc(); CUDA.reclaim()
    return (engine=eng_tag, system=sys_name, mode=mode_tag, rc=rc, fs=fs, tol=tol,
            mesh=mesh_str, dual=dual_active, nsteps=nsteps,
            steps_s=steps_s, ns_day=ns_day, hr_ns=hr_ns)
end

function main()
    bulk = read_gro(joinpath(WORKDIR, "bulk_4096.gro"))
    drop = read_gro(joinpath(WORKDIR, "droplet_4096.gro"))
    rows = NamedTuple[]

    for (sys_name, data) in (("bulk_4096", bulk), ("droplet_4096", drop))
        for rc in CUTOFFS
            # CSVR (exact match to Carlson et al. / GROMACS V-rescale) & BAOABFast (exact match to OpenMM Langevin)
            for therm in (:csvr, :baoab)
                push!(rows, bench_pd_case(sys_name, data, "fswitch", therm, rc; tol=5e-4, nsteps=15000))
                push!(rows, bench_pd_case(sys_name, data, "ljpme_auto", therm, rc; tol=5e-4, nsteps=12000))
                push!(rows, bench_pd_case(sys_name, data, "ljpme_auto", therm, rc; tol=1e-4, nsteps=12000))
            end
            # Exact GROMACS fswitch match (Coulomb PME fs=0.12 P=4 rtol=1e-5 + force_switch + CSVR)
            push!(rows, bench_pd_case(sys_name, data, "fswitch_pme_matched", :csvr, rc; fs=0.12, tol=1e-5, nsteps=15000))
            # High-accuracy tol=1e-5 (P=7) on BAOABFast
            push!(rows, bench_pd_case(sys_name, data, "ljpme_auto", :baoab, rc; tol=1e-5, nsteps=10000))
            # Matched Carlson et al. grids (fs=0.12 and fs=0.06) with CSVR + BAOABFast
            push!(rows, bench_pd_case(sys_name, data, "ljpme_matched", :csvr, rc; fs=0.12, tol=1e-4, nsteps=10000))
            n_006 = sys_name == "bulk_4096" ? 8000 : 2000
            push!(rows, bench_pd_case(sys_name, data, "ljpme_matched", :csvr, rc; fs=0.06, tol=1e-4, warmup=500, nsteps=n_006))
            # Also DispersionPME P=4 matched directly to GROMACS fs=0.12 & 0.06
            push!(rows, bench_pd_case(sys_name, data, "dpme_matched", :csvr, rc; fs=0.12, tol=0.01, nsteps=10000))
            push!(rows, bench_pd_case(sys_name, data, "dpme_matched", :csvr, rc; fs=0.06, tol=0.01, warmup=500, nsteps=n_006))
        end
    end

    open(OUTCSV, "w") do io
        println(io, "engine,system,mode,rc_nm,fs_nm,tol,mesh,dual_mesh,nsteps,steps_per_s,ns_per_day,hour_per_ns")
        for r in rows
            @printf(io, "%s,%s,%s,%.2f,%.2f,%.6g,%s,%s,%d,%.2f,%.4f,%.6f\n",
                    r.engine, r.system, r.mode, r.rc, r.fs, r.tol, r.mesh, string(r.dual),
                    r.nsteps, r.steps_s, r.ns_day, r.hr_ns)
        end
    end
    println("Wrote $(length(rows)) rows to $OUTCSV")
end

main()
