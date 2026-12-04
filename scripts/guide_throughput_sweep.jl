#!/usr/bin/env julia
# GPU throughput sweep for ParticleDynamics v1.2.0 across the exact DispersionESP
# (and DispersionPME) parameter space evaluated in guide_force_error_sweep.jl, on
# three canonical water geometries (SPC/E, T = 300 K, dt = 2 fs, CSVR tau=0.2 ps,
# :df64 SETTLE, :fixed64 deterministic forces):
#   1. bulk_4096    : 4,096 waters in 4.967 x 4.967 x 4.967 nm (bulk liquid)
#   2. slab_2700    : 2,700 waters in 4.50  x 4.50  x 16.00 nm (planar liquid-vapor slab)
#   3. droplet_4096 : 4,096 waters in 10.0  x 10.0  x 10.0  nm (vacuum droplet)
#
# Self-contained: builds and equilibrates all three SPC/E boxes directly on the GPU
# with zero external file dependencies, then times every setting on the identical
# equilibrated configurations (2,000 warmup steps, 10,000 timed steps).
#
# Usage:
#     julia --project=/path/to/ParticleDynamics scripts/guide_throughput_sweep.jl [out_dir]

using CUDA
using LinearAlgebra
using Printf
using StaticArrays
using ParticleDynamics

CUDA.allowscalar(false)

const SC = ParticleDynamics.SimulationCore
const ES = ParticleDynamics.Electrostatics

const OUTDIR = length(ARGS) >= 1 ? ARGS[1] : "/tmp/pd-disp-guide/out"
mkpath(OUTDIR)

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

function build_water_lattice(nx::Int, ny::Int, nz::Int,
                             span::NTuple{3,Float64}, box::NTuple{3,Float64})
    n_mol = nx * ny * nz
    n_atoms = 3 * n_mol
    pos = Vector{SVector{3,Float64}}(undef, n_atoms)
    typeids = Vector{Int32}(undef, n_atoms)
    masses  = Vector{Float64}(undef, n_atoms)
    charges = Vector{Float64}(undef, n_atoms)
    waters  = Vector{NTuple{3,Int}}(undef, n_mol)
    excls   = Vector{Tuple{Int32,Int32}}(undef, 3 * n_mol)

    half_hh = 0.5 * SPCE_HH_NM
    oh_bis  = sqrt(SPCE_OH_NM^2 - half_hh^2)
    h1_rel0 = SVector{3,Float64}(oh_bis,  half_hh, 0.0)
    h2_rel0 = SVector{3,Float64}(oh_bis, -half_hh, 0.0)

    dx, dy, dz = span[1] / nx, span[2] / ny, span[3] / nz
    m = 0
    for ix in 0:(nx - 1), iy in 0:(ny - 1), iz in 0:(nz - 1)
        m += 1
        cx = -0.5 * span[1] + (ix + 0.5) * dx
        cy = -0.5 * span[2] + (iy + 0.5) * dy
        cz = -0.5 * span[3] + (iz + 0.5) * dz
        rO = SVector{3,Float64}(cx, cy, cz)
        # Alternate simple orthogonal orientation to avoid lattice dipole alignment
        orient = mod(ix + 2 * iy + 3 * iz, 4)
        h1_rel, h2_rel = if orient == 0
            (h1_rel0, h2_rel0)
        elseif orient == 1
            (SVector(-oh_bis,  half_hh, 0.0), SVector(-oh_bis, -half_hh, 0.0))
        elseif orient == 2
            (SVector(0.0,  oh_bis,  half_hh), SVector(0.0,  oh_bis, -half_hh))
        else
            (SVector(0.0, -oh_bis,  half_hh), SVector(0.0, -oh_bis, -half_hh))
        end
        o = 3 * m - 2; h1 = o + 1; h2 = o + 2
        pos[o]  = rO
        pos[h1] = rO + h1_rel
        pos[h2] = rO + h2_rel
        typeids[o] = 1; typeids[h1] = 2; typeids[h2] = 2
        masses[o] = SPCE_MO_U; masses[h1] = SPCE_MH_U; masses[h2] = SPCE_MH_U
        charges[o] = SPCE_QO; charges[h1] = SPCE_QH; charges[h2] = SPCE_QH
        waters[m] = (o, h1, h2)
        excls[3 * m - 2] = (Int32(o), Int32(h1))
        excls[3 * m - 1] = (Int32(o), Int32(h2))
        excls[3 * m]     = (Int32(h1), Int32(h2))
    end
    vel = fill(SVector{3,Float64}(0.0, 0.0, 0.0), n_atoms)
    return (; pos, vel, box, typeids, masses, charges, waters, excls, n_mol)
end

function extract_equilibrated(st, template; new_box=nothing)
    SC._engine_boundary!(st.engine, st)
    rx = Float64.(Array(st.rx)); ry = Float64.(Array(st.ry)); rz = Float64.(Array(st.rz))
    vx = Float64.(Array(st.vx)); vy = Float64.(Array(st.vy)); vz = Float64.(Array(st.vz))
    n = length(rx)
    pos = [SVector{3,Float64}(rx[i], ry[i], rz[i]) for i in 1:n]
    vel = [SVector{3,Float64}(vx[i], vy[i], vz[i]) for i in 1:n]
    # Unwrap each water molecule's H atoms relative to its O atom using the source box
    # so changing to a larger vacuum box (e.g., droplet_4096) never splits periodic boundary waters.
    Lx, Ly, Lz = template.box
    for (o, h1, h2) in template.waters
        rO = pos[o]
        for h in (h1, h2)
            d = pos[h] - rO
            du = SVector{3,Float64}(d[1] - Lx * round(d[1] / Lx),
                                    d[2] - Ly * round(d[2] / Ly),
                                    d[3] - Lz * round(d[3] / Lz))
            pos[h] = rO + du
        end
    end
    box = new_box === nothing ? template.box : new_box
    return (; pos, vel, box, template.typeids, template.masses, template.charges,
              template.waters, template.excls, template.n_mol)
end

function equilibrate_geometry(name::String, init_data; eq_steps_1fs::Int=2000, eq_steps_2fs::Int=8000)
    kT = KB_GROMACS * 300.0
    rc = 1.00
    sys = ParticleSystem(
        init_data.pos; velocities=init_data.vel, box=init_data.box,
        types=[:O, :H], typeids=init_data.typeids, masses=init_data.masses,
        charges=init_data.charges, topology=Topology(exclusions=init_data.excls),
    )
    pt = PairTable(sigma=[SPCE_SIGMA_NM, 0.0], epsilon=[SPCE_EPS_KJ, 0.0],
                   cutoff=[rc, rc], type_names=[:O, :H])
    allp = Group(:all, AllSelection())
    rw = RigidWaterConstraint(init_data.waters; oh=SPCE_OH_NM, hh=SPCE_HH_NM, settle_mode=:df64)
    forces = Force[
        LennardJones(pair_table=pt, pairs=:neighborlist,
                     neighborlist=ClusterPairList(buffer=0.15, force_accumulation=:fixed64),
                     vdw_modifier=:none),
        ESP(coulomb_prefactor=KE_GROMACS, real_cutoff=rc, tolerance=1e-4, continuity=:c2),
        DispersionESP(real_cutoff=rc, tolerance=1e-4),
    ]
    # Stage 1: gentle 1 fs melt (with Langevin for rapid velocity thermalization from 0 K)
    sim1 = Simulation(sys; groups=Groups(allp), precision=:f32, seed=2026,
                      integrator=Integrator(dt=0.001, scheme=BAOABFast(), forces=forces,
                                            methods=[Langevin(allp; gamma=5.0, kT=kT)],
                                            constraints=[rw]))
    prepare!(sim1)
    st1 = state(sim1)
    SC.step_many!(st1, sim1.lowlevel_integrator, st1.dt, eq_steps_1fs; compute_energy=false)
    CUDA.synchronize()
    mid_data = extract_equilibrated(st1, init_data)
    sim1 = nothing; st1 = nothing; GC.gc(); CUDA.reclaim()

    # Stage 2: 2 fs relaxation with CSVR
    sys2 = ParticleSystem(
        mid_data.pos; velocities=mid_data.vel, box=mid_data.box,
        types=[:O, :H], typeids=mid_data.typeids, masses=mid_data.masses,
        charges=mid_data.charges, topology=Topology(exclusions=mid_data.excls),
    )
    sim2 = Simulation(sys2; groups=Groups(allp), precision=:f32, seed=2027,
                      integrator=Integrator(dt=0.002, scheme=VelocityVerlet(), forces=forces,
                                            methods=[ConstantVolume(allp; thermostat=CSVR(kT=kT, tau=0.2))],
                                            constraints=[rw]))
    prepare!(sim2)
    st2 = state(sim2)
    SC.step_many!(st2, sim2.lowlevel_integrator, st2.dt, eq_steps_2fs; compute_energy=false)
    CUDA.synchronize()
    eq_data = extract_equilibrated(st2, init_data)
    sim2 = nothing; st2 = nothing; GC.gc(); CUDA.reclaim()
    @printf("Equilibrated %-12s (N_mol=%d, box=%.3fx%.3fx%.3f nm)\n",
            name, eq_data.n_mol, eq_data.box[1], eq_data.box[2], eq_data.box[3])
    flush(stdout)
    return eq_data
end

function bench_case(sys_name::String, data, tag::String, method::String, rc::Float64;
                    tol::Float64=1e-4, fs::Float64=0.0, order::Int=4,
                    warmup::Int=2000, nsteps::Int=10000)
    kT = KB_GROMACS * 300.0
    dt = 0.002
    skin = 0.15

    sys = ParticleSystem(
        data.pos; velocities=data.vel, box=data.box,
        types=[:O, :H], typeids=data.typeids, masses=data.masses,
        charges=data.charges, topology=Topology(exclusions=data.excls),
    )
    pt = PairTable(sigma=[SPCE_SIGMA_NM, 0.0], epsilon=[SPCE_EPS_KJ, 0.0],
                   cutoff=[rc, rc], type_names=[:O, :H])
    allp = Group(:all, AllSelection())
    rw = RigidWaterConstraint(data.waters; oh=SPCE_OH_NM, hh=SPCE_HH_NM, settle_mode=:df64)

    forces = Force[]
    if method == "ForceSwitch"
        push!(forces, LennardJones(pair_table=pt, pairs=:neighborlist,
                                   neighborlist=ClusterPairList(buffer=skin, force_accumulation=:fixed64),
                                   vdw_modifier=:force_switch, switch_distance=rc - 0.1))
        push!(forces, ESP(coulomb_prefactor=KE_GROMACS, real_cutoff=rc, tolerance=tol, continuity=:c2))
    elseif method == "DispersionESP"
        push!(forces, LennardJones(pair_table=pt, pairs=:neighborlist,
                                   neighborlist=ClusterPairList(buffer=skin, force_accumulation=:fixed64),
                                   vdw_modifier=:none))
        push!(forces, ESP(coulomb_prefactor=KE_GROMACS, real_cutoff=rc, tolerance=tol, continuity=:c2))
        push!(forces, DispersionESP(real_cutoff=rc, tolerance=tol))
    elseif method == "DispersionPME"
        push!(forces, LennardJones(pair_table=pt, pairs=:neighborlist,
                                   neighborlist=ClusterPairList(buffer=skin, force_accumulation=:fixed64),
                                   vdw_modifier=:none))
        push!(forces, PME(coulomb_prefactor=KE_GROMACS, real_cutoff=rc, real_space_tolerance=1e-5,
                          mesh_spacing=fs, order=order))
        push!(forces, DispersionPME(real_cutoff=rc, real_space_tolerance=tol,
                                    mesh_spacing=fs, order=order))
    else
        error("Unknown method: $method")
    end

    integ = Integrator(dt=dt, scheme=VelocityVerlet(), forces=forces,
                       methods=[ConstantVolume(allp; thermostat=CSVR(kT=kT, tau=0.2))],
                       constraints=[rw])
    sim = Simulation(sys; groups=Groups(allp), precision=:f32, seed=2026, integrator=integ)
    prepare!(sim)
    st = state(sim)
    spec = sim.lowlevel_integrator
    dtT = st.dt

    SC.step_many!(st, spec, dtT, warmup; compute_energy=false)
    CUDA.synchronize()
    tw = time_ns()
    while (time_ns() - tw) * 1e-9 < 0.4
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
        "$(em[1])x$(em[2])x$(em[3])" :
        "$(dm[1])x$(dm[2])x$(dm[3])"

    steps_s = nsteps / elapsed
    ns_day = steps_s * dt * 86.4
    hr_ns = 24.0 / ns_day

    @printf("%-12s %-26s rc=%.2f P=%d mesh=%-11s dual=%-5s | %8.1f st/s | %7.1f ns/day\n",
            sys_name, tag, rc, p_ord, mesh_str, string(dual_active), steps_s, ns_day)
    flush(stdout)

    sim = nothing; st = nothing; GC.gc(); CUDA.reclaim()
    return (system=sys_name, tag=tag, method=method, rc=rc, tol=tol, fs_req=fs,
            order=p_ord, mesh=mesh_str, dual=dual_active, nsteps=nsteps,
            steps_s=steps_s, ns_day=ns_day, hr_ns=hr_ns)
end

function main()
    println("=== Generating & Equilibrating 3 Canonical SPC/E Water Geometries ===")
    bulk_init = build_water_lattice(16, 16, 16, (4.967, 4.967, 4.967), (4.967, 4.967, 4.967))
    bulk_eq   = equilibrate_geometry("bulk_4096", bulk_init; eq_steps_1fs=2000, eq_steps_2fs=6000)

    slab_init = build_water_lattice(15, 15, 12, (4.50, 4.50, 4.32), (4.50, 4.50, 16.00))
    slab_eq   = equilibrate_geometry("slab_2700", slab_init; eq_steps_1fs=2000, eq_steps_2fs=8000)

    # Start droplet directly from equilibrated liquid water cube centered inside 10^3 nm vacuum
    drop_init = (; pos=bulk_eq.pos, vel=bulk_eq.vel, box=(10.0, 10.0, 10.0),
                   bulk_eq.typeids, bulk_eq.masses, bulk_eq.charges,
                   bulk_eq.waters, bulk_eq.excls, bulk_eq.n_mol)
    drop_eq   = equilibrate_geometry("droplet_4096", drop_init; eq_steps_1fs=1000, eq_steps_2fs=10000)

    geoms = [("bulk_4096", bulk_eq), ("slab_2700", slab_eq), ("droplet_4096", drop_eq)]

    esp_cutoffs = [0.70, 0.85, 1.00, 1.20, 1.50]
    esp_tols    = [1e-3, 5e-4, 2e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6]

    pme_presets = [
        ("dpme_p4_fs0.12_rt0.01",  4, 0.12, 0.01),
        ("dpme_p4_fs0.10_rt0.001", 4, 0.10, 0.001),
        ("dpme_p4_fs0.06_rt0.01",  4, 0.06, 0.01),
        ("dpme_p5_fs0.10_rt0.001", 5, 0.10, 0.001),
    ]

    rows = NamedTuple[]
    for (gname, gdata) in geoms
        println("\n=== Benchmarking $gname ===")
        # 1. Truncated force-switch reference at rc=1.00 nm (to show exact LJPME overhead)
        push!(rows, bench_case(gname, gdata, "fswitch_rc1.00_tol5e-4", "ForceSwitch", 1.00; tol=5e-4, nsteps=12000))
        push!(rows, bench_case(gname, gdata, "fswitch_rc1.00_tol1e-4", "ForceSwitch", 1.00; tol=1e-4, nsteps=12000))

        # 2. Full DispersionESP matrix
        for rc in esp_cutoffs
            for tol in esp_tols
                tag = @sprintf("desp_rc%.2f_tol%.0e", rc, tol)
                # Use fewer steps only on the heaviest ultra-fine droplet/slab meshes so total runtime stays brisk
                ns = (gname == "droplet_4096" && rc <= 0.85 && tol <= 1e-5) ? 4000 :
                     (tol <= 3e-6) ? 6000 : 10000
                wm = ns < 10000 ? 1000 : 2000
                try
                    push!(rows, bench_case(gname, gdata, tag, "DispersionESP", rc; tol=tol, warmup=wm, nsteps=ns))
                catch ex
                    @printf("SKIP %-12s %-26s : %s\n", gname, tag, sprint(showerror, ex))
                    flush(stdout)
                end
            end
        end

        # 3. DispersionPME reference presets at rc = 0.90, 1.00, 1.20, 1.50 nm
        for rc in (0.90, 1.00, 1.20, 1.50)
            for (pname, ord, fs, rtol) in pme_presets
                tag = @sprintf("%s_rc%.2f", pname, rc)
                ns = (fs <= 0.06 && gname != "bulk_4096") ? 3000 : 8000
                wm = ns < 8000 ? 500 : 1500
                try
                    push!(rows, bench_case(gname, gdata, tag, "DispersionPME", rc; tol=rtol, fs=fs, order=ord, warmup=wm, nsteps=ns))
                catch ex
                    @printf("SKIP %-12s %-26s : %s\n", gname, tag, sprint(showerror, ex))
                    flush(stdout)
                end
            end
        end
    end

    outpath = joinpath(OUTDIR, "guide_throughput.csv")
    open(outpath, "w") do io
        println(io, "system,tag,method,rc_nm,tol,fs_req_nm,order,mesh,dual_mesh,nsteps,steps_per_s,ns_per_day,hour_per_ns")
        for r in rows
            @printf(io, "%s,%s,%s,%.2f,%.6g,%.3f,%d,%s,%s,%d,%.2f,%.4f,%.6f\n",
                    r.system, r.tag, r.method, r.rc, r.tol, r.fs_req, r.order, r.mesh,
                    string(r.dual), r.nsteps, r.steps_s, r.ns_day, r.hr_ns)
        end
    end
    println("\nWrote $(length(rows)) rows to $outpath")
end

main()
