"""
Generates the FNO dataset with FEniCSx.

Every sample is solved ONCE on a mesh with MESH_DENSITY cells per side and then
sampled onto every grid in config.GRIDS, so sample k is the same cell at every
resolution. Sample k always gets the same random shape (seeded by SEED and k),
independent of how many MPI ranks you use.

Each rank writes its own part file; rank 0 merges them into
    <out>/dataset_g<res>.npz   inputs (N,1,res,res) mask, targets (N,1,res,res) u, ids
    <out>/dataset_info.npz     ids, failed ids, shape parameters, timings per sample

Run in Docker:
    mpirun -n 12 python3 generate_dataset.py
    mpirun -n 12 python3 generate_dataset.py --n-samples 24 --out data_pilot   (pilot run)
"""
import argparse
import os
import time

import numpy as np
import dolfinx
from mpi4py import MPI

import config as C
from emi_passive import (
    get_shape_marker,
    create_geometry,
    create_physical_constants,
    setup_realistic_sources,
    setup_spaces_and_measures,
    create_variational_form_and_bcs,
    solve_emi_system,
)

MAX_BUMPS = C.N_BUMPS[1]
N_PARAMS = 3 + 2 * MAX_BUMPS
TIME_COLUMNS = ["geometry", "solve", "sample", "total"]


def geometry_randomizer(rng: np.random.Generator,
                        min_r: float = C.MIN_R,
                        max_r: float = C.MAX_R) -> tuple:
    """
    Picks parameters for a random irregular cell that stays completely
    inside the unit square.
    """
    base_r = rng.uniform(min_r, max_r)
    num_bumps = int(rng.integers(C.N_BUMPS[0], C.N_BUMPS[1] + 1))
    amplitudes = rng.uniform(C.BUMP_AMP[0], C.BUMP_AMP[1], num_bumps).tolist()
    phases = rng.uniform(0.0, 2 * np.pi, num_bumps).tolist()

    # Largest possible radius, so the cell never touches the outer boundary
    max_radius = base_r + sum(amplitudes) + 1e-3
    x_c = rng.uniform(max_radius, 1.0 - max_radius)
    y_c = rng.uniform(max_radius, 1.0 - max_radius)
    return x_c, y_c, base_r, amplitudes, phases


def pack_params(x_c, y_c, base_r, amplitudes, phases) -> np.ndarray:
    """Fixed-length vector [x_c, y_c, r0, A_1..A_5, phi_1..phi_5]; unused bumps are 0."""
    p = np.zeros(N_PARAMS)
    p[:3] = (x_c, y_c, base_r)
    p[3:3 + len(amplitudes)] = amplitudes
    p[3 + MAX_BUMPS:3 + MAX_BUMPS + len(phases)] = phases
    return p


def first_colliding_cell(mesh: dolfinx.mesh.Mesh, points_3d: np.ndarray) -> np.ndarray:
    """
    For each point, the index of the first mesh cell that contains it, or -1.
    Vectorized: no Python loop over points.
    """
    tree = dolfinx.geometry.bb_tree(mesh, mesh.topology.dim)
    candidates = dolfinx.geometry.compute_collisions_points(tree, points_3d)
    colliding = dolfinx.geometry.compute_colliding_cells(mesh, candidates, points_3d)
    cells = np.full(len(points_3d), -1, dtype=np.int32)
    try:
        offsets = np.asarray(colliding.offsets)
        found = (offsets[1:] - offsets[:-1]) > 0
        cells[found] = np.asarray(colliding.array)[offsets[:-1][found]]
    except AttributeError:
        # Fallback for dolfinx versions without .offsets/.array (slower)
        for i in range(len(points_3d)):
            links = colliding.links(i)
            if len(links) > 0:
                cells[i] = links[0]
    return cells


def mesh_to_pixels(ue_sol, ui_sol, omega_e, omega_i, grid_resolution: int) -> tuple:
    """
    Samples the FEniCSx solution on a grid_resolution x grid_resolution grid.
    Array index [i, j] = point (x_i, y_j). Points inside an intracellular
    triangle (including points exactly on the membrane) get mask 1 and u_i,
    all others mask 0 and u_e.
    Returns (phi, u_grid, number of points that were found in neither submesh).
    """
    lin = np.linspace(0.0, 1.0, grid_resolution)
    X, Y = np.meshgrid(lin, lin, indexing="ij")
    points = np.zeros((grid_resolution * grid_resolution, 3), dtype=np.float64)
    points[:, 0] = X.ravel()
    points[:, 1] = Y.ravel()

    cells_i = first_colliding_cell(omega_i, points)
    inside = cells_i >= 0

    u_flat = np.zeros(len(points))
    if inside.any():
        u_flat[inside] = ui_sol.eval(np.ascontiguousarray(points[inside]),
                                     np.ascontiguousarray(cells_i[inside])).ravel()

    n_missing = 0
    outside_points = np.ascontiguousarray(points[~inside])
    if len(outside_points) > 0:
        cells_e = first_colliding_cell(omega_e, outside_points)
        ok = cells_e >= 0
        vals = np.zeros(len(outside_points))
        if ok.any():
            vals[ok] = ue_sol.eval(np.ascontiguousarray(outside_points[ok]),
                                   np.ascontiguousarray(cells_e[ok])).ravel()
        u_flat[~inside] = vals
        n_missing = int((~ok).sum())

    phi = inside.astype(np.float32).reshape(grid_resolution, grid_resolution)
    u_grid = u_flat.astype(np.float32).reshape(grid_resolution, grid_resolution)
    return phi, u_grid, n_missing


def solve_single_sample(sample_id: int, mesh_density: int, grids: list) -> tuple:
    """
    Builds, solves and pixelizes sample number `sample_id`.
    Returns (fields, params, times, n_missing) where fields[res] = (phi, u).
    """
    rng = np.random.default_rng([C.SEED, sample_id])
    t0 = time.perf_counter()

    # 1. Random cell shape and mesh
    x_c, y_c, base_r, amplitudes, phases = geometry_randomizer(rng)
    marker_fn = get_shape_marker(
        shape_type="irregular_cell",
        x_c=x_c, y_c=y_c, base_r=base_r,
        amplitudes=amplitudes, phases=phases,
    )
    (omega, omega_e, omega_i, ct, ft, interior_to_parent, exterior_to_parent, e_vertex_to_parent
     ) = create_geometry(mesh_density, marker_fn, C.INT_MARKER, C.EXT_MARKER,
                         C.INTER_MARKER, C.BND_MARKER, comm=MPI.COMM_SELF)
    t1 = time.perf_counter()

    # 2. Spaces, forms, assembly and solve
    T, sigma_e, sigma_i = create_physical_constants(omega, omega_e, omega_i, C.SIGMA_E, C.SIGMA_I, C.G_M)
    (Ve, Vi, ue, ui, ve, vi, tr_ue, tr_ui, tr_ve, tr_vi, dxE, dxI, dGamma, e_res, i_res
     ) = setup_spaces_and_measures(omega, omega_e, omega_i, ct, ft, C.INT_MARKER,
                                   C.EXT_MARKER, C.INTER_MARKER, C.FEM_ELEMENT)
    f, f_e, f_i = setup_realistic_sources(omega, omega_e, omega_i)
    a, L, bc = create_variational_form_and_bcs(
        omega, omega_e, omega_i, ft, Ve, ue, ui, ve, vi,
        tr_ue, tr_ui, tr_ve, tr_vi, dxE, dxI, dGamma,
        f, f_e, f_i, e_vertex_to_parent, exterior_to_parent,
        C.BND_MARKER, sigma_e, sigma_i, T,
    )
    ue_sol, ui_sol = solve_emi_system(
        a, L, bc, Ve, Vi, omega_e, omega_i, sigma_e, sigma_i,
        ue, ui, ve, vi, dxE, dxI, interior_to_parent, exterior_to_parent,
    )
    t2 = time.perf_counter()

    # 3. Sample onto every requested grid
    fields = {}
    n_missing = 0
    for res in grids:
        phi, u, miss = mesh_to_pixels(ue_sol, ui_sol, omega_e, omega_i, res)
        fields[res] = (phi, u)
        n_missing += miss
    t3 = time.perf_counter()

    times = {"geometry": t1 - t0, "solve": t2 - t1, "sample": t3 - t2, "total": t3 - t0}
    params = pack_params(x_c, y_c, base_r, amplitudes, phases)
    return fields, params, times, n_missing


def merge_parts(out_dir: str, part_dir: str, size: int, grids: list, mesh_density: int) -> None:
    """Rank 0 only: combine the part files, sorted by sample id."""
    parts = [np.load(os.path.join(part_dir, f"part_rank{r}.npz")) for r in range(size)]

    ids = np.concatenate([p["ids"] for p in parts])
    order = np.argsort(ids)
    ids = ids[order]
    failed = np.sort(np.concatenate([p["failed"] for p in parts]))
    params = np.concatenate([p["params"] for p in parts])[order]
    times = np.concatenate([p["times"] for p in parts])[order]

    for res in grids:
        phi = np.concatenate([p[f"phi_{res}"] for p in parts])[order][:, None]
        u = np.concatenate([p[f"u_{res}"] for p in parts])[order][:, None]
        path = C.dataset_path(res, out_dir)
        np.savez(path, inputs=phi, targets=u, ids=ids)
        print(f"Saved {path}: {phi.shape}")

    np.savez(os.path.join(out_dir, "dataset_info.npz"),
             ids=ids, failed=failed, params=params, times=times,
             time_columns=np.array(TIME_COLUMNS), mesh_density=mesh_density,
             grids=np.array(grids), seed=C.SEED)

    total = times[:, 3] if len(times) else np.zeros(1)
    print("\n================ DATASET SUMMARY ================")
    print(f"Samples OK:     {len(ids)}")
    print(f"Samples failed: {len(failed)} {failed.tolist() if len(failed) else ''}")
    print(f"Mesh density:   {mesh_density}   grids: {grids}")
    print(f"Time per sample (one core): {total.mean():.2f} +- {total.std():.2f} s "
          f"(solve {times[:, 1].mean():.2f} s, sampling {times[:, 2].mean():.2f} s)")
    print(f"Total CPU time: {total.sum() / 3600:.2f} core-hours")
    print("=================================================")


def build_dataset(n_samples: int, mesh_density: int, grids: list, out_dir: str) -> None:
    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()

    part_dir = os.path.join(out_dir, "parts")
    if rank == 0:
        os.makedirs(part_dir, exist_ok=True)
    comm.Barrier()

    # Round-robin: rank r solves samples r, r + size, r + 2*size, ...
    my_ids = np.arange(rank, n_samples, size)

    ok_ids, failed, params, times = [], [], [], []
    fields = {res: ([], []) for res in grids}

    for k, sid in enumerate(my_ids, start=1):
        try:
            f, p, t, miss = solve_single_sample(int(sid), mesh_density, grids)
        except Exception as e:
            print(f"[Rank {rank}] Sample {sid} skipped: {e}", flush=True)
            failed.append(int(sid))
            continue
        if miss > 0:
            print(f"[Rank {rank}] Warning: sample {sid} had {miss} grid points outside both submeshes", flush=True)
        ok_ids.append(int(sid))
        params.append(p)
        times.append([t[c] for c in TIME_COLUMNS])
        for res in grids:
            fields[res][0].append(f[res][0])
            fields[res][1].append(f[res][1])
        print(f"[Rank {rank}] {k}/{len(my_ids)} done (sample {sid}, {t['total']:.2f} s)", flush=True)

    part = {
        "ids": np.array(ok_ids, dtype=np.int64),
        "failed": np.array(failed, dtype=np.int64),
        "params": np.array(params, dtype=np.float64).reshape(-1, N_PARAMS),
        "times": np.array(times, dtype=np.float64).reshape(-1, len(TIME_COLUMNS)),
    }
    for res in grids:
        part[f"phi_{res}"] = np.array(fields[res][0], dtype=np.float32).reshape(-1, res, res)
        part[f"u_{res}"] = np.array(fields[res][1], dtype=np.float32).reshape(-1, res, res)
    np.savez(os.path.join(part_dir, f"part_rank{rank}.npz"), **part)

    comm.Barrier()
    if rank == 0:
        merge_parts(out_dir, part_dir, size, grids, mesh_density)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-samples", type=int, default=C.N_SAMPLES)
    parser.add_argument("--mesh", type=int, default=C.MESH_DENSITY)
    parser.add_argument("--grids", type=int, nargs="+", default=C.GRIDS)
    parser.add_argument("--out", default=C.DATA_DIR)
    args = parser.parse_args()

    start = time.perf_counter()
    build_dataset(args.n_samples, args.mesh, args.grids, args.out)

    if MPI.COMM_WORLD.Get_rank() == 0:
        print(f"Total wall time: {time.perf_counter() - start:.1f} s "
              f"with {MPI.COMM_WORLD.Get_size()} ranks")
