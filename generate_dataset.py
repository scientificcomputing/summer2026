import os
import numpy as np
import dolfinx
from mpi4py import MPI
import time

# Import solver functions directly from emi_passive.py
from emi_passive import (
    create_geometry,
    setup_realistic_souces,
    setup_spaces_and_measures,
    create_variational_form_and_bcs,
    solve_emi_system
)

def geometry_randomizer(min_size: float = 0.2, max_size: float = 0.6) -> tuple:
    """
    Picks a random rectangular cell geometry ensuring it stays completely 
    inside the global domain [0, 1] x [0, 1].
    """
    # 1. Pick a random width and height within allowed limits
    width = np.random.uniform(min_size, max_size)
    height = np.random.uniform(min_size, max_size)
    
    # 2. Pick a random center point (x, y) such that the rectangle fits inside [0,1]^2
    x_center = np.random.uniform(width / 2.0, 1.0 - (width / 2.0))
    y_center = np.random.uniform(height / 2.0, 1.0 - (height / 2.0))
    
    # 3. Calculate resulting boundaries
    x_L = x_center - (width / 2.0)
    x_U = x_center + (width / 2.0)
    y_L = y_center - (height / 2.0)
    y_U = y_center + (height / 2.0)
    
    return (x_L, x_U, y_L, y_U)


def sample_submesh_at_points(mesh, function, points: np.ndarray) -> np.ndarray:
    """
    Helper function to robustly evaluate a FEniCSx function at arbitrary 2D grid points.
    Handles cell collisions on the specific submesh domain.
    """
    points_3d = np.zeros((len(points), 3))
    points_3d[:, :2] = points
    
    tree = dolfinx.geometry.bb_tree(mesh, mesh.topology.dim)
    cell_candidates = dolfinx.geometry.compute_collisions_points(tree, points_3d)
    colliding_cells = dolfinx.geometry.compute_colliding_cells(mesh, cell_candidates, points_3d)
    
    eval_points = []
    eval_cells = []
    point_indices = []
    
    for i, point in enumerate(points_3d):
        if len(colliding_cells.links(i)) > 0:
            eval_points.append(point)
            eval_cells.append(colliding_cells.links(i)[0])
            point_indices.append(i)
            
    vals = np.zeros(len(points))
    if len(eval_points) > 0:
        eval_vals = function.eval(np.array(eval_points), np.array(eval_cells))
        vals[point_indices] = eval_vals.flatten()
        
    return vals


def mesh_to_pixels(ui_sol, ue_sol, omega_i, omega_e, boundaries: tuple, grid_resolution: int) -> tuple:
    """
    Turns the irregular FEniCSx triangular submesh outputs into a structured pixel grid.
    """
    x_L, x_U, y_L, y_U = boundaries
    
    x_lin = np.linspace(0.0, 1.0, grid_resolution)
    y_lin = np.linspace(0.0, 1.0, grid_resolution)
    
    X, Y = np.meshgrid(x_lin, y_lin, indexing='ij')
    flat_points = np.vstack([X.ravel(), Y.ravel()]).T
    
    inside_mask = (
        (flat_points[:, 0] >= x_L) & (flat_points[:, 0] <= x_U) &
        (flat_points[:, 1] >= y_L) & (flat_points[:, 1] <= y_U)
    )
    
    phi_flat = np.where(inside_mask, 1.0, 0.0)
    u_flat = np.zeros_like(phi_flat)
    
    inside_coords = flat_points[inside_mask]
    outside_coords = flat_points[~inside_mask]
    
    if len(inside_coords) > 0:
        u_flat[inside_mask] = sample_submesh_at_points(omega_i, ui_sol, inside_coords)
    if len(outside_coords) > 0:
        u_flat[~inside_mask] = sample_submesh_at_points(omega_e, ue_sol, outside_coords)
        
    phi = phi_flat.reshape((grid_resolution, grid_resolution))
    u_grid = u_flat.reshape((grid_resolution, grid_resolution))
    
    return phi, u_grid


def solve_single_sample(grid_res: int, mesh_density: int):
    """
    Executes the automated execution pipeline loop to harvest data pairs.
    """
    # Domain markers matching emi_passive.py
    int_marker = 2
    ext_marker = 3
    inter_marker = 4
    bnd_marker = 5
    
    # Constant physical parameters and finite element order
    sigma_i = 1.0
    sigma_e = 2.0
    Cm = 1.0
    dt = 1.0e-2
    fem_element = ("Lagrange", 1)
    
    # Step 1: Generate a random cell shape
    bounds = geometry_randomizer(min_size=0.15, max_size=0.55)
    x_L, x_U, y_L, y_U = bounds
    
    # Step 2: Build geometry mesh and extract submeshes via emi_passive
    (
        omega, omega_i, omega_e, ct, ft, 
        interior_to_parent, exterior_to_parent, e_vertex_to_parent
    ) = create_geometry(
        mesh_density, x_L, x_U, y_L, y_U, 
        int_marker, ext_marker, inter_marker, bnd_marker, comm=MPI.COMM_SELF
    )
    
    # Step 3: Set up function spaces and measures
    (
        Vi, Ve, ui, ue, vi, ve, 
        tr_ui, tr_ue, tr_vi, tr_ve, 
        dxI, dxE, dGamma, i_res, e_res
    ) = setup_spaces_and_measures(
        omega, omega_i, omega_e, ct, ft, 
        int_marker, ext_marker, inter_marker, fem_element
    )

    # Step 4: Setup sources
    f, f_e, f_i = setup_realistic_souces(omega, omega_i, omega_e)
    
    # Step 5: Create a, L and BCs
    a, L, bc = create_variational_form_and_bcs(
        omega, omega_i, omega_e, ft, Ve, ui, ue, vi, ve, 
        tr_ui, tr_ue, tr_vi, tr_ve, dxI, dxE, dGamma,
        f, f_e, f_i, e_vertex_to_parent, exterior_to_parent, 
        bnd_marker, sigma_i, sigma_e, Cm, dt
    )
    
    # Step 6: Solve the system
    ui_sol, ue_sol = solve_emi_system(
        a, L, bc, Vi, Ve, omega, omega_i, omega_e, 
        sigma_e, sigma_i, Cm, dt,
        ui, ue, vi, ve, dxI, dxE, 
        interior_to_parent, exterior_to_parent
    )
    
    # Step 7: Sample continuous mesh results onto uniform pixel arrays
    phi, u_grid = mesh_to_pixels(ui_sol, ue_sol, omega_i, omega_e, bounds, grid_res)
    
    return phi, u_grid


    

def build_fno_dataset_parallel(total_samples: int, grid_res: int, mesh_density: int):
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    # Re-seed random number generator per process for distinct goemetries
    np.random.seed(int(time.time()) + rank * 1000)

    # Divide sample workload across available processes
    local_num_samples = total_samples // size + (1 if rank < total_samples % size else 0)

    local_inputs = []
    local_targets = []

    count = 0
    for _ in range(local_num_samples):
        try:
            phi, u_grid = solve_single_sample(grid_res, mesh_density)
            local_inputs.append(phi)
            local_targets.append(u_grid)
            count += 1
            print(f"[Rank {rank}] Generated sample {count}/{local_num_samples}")
        except Exception as e:
            print(f"[Rank {rank}] Sample skipped due to solver/mesh error: {e}")
            continue

    # Convert to numpy arrays
    if len(local_inputs) > 0:
        local_inputs_arr = np.array(local_inputs, dtype=np.float32)[..., np.newaxis]
        local_targets_arr = np.array(local_targets, dtype=np.float32)[..., np.newaxis]
    else:
        # Failsafe for rank that generated 0 samples
        local_inputs_arr = np.empty((0, grid_res, grid_res, 1), dtype=np.float32)
        local_targets_arr = np.empty((0, grid_res, grid_res, 1), dtype=np.float32)

    # Gather data from all MPI ranks to Rank 0
    all_inputs = comm.gather(local_inputs, root=0)
    all_targets = comm.gather(local_targets, root=0)

    if rank == 0:
        # Filter out empty arrays before concatenating
        valid_inputs = []
        for arr in all_inputs:
            temp_arr = np.asarray(arr)
            if temp_arr.size > 0:
                valid_inputs.append(temp_arr)

        valid_targets = []
        for arr in all_targets:
            temp_arr = np.asarray(arr)
            if temp_arr.size > 0:
                valid_targets.append(temp_arr)
        
        
        if valid_inputs:
            final_inputs = np.concatenate(all_inputs, axis=0)
            final_targets = np.concatenate(all_targets, axis=0)
    
            # Save dataset to disk
            output_filename = "digicells_fno_dataset.npz"
            np.savez_compressed(output_filename, inputs=final_inputs, targets=final_targets)
            print(f"Saved completed dataset array block to {output_filename}")
        else:
            print("Error: No valid samples were generated across any rank")


if __name__ == "__main__":
    start_time = time.perf_counter()
    build_fno_dataset_parallel(total_samples=10, grid_res=64, mesh_density=32)
    
    comm = MPI.COMM_WORLD
    if comm.Get_rank() == 0:
        elapsed_time = time.perf_counter() - start_time
        print(f"Solved sample in {elapsed_time:.3f} seconds")