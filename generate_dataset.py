import os
import numpy as np
import dolfinx
from mpi4py import MPI
import time

# Import solver functions directly from emi_passive.py
from emi_passive import (
    get_shape_marker,
    create_geometry,
    create_physical_constants,
    setup_realistic_sources,
    setup_spaces_and_measures,
    create_variational_form_and_bcs,
    solve_emi_system
)

def geometry_randomizer(
    min_r: float = 0.15, 
    max_r: float = 0.35
) -> tuple:
    """
    Picks parameters for a random irregular cell geometry ensuring it
    stays completely inside the global domain [0,1] x [0,1].
    """
    
    base_r = np.random.uniform(min_r, max_r)

    # Generate 3 to 5 random irregular bumps
    num_bumps = np.random.randint(3,6)
    amplitudes = np.random.uniform(0.01, 0.04, num_bumps).tolist()
    phases = np.random.uniform(0.0, 2 * np.pi, num_bumps).tolist()

    # Calculate the absolute maximum radius to prevent boundary clipping
    max_radius = base_r + sum(amplitudes) + 1e-3

    # Pick a random center point ensuring the cell fits inside [0,1]^2
    x_c = np.random.uniform(max_radius, 1.0 - max_radius)
    y_c = np.random.uniform(max_radius, 1.0 - max_radius)

    
    return (x_c, y_c, base_r, amplitudes, phases)

def sample_submesh_at_points(
    mesh: dolfinx.mesh.Mesh, 
    function: dolfinx.fem.Function, 
    points_3d: np.ndarray,
    tree: dolfinx.geometry.BoundingBoxTree = None,
    colliding_cells: dolfinx.graph.adjacencylist = None
) -> np.ndarray:
    """
    Helper function to robustly evaluate a FEniCSx function at arbitrary 2D grid points.
    Handles cell collisions on the specific submesh domain.
    """
    
    if tree is None:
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
            
    vals = np.zeros(len(points_3d))
    if len(eval_points) > 0:
        # Enforce exact data types for the C++ backend
        pts_array = np.array(eval_points, dtype = np.float64)
        cells_array = np.array(eval_cells, dtype = np.int32)        
        
        eval_vals = function.eval(pts_array, cells_array)
        vals[point_indices] = eval_vals.flatten()
    
    # Returns the evaluated function values mapped to the target point indices
    return vals

def mesh_to_pixels(
    ue_sol: dolfinx.fem.Function, 
    ui_sol: dolfinx.fem.Function, 
    omega_e: dolfinx.mesh.Mesh, 
    omega_i: dolfinx.mesh.Mesh, 
    grid_resolution: int
) -> tuple:
    """
    Turns the irregular FEniCSx triangular submesh outputs into a structured pixel grid.
    """
    
    x_lin = np.linspace(0.0, 1.0, grid_resolution)
    y_lin = np.linspace(0.0, 1.0, grid_resolution)
    X, Y = np.meshgrid(x_lin, y_lin, indexing='ij')

    flat_points = np.vstack([X.ravel(), Y.ravel()]).T
    points_3d = np.zeros((len(flat_points), 3))
    points_3d[:, :2] = flat_points

    # Determine the discrete mask by checking collisions with the interior submesh
    tree_i = dolfinx.geometry.bb_tree(omega_i, omega_i.topology.dim)
    cell_candidates_i = dolfinx.geometry.compute_collisions_points(tree_i, points_3d)
    colliding_cells_i = dolfinx.geometry.compute_colliding_cells(omega_i, cell_candidates_i, points_3d)
    
    # Create a boolean mask strictly based on actual mesh topology
    inside_mask = np.array([len(colliding_cells_i.links(i)) > 0 for i in range(len(points_3d))])


    phi_flat = np.where(inside_mask, 1.0, 0.0)
    u_flat = np.zeros_like(phi_flat)
    
    inside_coords = points_3d[inside_mask]
    outside_coords = points_3d[~inside_mask]
    
    if len(inside_coords) > 0:
        u_flat[inside_mask] = sample_submesh_at_points(omega_i, ui_sol, inside_coords)
    if len(outside_coords) > 0:
        u_flat[~inside_mask] = sample_submesh_at_points(omega_e, ue_sol, outside_coords)
        
    phi = phi_flat.reshape((grid_resolution, grid_resolution))
    u_grid = u_flat.reshape((grid_resolution, grid_resolution))
    
    # Returns the 2D binary geometry mask (phi) and the interpolated voltage potential grid (u_grid)
    return phi, u_grid

def solve_single_sample(
    grid_res: int, 
    mesh_density: int
) -> tuple:
    """
    Executes the automated execution pipeline loop to harvest data pairs.
    """
    # Domain markers matching emi_passive.py
    int_marker = 2
    ext_marker = 3
    inter_marker = 4
    bnd_marker = 5
    
    # Constant physical parameters and finite element order
    val_sigma_i = 1.0
    val_sigma_e = 2.0
    val_gm = 1.0
    val_Cm = 1.0
    val_dt = 1.0e-2
    fem_element = ("Lagrange", 1)
    
    # Step 1: Generate a random cell shape
    shape_params = geometry_randomizer(min_r=0.15, max_r=0.25)
    x_c, y_c, base_r, amplitudes, phases = shape_params
    
    # Step 2: Build geometry mesh and extract submeshes via emi_passive
    marker_fn = get_shape_marker(
        shape_type = "irregular_cell",
        x_c = x_c, y_c = y_c, base_r = base_r,
        amplitudes = amplitudes, phases = phases
    )
    
    (omega, omega_e, omega_i, ct, ft, interior_to_parent, exterior_to_parent, e_vertex_to_parent
    ) = create_geometry(
    mesh_density, marker_fn, int_marker, ext_marker, inter_marker, bnd_marker, comm=MPI.COMM_SELF
    )

    # Step 3: Define physical constants
    (T, sigma_e, sigma_i) = create_physical_constants(omega, omega_e, omega_i, val_sigma_e, val_sigma_i, val_gm)
    
    # Step 4: Set up function spaces and measures
    (Ve, Vi, ue, ui, ve, vi, tr_ue, tr_ui, tr_ve, tr_vi, dxE, dxI, dGamma, e_res, i_res
    ) = setup_spaces_and_measures(
    omega, omega_e, omega_i, ct, ft, int_marker, ext_marker, inter_marker, fem_element
    )

    # Step 5: Setup sources
    (f, f_e, f_i) = setup_realistic_sources(omega, omega_e, omega_i)
    
    # Step 6: Create a, L and BCs
    a, L, bc = create_variational_form_and_bcs(
        omega, omega_e, omega_i, ft, Ve, ue, ui, ve, vi, 
        tr_ue, tr_ui, tr_ve, tr_vi, dxE, dxI, dGamma,
        f, f_e, f_i, e_vertex_to_parent, exterior_to_parent, 
        bnd_marker, sigma_e, sigma_i, T
    )
    
    # Step 7: Solve the system
    ue_sol, ui_sol = solve_emi_system(
        a, L, bc, Ve, Vi, omega_e, omega_i, 
        sigma_e, sigma_i,
        ue, ui, ve, vi, dxE, dxI, 
        interior_to_parent, exterior_to_parent
    )
    
    # Step 8: Sample continuous mesh results onto uniform pixel arrays
    phi, u_grid = mesh_to_pixels(ue_sol, ui_sol, omega_e, omega_i, grid_res)
    
    # Returns the structured geometry mask and voltage field arrays for a single generated sample
    return phi, u_grid

def build_fno_dataset_parallel(
    total_samples: int, 
    grid_res: int, 
    mesh_density: int
) -> None:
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
        # Uses np.expand_dims to insert the channel dimension at axis 1
        local_inputs_arr = np.expand_dims(np.array(local_inputs, dtype=np.float32), axis = 1)
        local_targets_arr = np.expand_dims(np.array(local_targets, dtype=np.float32), axis = 1)
    else:
        # Failsafe for rank that generated 0 samples. Shape is now (0, 1, H, W)
        local_inputs_arr = np.empty((0, 1, grid_res, grid_res), dtype=np.float32)
        local_targets_arr = np.empty((0, 1, grid_res, grid_res), dtype=np.float32)

    # Gather data from all MPI ranks to Rank 0
    all_inputs = comm.gather(local_inputs_arr, root=0)
    all_targets = comm.gather(local_targets_arr, root=0)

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
            final_inputs = np.concatenate(valid_inputs, axis=0)
            final_targets = np.concatenate(valid_targets, axis=0)
    
            # Save dataset to disk
            output_filename = "digicells_fno_dataset.npz"
            np.savez_compressed(output_filename, inputs=final_inputs, targets=final_targets)
            print(f"Saved completed dataset array block to {output_filename}")
        else:
            print("Error: No valid samples were generated across any rank")


if __name__ == "__main__":
    start_time = time.perf_counter()
    
    # Control panel
    total_samples = 1000
    grid_res = 128
    mesh_density = 128

    # Build the dataset
    # Run code:
    # mpirun -n {number of CPUs} python generate_dataset.py
    build_fno_dataset_parallel(total_samples, grid_res, mesh_density)
    
    comm = MPI.COMM_WORLD
    if comm.Get_rank() == 0:
        elapsed_time = time.perf_counter() - start_time
        print(f"Solved sample in {elapsed_time:.3f} seconds")