from mpi4py import MPI
from petsc4py import PETSc
import dolfinx
import ufl
from ufl import (
    inner,
    grad,
    TestFunctions,
    TrialFunctions,
    FacetNormal,
    MixedFunctionSpace,
    sin,
    pi,
    extract_blocks,
    Measure,
    SpatialCoordinate,
    cos,
    div,
)
import numpy as np
import scifem


def create_geometry(
    M: int, x_L: float, x_U: float, y_L: float, y_U: float, 
    interior_marker: int, exterior_marker: int, 
    interface_marker: int, boundary_marker: int, comm=MPI.COMM_WORLD
) -> tuple:
    """
    Creates the physical 2D domain, defines the cell membrane,
    and extracts the submeshes for the intracellular and extracellular domains.
    """

    # --- 1. Define the bounds of the cell ---
    def lower_bound(x, i, bound, tol=1e-12):
        return x[i] >= bound - tol

    def upper_bound(x, i, bound, tol=1e-12):
        return x[i] <= bound + tol

    def omega_interior_marker(x, tol=1e-12):
        # Defines a rectangular box representing the cell based on the given coordinates
        return (
            lower_bound(x, 0, x_L, tol=tol)
            & lower_bound(x, 1, y_L, tol=tol)
            & upper_bound(x, 0, x_U, tol=tol)
            & upper_bound(x, 1, y_U, tol=tol)
        )

    # --- 2. Create the main mesh ---
    omega = dolfinx.mesh.create_unit_square(
        comm, M, M, ghost_mode=dolfinx.mesh.GhostMode.shared_facet
    )

    # --- 3. Locate and tag subdomains (Cell Tags)
    interior_cells = dolfinx.mesh.locate_entities(
        omega, omega.topology.dim, omega_interior_marker
    )

    cell_map = omega.topology.index_map(omega.topology.dim)
    num_cells_local = cell_map.size_local + cell_map.num_ghosts
    cell_marker = np.full(num_cells_local, exterior_marker, dtype=np.int32)
    cell_marker[interior_cells] = interior_marker

    ct = dolfinx.mesh.meshtags(
        omega, omega.topology.dim, np.arange(num_cells_local, dtype=np.int32), cell_marker
    )

    # --- 4. Extract separate submeshes for interior and exterior ---
    # Scifem is used here because the primal one-field formulation requires strictly separated domains
    omega_i, interior_to_parent, _, _, _ = scifem.extract_submesh(
        omega, ct, interior_marker
    )
    omega_e, exterior_to_parent, e_vertex_to_parent, _, _ = scifem.extract_submesh(
        omega, ct, exterior_marker
    )

    # --- 5. Find and tag the interfaces and boundaries (Facet Tags) ---
    gamma_facets = scifem.find_interface(ct, interior_marker, exterior_marker)

    omega.topology.create_connectivity(omega.topology.dim - 1, omega.topology.dim)
    exterior_facets = dolfinx.mesh.exterior_facet_indices(omega.topology)
    
    facet_map = omega.topology.index_map(omega.topology.dim - 1)
    num_facets_local = facet_map.size_local + facet_map.num_ghosts
    facets = np.arange(num_facets_local, dtype=np.int32)
    
    marker = np.full_like(facets, -1, dtype=np.int32)
    
    marker[gamma_facets] = interface_marker
    marker[exterior_facets] = boundary_marker
    marker_filter = np.flatnonzero(marker != -1).astype(np.int32)
    
    ft = dolfinx.mesh.meshtags(
        omega, omega.topology.dim - 1, marker_filter, marker[marker_filter]
    )
    ft.name = "interface_marker"

    return(omega, omega_i, omega_e, ct, ft, 
        interior_to_parent, exterior_to_parent, e_vertex_to_parent)

def setup_spaces_and_measures(
    omega: dolfinx.mesh.Mesh,
    omega_i: dolfinx.mesh.Mesh,
    omega_e: dolfinx.mesh.Mesh,
    ct: dolfinx.mesh.MeshTags,
    ft: dolfinx.mesh.MeshTags,
    interior_marker: int,
    exterior_marker: int,
    interface_marker: int,
    fem_element: tuple
) -> tuple:
    """
    Sets up the function spaces (Lagrange), integration measures (dx, dS),
    and Trial/Test functions required for the variational formulation.
    """
    
    # --- 1. Create an integration measure over Omega ---
    dx = Measure("dx", domain=omega, subdomain_data=ct)
    dxI = dx(interior_marker)
    dxE = dx(exterior_marker)

    # --- 2. Sett up the mixed funciton space ---
    Vi = dolfinx.fem.functionspace(omega_i, fem_element)
    Ve = dolfinx.fem.functionspace(omega_e, fem_element)
    W = MixedFunctionSpace(Vi, Ve)
    vi, ve = TestFunctions(W)
    ui, ue = TrialFunctions(W)

    # --- 3. Preparing for integration over Gamma: Restrict u_e, u_i, v_e and v_i to the interface
    i_res = "+" if interior_marker < exterior_marker else "-"
    e_res = "-" if interior_marker < exterior_marker else "+"
    ordered_integration_data = scifem.compute_interface_data(ct, ft.find(interface_marker))
    interface_tag = 2
    dGamma = Measure(
        "dS",
        domain=omega,
        subdomain_data=[(interface_tag, ordered_integration_data.flatten())],
        subdomain_id=interface_tag,
    )

    # --- 4. Define the trace operators on the interface for each funciton ---
    tr_ui = ui(i_res)
    tr_ue = ue(e_res)
    tr_vi = vi(i_res)
    tr_ve = ve(e_res)

    # Returns the building blocks needed to write the math equations (Variational Form)
    return (Vi, Ve, ui, ue, vi, ve, tr_ui, tr_ue, tr_vi, tr_ve, dxI, dxE, dGamma, i_res, e_res)

def setup_mms_sources(
    omega: dolfinx.mesh.Mesh,
    omega_i: dolfinx.mesh.Mesh,
    omega_e: dolfinx.mesh.Mesh,
    x_L: float,
    x_U: float,
    y_L: float,
    y_U: float,
    sigma_i_val: float,
    sigma_e_val: float,
    Cm_val: float,
    dt_val: float,
    e_res: str
) -> tuple:
    """
    Computes the manufactured exact solutions and their corresponding 
    source terms (f, f_e, f_i) for the Method of Manufactured Solutions (MMS) test.
    """
    
    # --- 1. Define physical constants as FEniCSx Constants ---
    sigma_e = dolfinx.fem.Constant(omega_e, sigma_e_val)
    sigma_i = dolfinx.fem.Constant(omega_i, sigma_i_val)
    Cm = dolfinx.fem.Constant(omega, Cm_val)
    dt = dolfinx.fem.Constant(omega, dt_val)

    # --- 2. Define the exact solution ---
    x, y = SpatialCoordinate(omega)
    ue_exact = sin(pi * (x + y))
    ui_exact = sigma_e / sigma_i * ue_exact + cos(pi * (x - x_L) * (x - x_U)) * cos(
        pi * (y - y_L) * (y - y_U)
    )

    # --- 3. Using the method of manufactured solution to find the source terms ---
    n = FacetNormal(omega)
    n_e = n(e_res)
    Im = sigma_e * inner(grad(ue_exact), n_e)
    T = Cm / dt
    f = ui_exact - ue_exact - 1 / T * Im
    f_e = -div(sigma_e * grad(ue_exact))
    f_i = -div(sigma_i * grad(ui_exact))
    
    # Returns the source terms and the exact solutions for error evaluation
    return (f, f_e, f_i, ue_exact, ui_exact)

def setup_realistic_souces(omega: dolfinx.mesh.Mesh, omega_i: dolfinx.mesh.Mesh, omega_e: dolfinx.mesh.Mesh) -> tuple:
    f = dolfinx.fem.Constant(omega, 0.0)
    f_e = dolfinx.fem.Constant(omega_e, 0.0)
    f_i = dolfinx.fem.Constant(omega_i, 0.0)

    return (f, f_e, f_i)

def create_variational_form_and_bcs(
    omega: dolfinx.mesh.Mesh,
    omega_i: dolfinx.mesh.Mesh,
    omega_e: dolfinx.mesh.Mesh,
    ft: dolfinx.mesh.MeshTags,
    Ve: dolfinx.fem.FunctionSpace,
    ui: ufl.Argument,
    ue: ufl.Argument,
    vi: ufl.Argument,
    ve: ufl.Argument,
    tr_ui: any,
    tr_ue: any,
    tr_vi: any,
    tr_ve: any,
    dxI: ufl.Measure,
    dxE: ufl.Measure,
    dGamma: ufl.Measure,
    f: any,
    f_e: ufl.core.expr.Expr,
    f_i: ufl.core.expr.Expr,
    e_vertex_to_parent: np.ndarray,
    exterior_to_parent: np.ndarray,
    boundary_marker: int,
    val_sigma_i: float,
    val_sigma_e: float,
    val_Cm: float,
    val_dt: float
) -> tuple:
    """
    Defines the bilinear (a) and linear (L) forms for the EMI equations,
    and applies the Dirichlet boundary conditions on the exterior domain.
    """
    
    # --- 1. Define physical constants as FEniCSx Constants ---
    sigma_i = dolfinx.fem.Constant(omega_i, val_sigma_i)
    sigma_e = dolfinx.fem.Constant(omega_e, val_sigma_e)
    Cm = dolfinx.fem.Constant(omega, val_Cm)
    dt = dolfinx.fem.Constant(omega, val_dt)
    
    T = Cm / dt

    # --- 2. Define the variational formula with the bilinear form "a" and the linear form "L" ---
    a = sigma_e * inner(grad(ue), grad(ve)) * dxE
    a += sigma_i * inner(grad(ui), grad(vi)) * dxI
    a += T * (tr_ue - tr_ui) * tr_ve * dGamma
    a += T * (tr_ui - tr_ue) * tr_vi * dGamma
    L = T * inner(f, (tr_vi - tr_ve)) * dGamma
    L += f_e * ve * dxE
    L += f_i * vi * dxI

    # --- 3. Impose a Dirichlet boundary condition ---
    sub_tag, _ = scifem.transfer_meshtags_to_submesh(
        ft, omega_e, e_vertex_to_parent, exterior_to_parent
    )


    # --- 4. Locate the degree of freedom that we want to constrain ---
    omega_e.topology.create_connectivity(omega_e.topology.dim - 1, omega_e.topology.dim)
    bc_dofs = dolfinx.fem.locate_dofs_topological(
        Ve, omega_e.topology.dim - 1, sub_tag.find(boundary_marker)
    )
    
    # --- 5. Interpolate the exact solution into the appropriate function space ---
    u_bc = dolfinx.fem.Function(Ve)
    u_bc.interpolate(lambda x: x[0])
    bc = dolfinx.fem.dirichletbc(u_bc, bc_dofs)
    
    # Returns the equations (a, L) and the boundary condition object (bc)
    return (a, L, bc)

def solve_emi_system(
    a: ufl.Form,
    L: ufl.Form,
    bc: dolfinx.fem.DirichletBC,
    Vi: dolfinx.fem.FunctionSpace,
    Ve: dolfinx.fem.FunctionSpace,
    omega: dolfinx.mesh.Mesh,
    omega_i: dolfinx.mesh.Mesh,
    omega_e: dolfinx.mesh.Mesh,
    val_sigma_e: float,
    val_sigma_i: float,
    val_Cm: float,
    val_dt: float,
    ui: ufl.Argument,
    ue: ufl.Argument,
    vi: ufl.Argument,
    ve: ufl.Argument,
    dxI: ufl.Measure,
    dxE: ufl.Measure,
    interior_to_parent: np.ndarray, 
    exterior_to_parent: np.ndarray
) -> tuple:
    """
    Assembles and solves the linear system using PETSc, 
    and returns the computed potential fields for the interior and exterior domains.
    """
    
    # --- 1. Define physical constants as FEniCSx Constants ---
    sigma_i = dolfinx.fem.Constant(omega_i, val_sigma_i)
    sigma_e = dolfinx.fem.Constant(omega_e, val_sigma_e)
    Cm = dolfinx.fem.Constant(omega, val_Cm)
    dt = dolfinx.fem.Constant(omega, val_dt)
    T = Cm / dt
    
    # --- 2. Preconditioner matrix P ---
    P = sigma_e * inner(grad(ue), grad(ve)) * dxE
    P += sigma_i * inner(grad(ui), grad(vi)) * dxI
    P += inner(ui, vi) * dxI

    ui_sol = dolfinx.fem.Function(Vi, name="u")
    ue_sol = dolfinx.fem.Function(Ve, name="u")
    entity_maps = [interior_to_parent, exterior_to_parent]
    
    # --- 3. Set petsc options ---
    petsc_options = {
        "ksp_type": "cg",
        "pc_type": "lu",
        "pc_factor_mat_solver_type": "mumps",
        "ksp_rtol": 1e-12,
        "ksp_atol": 1e-12,
        #"ksp_monitor": None,
        "ksp_norm_type": "preconditioned",
        "ksp_error_if_not_converged": True,
    }
    problem = dolfinx.fem.petsc.LinearProblem(
        extract_blocks(a),
        extract_blocks(L),
        P=extract_blocks(P),
        u=[ui_sol, ue_sol],
        bcs=[bc],
        petsc_options=petsc_options,
        petsc_options_prefix="primal_single_",
        entity_maps=entity_maps,
    )
    
    # --- 4. Solving the system ---
    problem.solve()

    num_iterations = problem.solver.getIterationNumber()
    converged_reason = problem.solver.getConvergedReason()
    PETSc.Sys.Print(f"Solver converged in: {num_iterations} with reason {converged_reason}")    
    
    # Returns the actual solution functions
    return (ui_sol, ue_sol)

def save_results(
    ui_sol: dolfinx.fem.Function,
    ue_sol: dolfinx.fem.Function,
    omega_i: dolfinx.mesh.Mesh,
    omega_e: dolfinx.mesh.Mesh,
    filename_prefix: str = "sol_emi"
) -> None:
    """
    Saves the computed intracellular and extracellular potentials 
    to VTX/XDMF files for visualization in ParaView.
    """
    
    # ... (Koden for VTXWriter / XDMFFile fra den siste delen din limes inn her) ...
    
    # 22: Save the solution to a file that can be visualized in ParaView (requires adios2.Adios)
    if dolfinx.has_adios2:
        with dolfinx.io.VTXWriter(omega_i.comm, "uh_i.bp", [ui_sol], engine="BP5") as bp:
            bp.write(0.0)
        with dolfinx.io.VTXWriter(omega_e.comm, "uh_e.bp", [ue_sol], engine="BP5") as bp:
            bp.write(0.0)

    print(f"Results successfully saved with prefix: {filename_prefix}")

def compute_l2_error(
    ui_sol: dolfinx.fem.Function,
    ue_sol: dolfinx.fem.Function,
    ui_exact: ufl.Coefficient,
    ue_exact: ufl.Coefficient,
    dxI: ufl.Measure,
    dxE: ufl.Measure,
    entity_maps: list,
) -> tuple:
    """
    Computes the L2 norm of the error between the computed solution and the exact analytical solution.
    """
    # Formulate the scalar L2 distance squares
    error_ui = dolfinx.fem.form(
        inner(ui_sol - ui_exact, ui_sol - ui_exact) * dxI, 
        entity_maps=entity_maps
    )
    error_ue = dolfinx.fem.form(
        inner(ue_sol - ue_exact, ue_sol - ue_exact) * dxE, 
        entity_maps=entity_maps
    )

    # Assemble the scalars over the distributed mesh partitions
    L2_ui = np.sqrt(scifem.assemble_scalar(error_ui, entity_maps=entity_maps))
    L2_ue = np.sqrt(scifem.assemble_scalar(error_ue, entity_maps=entity_maps))

    return L2_ui, L2_ue

def plot_convergence(h_values, errors_ui, errors_ue, filename="error_convergence.png"):
    """
    Plots the L2 errors against the grid length (h) on a log-log scale.
    Includes an O(h^2) reference line since linear elements show 2nd order convergence in L2.
    """
    # Only execute plotting on the master MPI process
    if MPI.COMM_WORLD.rank != 0:
        return

    import matplotlib.pyplot as plt

    plt.figure(figsize=(8, 6))
    
    # Plot calculated errors
    plt.loglog(h_values, errors_ui, 'o-', linewidth=2, label=r'$L^2$ Error (Intracellular $u_i$)')
    plt.loglog(h_values, errors_ue, 's-', linewidth=2, label=r'$L^2$ Error (Extracellular $u_e$)')

    # Add an ideal O(h^2) reference slope starting from the first extracellular error point
    ref_slope = [errors_ue[0] * (h / h_values[0])**2 for h in h_values]
    plt.loglog(h_values, ref_slope, '--', color='gray', label=r'Expected $O(h^2)$ Convergence')

    # Formatting the plot
    plt.xlabel(r'Grid Length ($h = 1/M$)', fontsize=12)
    plt.ylabel(r'$L^2$ Error Norm', fontsize=12)
    plt.title('EMI Problem: Error Convergence Analysis', fontsize=14)
    plt.grid(True, which="both", linestyle="--", alpha=0.7)
    plt.legend(fontsize=11)
    
    # Save image directly to your shared folder
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"\n[Success] Convergence plot saved to workspace as: {filename}")


if __name__ == "__main__":
    # --- CONTROL PANEL ---
    M_values = [32, 64, 128, 256]
    h_values = []
    errors_ui = []
    errors_ue = []

    x_L = 0.25
    x_U = 0.75
    y_L = 0.25
    y_U = 0.75

    # Domain markers (ID tags)
    interior_marker = 2
    exterior_marker = 3
    interface_marker = 4
    boundary_marker = 5

    # Values, not FEniCS Constants yet!
    val_sigma_i = 1.0
    val_sigma_e = 2.0
    val_Cm = 1.0
    val_dt = 1.0e-2

    # Finite Element parameters
    fem_element = ("Lagrange", 1)




    for M in M_values:
        PETSc.Sys.Print(f"\n==========================================")
        PETSc.Sys.Print(f"Running EMI system for M = {M} (h = {1.0/M:.4f})")
        PETSc.Sys.Print(f"==========================================")

        # --- PIPELINE ---
        # 1. Build geometry
        (omega, omega_i, omega_e, ct, ft, interior_to_parent, exterior_to_parent, e_vertex_to_parent
        ) = create_geometry(M, x_L, x_U, y_L, y_U, interior_marker, exterior_marker, interface_marker, boundary_marker)

        # 2. Set up function spaces and measures
        (Vi, Ve, ui, ue, vi, ve, tr_ui, tr_ue, tr_vi, tr_ve, dxI, dxE, dGamma, i_res, e_res
        ) = setup_spaces_and_measures(
        omega, omega_i, omega_e, ct, ft, interior_marker, exterior_marker, interface_marker, fem_element)
    
        # 3. Find the source terms, given an exact solution
        """
        (f, f_e, f_i, ue_exact, ui_exact
        ) = setup_mms_sources(
        omega, omega_i, omega_e, x_L, x_U, y_L, y_U, val_sigma_i, val_sigma_e, val_Cm, val_dt, e_res)
        """

        # 3. Define source terms. Alternative to setup_mms_sources
        (f, f_e, f_i) = setup_realistic_souces(omega, omega_i, omega_e)


        # 4. 
        (a, L, bc
        ) = create_variational_form_and_bcs(
        omega, omega_i, omega_e, ft, Ve, ui, ue, vi, ve, tr_ui, tr_ue, tr_vi, tr_ve, dxI, dxE, dGamma,
        f, f_e, f_i, e_vertex_to_parent, exterior_to_parent, boundary_marker, val_sigma_i, val_sigma_e, val_Cm, val_dt)
        
        # 5. Solving the system
        (ui_sol, ue_sol
        ) = solve_emi_system(
        a, L, bc, Vi, Ve, omega, omega_i, omega_e, 
        val_sigma_e, val_sigma_i, val_Cm, val_dt, 
        ui, ue, vi, ve, dxI, dxE, 
        interior_to_parent, exterior_to_parent) # <-- Added maps here

        # 6. Saving results (Only runs on the finest M to avoid unnecessary file writes)
        if M == M_values[-1]:
            save_results(ui_sol, ue_sol, omega_i, omega_e)

        """
        # 7. Computing L2 error using the new function
        entity_maps = [interior_to_parent, exterior_to_parent]
        L2_ui, L2_ue = compute_l2_error(ui_sol, ue_sol, ui_exact, ue_exact, dxI, dxE, entity_maps)
        PETSc.Sys.Print(f"L2(ui): {L2_ui:.2e}\nL2(ue): {L2_ue:.2e}")

        # Keep track of error data for plotting
        h_values.append(1.0 / M)
        errors_ui.append(L2_ui)
        errors_ue.append(L2_ue)

        """
    # 8. Plot and save the result
    plot_convergence(h_values, errors_ui, errors_ue)

    