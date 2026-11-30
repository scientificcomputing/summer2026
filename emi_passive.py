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
import time


def get_shape_marker(
    shape_type: str, **kwargs
) -> callable:
    """
    Returns a marker function for dolfinx based on the requested shape
    """
    if shape_type == "rectangle":
        x_L = kwargs.get("x_L", 0.25)
        x_U = kwargs.get("x_U", 0.75)
        y_L = kwargs.get("y_L", 0.25)
        y_U = kwargs.get("y_U", 0.75)

        def marker(x):
            return (x[0] >= x_L - 1e-12) & (x[0] <= x_U + 1e-12) & \
                   (x[1] >= y_L - 1e-12) & (x[1] <= y_U + 1e-12)
        return marker

    elif shape_type == "irregular_cell":
        x_c = kwargs.get("x_c", 0.5)
        y_c = kwargs.get("y_c", 0.5)
        base_r = kwargs.get("base_r", 0.2)
        amplitudes = kwargs.get("amplitudes", [0.03, 0.02, 0.01])
        phases = kwargs.get("phases", [0.0, 1.5, 3.14])

        def marker(x):
            dx = x[0] - x_c
            dy = x[1] - y_c
            theta = np.arctan2(dy, dx)
            dist = np.sqrt(dx**2 + dy**2)

            r_theta = base_r
            for k, (A, phi) in enumerate(zip(amplitudes, phases), start=1):
                r_theta += A * np.sin(k * theta + phi)

            return dist <= r_theta + 1e-12
        return marker
    else:
        raise ValueError(f"Unknown shape_type: {shape_type}")


def create_geometry(
    M: int, marker_function: callable,
    interior_marker: int, exterior_marker: int,
    interface_marker: int, boundary_marker: int, comm=MPI.COMM_WORLD
) -> tuple:
    """
    Creates the physical 2D domain, defines the cell membrane,
    and extracts the submeshes for the intracellular and extracellular domains.
    """

    # --- 2. Create the main mesh ---
    omega = dolfinx.mesh.create_unit_square(
        comm, M, M, ghost_mode=dolfinx.mesh.GhostMode.shared_facet
    )

    # --- 3. Locate and tag subdomains (Cell Tags)
    interior_cells = dolfinx.mesh.locate_entities(
        omega, omega.topology.dim, marker_function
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

    # Returns the parent mesh, extracted submeshes, tag markers, and mesh entity mappings
    return(omega, omega_e, omega_i, ct, ft,
        interior_to_parent, exterior_to_parent, e_vertex_to_parent)


def create_physical_constants(
    omega: dolfinx.mesh.Mesh,
    omega_e: dolfinx.mesh.Mesh,
    omega_i: dolfinx.mesh.Mesh,
    val_sigma_e: float,
    val_sigma_i: float,
    val_gm: float = 1.0,
    val_Cm: float = None,
    val_dt: float = None
) -> tuple:
    """
    Computes effective Robin interface conductance T.
    Uses pure g_m for steady-state, or (C_m/dt + g_m) for transient
    Defines sigma_i and sigma_e as dolfinx.fem.Constants
    val_Cm and val_dt are set to None as default
    """
    if val_dt is not None and val_dt > 0 and val_Cm is not None:
        val_T = (val_Cm / val_dt) + val_gm
    else:
        val_T = val_gm

    T = dolfinx.fem.Constant(omega, val_T)
    sigma_e = dolfinx.fem.Constant(omega_e, val_sigma_e)
    sigma_i = dolfinx.fem.Constant(omega_i, val_sigma_i)

    # Returns the interface coefficient T and the domain conductivity constants
    return T, sigma_e, sigma_i


def setup_spaces_and_measures(
    omega: dolfinx.mesh.Mesh,
    omega_e: dolfinx.mesh.Mesh,
    omega_i: dolfinx.mesh.Mesh,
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

    # --- 3. Preparing for integration over Gamma: Restrict ue, ui, ve and vi to the interface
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
    return (Ve, Vi, ue, ui, ve, vi, tr_ue, tr_ui, tr_ve, tr_vi, dxE, dxI, dGamma, e_res, i_res)


def setup_mms_sources(
    omega: dolfinx.mesh.Mesh,
    omega_e: dolfinx.mesh.Mesh,
    omega_i: dolfinx.mesh.Mesh,
    x_L: float,
    x_U: float,
    y_L: float,
    y_U: float,
    sigma_e: dolfinx.fem.Constant,
    sigma_i: dolfinx.fem.Constant,
    T: dolfinx.fem.Constant,
    e_res: str
) -> tuple:
    """
    Computes the manufactured exact solutions and their corresponding
    source terms (f, f_e, f_i) for the Method of Manufactured Solutions (MMS) test.
    """

    # --- 1. Define the exact solution ---
    x, y = SpatialCoordinate(omega)
    ue_exact = x + sin(pi * x) * sin(pi * y)
    ui_exact = sigma_e / sigma_i * ue_exact + cos(pi * (x - x_L) * (x - x_U)) * cos(
        pi * (y - y_L) * (y - y_U)
    )

    # --- 2. Using the method of manufactured solution to find the source terms ---
    n = FacetNormal(omega)
    n_e = n(e_res)
    Im = sigma_e * inner(grad(ue_exact), n_e)
    f = ui_exact - ue_exact - 1 / T * Im
    f_e = -div(sigma_e * grad(ue_exact))
    f_i = -div(sigma_i * grad(ui_exact))

    # Returns the source terms and the exact solutions for error evaluation
    return (f, f_e, f_i, ue_exact, ui_exact)


def setup_realistic_sources(
    omega: dolfinx.mesh.Mesh,
    omega_e: dolfinx.mesh.Mesh,
    omega_i: dolfinx.mesh.Mesh
) -> tuple:
    """
    Defines source terms (f, f_e, f_i) as zero constants,
    representing a passive state without external applied currents or forcing terms.
    """
    f = dolfinx.fem.Constant(omega, 0.0)
    f_e = dolfinx.fem.Constant(omega_e, 0.0)
    f_i = dolfinx.fem.Constant(omega_i, 0.0)

    # Returns zero source terms representing an unforced passive system
    return (f, f_e, f_i)


def create_variational_form_and_bcs(
    omega: dolfinx.mesh.Mesh,
    omega_e: dolfinx.mesh.Mesh,
    omega_i: dolfinx.mesh.Mesh,
    ft: dolfinx.mesh.MeshTags,
    Ve: dolfinx.fem.FunctionSpace,
    ue: ufl.Argument, ui: ufl.Argument,
    ve: ufl.Argument, vi: ufl.Argument,
    tr_ue: any, tr_ui: any, tr_ve: any, tr_vi: any,
    dxE: ufl.Measure, dxI: ufl.Measure, dGamma: ufl.Measure,
    f: any, f_e: ufl.core.expr.Expr, f_i: ufl.core.expr.Expr,
    e_vertex_to_parent: np.ndarray,
    exterior_to_parent: np.ndarray,
    boundary_marker: int,
    sigma_e: dolfinx.fem.Constant,
    sigma_i: dolfinx.fem.Constant,
    T: dolfinx.fem.Constant
) -> tuple:
    """
    Defines the bilinear (a) and linear (L) forms for the EMI equations,
    and applies the Dirichlet boundary conditions on the exterior domain.
    """

    # --- 1. Define the variational formula with the bilinear form "a" and the linear form "L" ---
    a = sigma_e * inner(grad(ue), grad(ve)) * dxE
    a += sigma_i * inner(grad(ui), grad(vi)) * dxI
    a += T * (tr_ue - tr_ui) * tr_ve * dGamma
    a += T * (tr_ui - tr_ue) * tr_vi * dGamma

    L = T * inner(f, (tr_vi - tr_ve)) * dGamma
    L += f_e * ve * dxE
    L += f_i * vi * dxI

    # --- 2. Impose a Dirichlet boundary condition ---
    sub_tag, _ = scifem.transfer_meshtags_to_submesh(
        ft, omega_e, e_vertex_to_parent, exterior_to_parent
    )

    # --- 3. Locate the degree of freedom that we want to constrain ---
    omega_e.topology.create_connectivity(omega_e.topology.dim - 1, omega_e.topology.dim)
    bc_dofs = dolfinx.fem.locate_dofs_topological(
        Ve, omega_e.topology.dim - 1, sub_tag.find(boundary_marker)
    )

    # --- 4. Interpolate the exact solution into the appropriate function space ---
    u_bc = dolfinx.fem.Function(Ve)
    u_bc.interpolate(lambda x: x[0])
    bc = dolfinx.fem.dirichletbc(u_bc, bc_dofs)

    # Returns the equations (a, L) and the boundary condition object (bc)
    return (a, L, bc)


def solve_emi_system(
    a: ufl.Form,
    L: ufl.Form,
    bc: dolfinx.fem.DirichletBC,
    Ve: dolfinx.fem.FunctionSpace,
    Vi: dolfinx.fem.FunctionSpace,
    omega_e: dolfinx.mesh.Mesh,
    omega_i: dolfinx.mesh.Mesh,
    sigma_e: dolfinx.fem.Constant,
    sigma_i: dolfinx.fem.Constant,
    ue: ufl.Argument, ui: ufl.Argument,
    ve: ufl.Argument, vi: ufl.Argument,
    dxE: ufl.Measure, dxI: ufl.Measure,
    interior_to_parent: np.ndarray,
    exterior_to_parent: np.ndarray
) -> tuple:
    """
    Assembles and solves the linear system using PETSc,
    and returns the computed potential fields for the interior and exterior domains.
    """

    # --- 1. Preconditioner matrix P ---
    P = sigma_e * inner(grad(ue), grad(ve)) * dxE
    P += sigma_i * inner(grad(ui), grad(vi)) * dxI
    P += inner(ui, vi) * dxI

    ui_sol = dolfinx.fem.Function(Vi, name="u")
    ue_sol = dolfinx.fem.Function(Ve, name="u")
    entity_maps = [interior_to_parent, exterior_to_parent]

    # --- 2. Set petsc options ---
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

    # --- 3. Solving the system ---
    problem.solve()

    num_iterations = problem.solver.getIterationNumber()
    converged_reason = problem.solver.getConvergedReason()
    PETSc.Sys.Print(f"Solver converged in: {num_iterations} with reason {converged_reason}")

    # Returns the actual solution functions
    return (ue_sol, ui_sol)


def save_results(
    ue_sol: dolfinx.fem.Function,
    ui_sol: dolfinx.fem.Function,
    omega_e: dolfinx.mesh.Mesh,
    omega_i: dolfinx.mesh.Mesh,
    filename_prefix: str = "uh"
) -> None:
    """
    Saves the computed intracellular and extracellular potentials
    to VTX files (<prefix>_i.bp, <prefix>_e.bp) for visualization in ParaView.
    """
    if dolfinx.has_adios2:
        with dolfinx.io.VTXWriter(omega_i.comm, f"{filename_prefix}_i.bp", [ui_sol], engine="BP5") as bp:
            bp.write(0.0)
        with dolfinx.io.VTXWriter(omega_e.comm, f"{filename_prefix}_e.bp", [ue_sol], engine="BP5") as bp:
            bp.write(0.0)
        PETSc.Sys.Print(f"Results saved to {filename_prefix}_i.bp and {filename_prefix}_e.bp")


def compute_l2_error(
    ue_sol: dolfinx.fem.Function,
    ui_sol: dolfinx.fem.Function,
    ue_exact: ufl.Coefficient,
    ui_exact: ufl.Coefficient,
    dxE: ufl.Measure,
    dxI: ufl.Measure,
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

    # Returns the calculated L2 error norms for the extracellular and intracellular potentials
    return L2_ue, L2_ui


def compute_h1_error(
    ue_sol: dolfinx.fem.Function,
    ui_sol: dolfinx.fem.Function,
    ue_exact: ufl.Coefficient,
    ui_exact: ufl.Coefficient,
    dxE: ufl.Measure,
    dxI: ufl.Measure,
    entity_maps: list,
) -> tuple:
    """
    Computes the H1 seminorm of the error, |u_h - u|_H1 = ||grad(u_h - u)||_L2,
    separately in each subdomain. Expected rate for P1 elements: O(h).
    """
    error_ui = dolfinx.fem.form(
        inner(grad(ui_sol - ui_exact), grad(ui_sol - ui_exact)) * dxI,
        entity_maps=entity_maps
    )
    error_ue = dolfinx.fem.form(
        inner(grad(ue_sol - ue_exact), grad(ue_sol - ue_exact)) * dxE,
        entity_maps=entity_maps
    )
    H1_ui = np.sqrt(scifem.assemble_scalar(error_ui, entity_maps=entity_maps))
    H1_ue = np.sqrt(scifem.assemble_scalar(error_ue, entity_maps=entity_maps))
    return H1_ue, H1_ui


def convergence_rates(h_values: list, errors: list) -> np.ndarray:
    """Observed rate between consecutive meshes: log(e_k+1 / e_k) / log(h_k+1 / h_k)."""
    h = np.asarray(h_values)
    e = np.asarray(errors)
    return np.log(e[1:] / e[:-1]) / np.log(h[1:] / h[:-1])


def plot_convergence(
    h_values: list,
    errors_ue: list,
    errors_ui: list,
    h1_errors_ue: list = None,
    h1_errors_ui: list = None,
    filename="error_convergence.png"
) -> None:
    """
    Plots the L2 errors (and H1 seminorm errors, if given) against h on a log-log scale,
    with O(h^2) and O(h) reference lines.
    """
    # Only execute plotting on the master MPI process
    if MPI.COMM_WORLD.rank != 0:
        return

    import matplotlib.pyplot as plt

    plt.figure(figsize=(8, 6))

    plt.loglog(h_values, errors_ui, 'o-', linewidth=2, label=r'$L^2$ error, $u_i$')
    plt.loglog(h_values, errors_ue, 's-', linewidth=2, label=r'$L^2$ error, $u_e$')
    ref2 = [errors_ue[0] * (h / h_values[0])**2 for h in h_values]
    plt.loglog(h_values, ref2, '--', color='gray', label=r'$O(h^2)$')

    if h1_errors_ue is not None:
        plt.loglog(h_values, h1_errors_ui, 'o-', linewidth=2, label=r'$H^1$ error, $u_i$')
        plt.loglog(h_values, h1_errors_ue, 's-', linewidth=2, label=r'$H^1$ error, $u_e$')
        ref1 = [h1_errors_ue[0] * (h / h_values[0]) for h in h_values]
        plt.loglog(h_values, ref1, ':', color='gray', label=r'$O(h)$')

    plt.xlabel(r'Mesh size $h = 1/M$', fontsize=12)
    plt.ylabel('Error', fontsize=12)
    plt.grid(True, which="both", linestyle="--", alpha=0.7)
    plt.legend(fontsize=11)

    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"\n[Success] Convergence plot saved as: {filename}")


if __name__ == "__main__":
    import config as C

    # --- CONTROL PANEL (MMS verification, Fig. 1) ---
    M_values = [16, 32, 64, 128, 256]
    x_L, x_U, y_L, y_U = 0.25, 0.75, 0.25, 0.75

    interior_marker = C.INT_MARKER
    exterior_marker = C.EXT_MARKER
    interface_marker = C.INTER_MARKER
    boundary_marker = C.BND_MARKER

    # Same physical values as the dataset, so the verified setting is the one used for the data
    val_sigma_i = C.SIGMA_I
    val_sigma_e = C.SIGMA_E
    val_gm = C.G_M
    fem_element = C.FEM_ELEMENT

    h_values, errors_ui, errors_ue, h1_errors_ui, h1_errors_ue = [], [], [], [], []

    for M in M_values:
        PETSc.Sys.Print(f"\n==========================================")
        PETSc.Sys.Print(f"Running EMI system for M = {M} (h = {1.0/M:.4f})")
        PETSc.Sys.Print(f"==========================================")

        my_marker = get_shape_marker(
            shape_type="rectangle", x_L=x_L, x_U=x_U, y_L=y_L, y_U=y_U
        )

        start_time = time.perf_counter()

        (omega, omega_e, omega_i, ct, ft, interior_to_parent, exterior_to_parent, e_vertex_to_parent
        ) = create_geometry(M, my_marker, interior_marker, exterior_marker, interface_marker, boundary_marker)

        (T, sigma_e, sigma_i) = create_physical_constants(omega, omega_e, omega_i, val_sigma_e, val_sigma_i, val_gm)

        (Ve, Vi, ue, ui, ve, vi, tr_ue, tr_ui, tr_ve, tr_vi, dxE, dxI, dGamma, e_res, i_res
        ) = setup_spaces_and_measures(omega, omega_e, omega_i, ct, ft, interior_marker, exterior_marker, interface_marker, fem_element)

        (f, f_e, f_i, ue_exact, ui_exact
        ) = setup_mms_sources(omega, omega_e, omega_i, x_L, x_U, y_L, y_U, sigma_e, sigma_i, T, e_res)

        (a, L, bc
        ) = create_variational_form_and_bcs(omega, omega_e, omega_i, ft, Ve, ue, ui, ve, vi, tr_ue, tr_ui, tr_ve, tr_vi,
        dxE, dxI, dGamma, f, f_e, f_i, e_vertex_to_parent, exterior_to_parent, boundary_marker, sigma_e, sigma_i, T)

        (ue_sol, ui_sol
        ) = solve_emi_system(a, L, bc, Ve, Vi, omega_e, omega_i, sigma_e, sigma_i, ue, ui, ve, vi, dxE, dxI,
        interior_to_parent, exterior_to_parent)

        elapsed_time = time.perf_counter() - start_time

        if M == M_values[-1]:
            save_results(ue_sol, ui_sol, omega_e, omega_i, "uh")

        entity_maps = [interior_to_parent, exterior_to_parent]
        L2_ue, L2_ui = compute_l2_error(ue_sol, ui_sol, ue_exact, ui_exact, dxE, dxI, entity_maps)
        try:
            H1_ue, H1_ui = compute_h1_error(ue_sol, ui_sol, ue_exact, ui_exact, dxE, dxI, entity_maps)
        except Exception as e:
            # Fig. 1 then shows L2 only
            PETSc.Sys.Print(f"Warning: H1 error could not be computed ({e}); continuing with L2 only")
            H1_ue, H1_ui = np.nan, np.nan
        PETSc.Sys.Print(f"L2(ui): {L2_ui:.2e}   L2(ue): {L2_ue:.2e}")
        PETSc.Sys.Print(f"H1(ui): {H1_ui:.2e}   H1(ue): {H1_ue:.2e}")
        PETSc.Sys.Print(f"Time for one geometry (M = {M}): {elapsed_time * 1000:.2f} ms")

        h_values.append(1.0 / M)
        errors_ui.append(L2_ui)
        errors_ue.append(L2_ue)
        h1_errors_ui.append(H1_ui)
        h1_errors_ue.append(H1_ue)

    # Observed convergence rates (for the Results text)
    PETSc.Sys.Print("\nObserved convergence rates (between consecutive meshes):")
    PETSc.Sys.Print(f"  L2  u_i: {np.round(convergence_rates(h_values, errors_ui), 2)}")
    PETSc.Sys.Print(f"  L2  u_e: {np.round(convergence_rates(h_values, errors_ue), 2)}")
    has_h1 = not np.any(np.isnan(h1_errors_ue))
    if has_h1:
        PETSc.Sys.Print(f"  H1  u_i: {np.round(convergence_rates(h_values, h1_errors_ui), 2)}")
        PETSc.Sys.Print(f"  H1  u_e: {np.round(convergence_rates(h_values, h1_errors_ue), 2)}")
        plot_convergence(h_values, errors_ue, errors_ui, h1_errors_ue, h1_errors_ui)
    else:
        plot_convergence(h_values, errors_ue, errors_ui)
