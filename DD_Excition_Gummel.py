#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Nov 25 16:17:34 2025

@author: Pelin Ciloglu
"""

import dolfinx
from mpi4py import MPI
from petsc4py import PETSc
from dolfinx.fem import Constant, Function, functionspace, dirichletbc, locate_dofs_topological, form,assemble_scalar, Expression
from dolfinx.fem.petsc import LinearProblem, NonlinearProblem
from dolfinx.nls.petsc import NewtonSolver
from ufl import grad,inner, dot, TestFunction,TrialFunction, exp, ln, Measure, sqrt, derivative, dx
import numpy as np
from dolfinx.io import XDMFFile
from basix.ufl import element
import h5py
from dolfinx.mesh import locate_entities, meshtags, locate_entities_boundary
import adios4dolfinx
from pathlib import Path
import basix

import os
os.environ["CC"] = "/usr/bin/gcc"
os.environ["CXX"] = "/usr/bin/g++"
os.environ.pop("LDSHARED", None)

def read_mesh_data(file_path:Path, mesh: dolfinx.mesh.Mesh, data_path:str):
    assert file_path.is_file(), f"File {file_path} does not exist"
    # infile = h5py.File(file_path, "r", driver="mpio", comm=mesh.comm)
    infile = h5py.File(file_path, "r")
    num_nodes_global = mesh.geometry.index_map().size_global
    assert data_path in infile.keys(), f"Data {data_path} does not exist"
    dataset = infile[data_path]
    shape = dataset.shape
    assert shape[0] == num_nodes_global, f"Got data of shape {shape}, expected {num_nodes_global, shape[1]}"
    # dtype = dataset.dtype
    # Read data locally on each process
    local_input_range = adios4dolfinx.comm_helpers.compute_local_range(mesh.comm, num_nodes_global)    
    local_input_data = dataset[local_input_range[0]:local_input_range[1]]

    # Create appropriate function space (based on coordinate map)
    # assert len(mesh.geometry.cmap) == 1, "Mixed cell-type meshes not supported"
    element = basix.ufl.element(
        basix.ElementFamily.P,
        mesh.topology.cell_name(),
        mesh.geometry.cmap.degree,
        mesh.geometry.cmap.variant,
        shape=(shape[1],),
        #dim=mesh.geometry.dim
        )

    # Assumption: Same doflayout for geometry and function space, cannot test in python    
    V = dolfinx.fem.functionspace(mesh, element)
    uh = dolfinx.fem.Function(V, name=data_path)
    # Assume that mesh is first order for now
    # assert mesh.geometry.cmap == 1, "Only linear meshes supported"
    x_dofmap = mesh.geometry.dofmap
    igi = np.array(mesh.geometry.input_global_indices, dtype=np.int64)
    global_geom_input = igi[x_dofmap]
    global_geom_owner = adios4dolfinx.utils.index_owner(mesh.comm, global_geom_input.reshape(-1), num_nodes_global)
    for i in range(shape[1]):
        arr_i = adios4dolfinx.comm_helpers.send_dofs_and_recv_values(global_geom_input.reshape(-1), global_geom_owner, mesh.comm, local_input_data[:,i], local_input_range[0])
        dof_pos = x_dofmap.reshape(-1)*shape[1]+i
        uh.x.array[dof_pos] = arr_i
    infile.close()
    return uh            
      
def gauss_fermi_integral(eta, s):  
    """
    Computes the Gauss-Fermi integral of given order.
    """  
    return  np.exp(s**2/2) * exp(eta)   # with Boltzmann approaximation

def G_s(eta, s):
    """
    Computes the Gauss-Fermi integral of given order.
    """  
    return  np.exp(s**2/2) * np.exp(eta)   # with Boltzmann approaximation
    
def setup_boundary_measures(mesh, Lx, Ly, y_top_org, y_bottom_org):
    """ 
    Define boundary measures for the organic solar cell domain.  
    """
    # Define boundary regions with their marker labels
    boundaries = [
        # (1, lambda x: np.isclose(x[1], Ly)),                          # Top boundary (Anode - Ohmic contact)
        # (2, lambda x: np.isclose(x[1], 0.0)),                         # Bottom boundary (Cathode - Ohmic contact)
        (3, lambda x: np.isclose(x[0], 0.0) | np.isclose(x[0], Lx)),     # Left and Right boundaries (Neumann - Insulating)
        (4, lambda x: np.isclose(x[1], y_top_org)),                      # Top-Organic interface
        (5, lambda x: np.isclose(x[1], y_bottom_org))                    # Bottom-Organic interface
    ]

    # Identify boundary elements
    facet_indices, facet_markers = [], []
    fdim = mesh.topology.dim - 1
    for marker, locator in boundaries:
        facets = locate_entities(mesh, fdim, locator)
        facet_indices.append(facets)
        facet_markers.append(np.full(len(facets), marker))

    # Convert to arrays
    facet_indices = np.array(np.hstack(facet_indices), dtype=np.int32)
    facet_markers = np.array(np.hstack(facet_markers), dtype=np.int32)

    # Sort facet indices for consistent ordering
    sorted_facets = np.argsort(facet_indices)

    # Create boundary markers using MeshTags
    facet_tag = meshtags(mesh, fdim, facet_indices[sorted_facets], facet_markers[sorted_facets])

    # Setup boundary measure
    ds = Measure("ds", domain=mesh, subdomain_data=facet_tag)

    return ds

def define_boundary_condition(ViT, ViB):
    """
    Dirichlet Boundary Condition
    """
    dtype = dolfinx.default_scalar_type

    # Locate DOFs on these boundaries
    facetsT = locate_entities_boundary(
        msh,
        dim=(msh.topology.dim - 1),
        marker=lambda x: np.isclose(x[1], y_top_org),
    )
    facetsB = locate_entities_boundary(
        msh,
        dim=(msh.topology.dim - 1),
        marker=lambda x: np.isclose(x[1], y_bottom_org),
    )

    fdim = msh.topology.dim - 1
    msh.topology.create_connectivity(fdim, fdim + 1)


    psi_DT = Function(V, dtype=dtype)
    psi_DT.x.array[:] = psi_star_solution.x.array + ViT
    psi_DB = Function(V, dtype=dtype)
    psi_DB.x.array[:] = psi_star_solution.x.array + ViB
    
    nT = Function(V, dtype=dtype)
    nT.x.array[:] = N_n * np.exp(psi_star_solution.x.array - EL_p - (EL_nfa - EL_p)*phi.x.array) * np.exp(s_n**2/2)
    nB = Function(V, dtype=dtype)
    nB.x.array[:] = N_n * np.exp(psi_star_solution.x.array - EL_p - (EL_nfa - EL_p)*phi.x.array) * np.exp(s_n**2/2)
    
    pT = Function(V, dtype=dtype)
    pT.x.array[:] = N_p * np.exp( EH_p + (EH_nfa - EH_p)*phi.x.array - psi_star_solution.x.array) * np.exp(s_p**2/2)
    pB = Function(V, dtype=dtype)
    pB.x.array[:] = N_p * np.exp( EH_p + (EH_nfa - EH_p)*phi.x.array - psi_star_solution.x.array) * np.exp(s_p**2/2)

    dofs0T = locate_dofs_topological(V, fdim, facetsT)
    dofs0B = locate_dofs_topological(V, fdim, facetsB)

    bcs_psiT = dirichletbc(psi_DT, dofs0T)
    bcs_psiB = dirichletbc(psi_DB, dofs0B)

    bcs_nT = dirichletbc(nT, dofs0T)
    bcs_nB = dirichletbc(nB, dofs0B)
    
    bcs_pT = dirichletbc(pT, dofs0T)
    bcs_pB = dirichletbc(pB, dofs0B)

    bcs_psi = [bcs_psiT,bcs_psiB]
    bcs_n = [bcs_nT,bcs_nB]
    bcs_p = [bcs_pT,bcs_pB]

    return bcs_psi, bcs_n, bcs_p

# Define boundary regions
def gamma_in(x):
    return np.isclose(x[0], 0.0) | np.isclose(x[0], Lx)  # Left and right boundaries

def gamma_top_org(x):
    return np.isclose(x[1], y_top_org)  # Interface between top and organic

def gamma_bottom_org(x):
    return np.isclose(x[1], y_bottom_org)  # Interface between bottom and organic

def fvarphi_np(psi, n, p):  
    """
    Compute the Fermi potentials
    """
    varphi_n = psi - EL_p - (EL_nfa - EL_p)*phi + np.exp(s_n**2/2) - ln(n/N_n)
    varphi_p = psi - EH_p - (EH_nfa - EH_p)*phi - np.exp(s_n**2/2) + ln(n/N_n)
    return varphi_n, varphi_p

def compute_current(psi, varphi_n, varphi_p, n_func, p_func):
    """
    Compute the current with different formulations
    """
    j_n = -mu_n * n_func * grad(varphi_n)
    j_p = -mu_p * p_func * grad(varphi_p)
    
    # j_n2 =  D_n*grad(n_func) - mu_n * n_func * (grad(psi) - (EL_p - EL_nfa) * grad(phi)) #for phi_polymer
    # j_p2 = -D_p*grad(p_func) - mu_p * p_func * (grad(psi) - (EH_p - EH_nfa) * grad(phi)) #for phi_polymer
    j_n2 =  D_n*grad(n_func) - mu_n * n_func * (grad(psi) - (EL_nfa - EL_p) * grad(phi)) #for phi_nfa
    j_p2 = -D_p*grad(p_func) - mu_p * p_func * (grad(psi) - (EH_nfa - EH_p) * grad(phi))#for phi_nfa
    
    j_n3 =  D_n*grad(n_func) - mu_n * n_func * grad(psi) 
    j_p3 = -D_p*grad(p_func) - mu_p * p_func * grad(psi) 
    
    D_np1 = -eps_e * grad(psi)
    D_np  = -eps_e * grad(psi0)
    
    integrand_top = dot(grad(T_top), j_n + j_p) + (1/dt) * dot(grad(T_top), (D_np1 - D_np))
    I_top_form = form(integrand_top * dx)
    I_top = assemble_scalar(I_top_form)
    
    integrand_bottom = dot(grad(T_bottom), j_n + j_p) + (1/dt) * dot(grad(T_bottom), (D_np1 - D_np))
    I_bottom_form = form(integrand_bottom * dx)
    I_bottom = assemble_scalar(I_bottom_form)
    
    integrand_top2 = dot(grad(T_top), j_n2 + j_p2) + (1/dt) * dot(grad(T_top), (D_np1 - D_np))
    I_top_form2 = form(integrand_top2 * dx)
    I_top2 = assemble_scalar(I_top_form2)
    
    integrand_bottom2 = dot(grad(T_bottom), j_n2 + j_p2) + (1/dt) * dot(grad(T_bottom), (D_np1 - D_np))
    I_bottom_form2 = form(integrand_bottom2 * dx)
    I_bottom2 = assemble_scalar(I_bottom_form2)    

    integrand_top3 = dot(grad(T_top), j_n3 + j_p3) + (1/dt) * dot(grad(T_top), (D_np1 - D_np))
    I_top_form3 = form(integrand_top3 * dx)
    I_top3 = assemble_scalar(I_top_form3)
    
    integrand_bottom3 = dot(grad(T_bottom), j_n3+ j_p3) + (1/dt) * dot(grad(T_bottom), (D_np1 - D_np))
    I_bottom_form3 = form(integrand_bottom3 * dx)
    I_bottom3 = assemble_scalar(I_bottom_form3)    
    
    return I_top, I_bottom, I_top2, I_bottom2, I_top3, I_bottom3

def n_elec(psi, varphi_n):  
    """
    Compute the electron density
    """
    # return N_n * gauss_fermi_integral((psi - varphi_n - EL_nfa - (EL_p - EL_nfa)*phi), s_n) #for phi_polymer
    return N_n * gauss_fermi_integral((psi - varphi_n - EL_p - (EL_nfa - EL_p)*phi), s_n) #for phi_nfa

def p_hole(psi, varphi_p):
    """
    Compute the hole density
    """
    # return N_p * gauss_fermi_integral(((varphi_p - psi) + EH_nfa + (EH_p-EH_nfa)*phi), s_p) #for phi_polymer
    return N_p * gauss_fermi_integral(((varphi_p - psi) + EH_p + (EH_nfa - EH_p)*phi), s_p) #for phi_nfa

def l2_norm(u):
    """
    Compute the L2 norm of a scalar or vector Function u.
    """
    error_local = assemble_scalar(form(inner(u, u) * dx))
    error_L2 = np.sqrt(msh.comm.allreduce(error_local, op=MPI.SUM))
    return error_L2

def relative_norm(u, v):
    """
    Compute relative L2 error between two Functions u and v.
    """
    return l2_norm(u - v) / (l2_norm(u) + 1e-14)


def compute_error(varphi_n, varphi_n0,
                  varphi_p, varphi_p0,
                  psi, psi0,
                  X, X_old):
    """
    Compute the maximum relative error among all unknowns
    (varphi_n, varphi_p, psi, X).
    """
    err_n   = relative_norm(varphi_n, varphi_n0)
    err_p   = relative_norm(varphi_p, varphi_p0)
    err_psi = relative_norm(psi, psi0)
    err_X   = relative_norm(X, X_old)

    return err_n, err_p, err_psi, err_X


def damped_update(u_old, u_new, iter):
    """
    Perform a damped update for Gummel iteration.
    - it : current iteration number
    """
    if iter <= 20:
        theta = 0.005   # preconditioning phase
    else:
        theta = 0.01    # main iteration phase

    return (1 - theta) * u_old + theta * u_new

def Aux_Function():
    """
    Auxilary function for contact terminal currents ##
    """
    uT = TrialFunction(V)
    vT = TestFunction(V)

    a_T = dot(grad(uT), grad(vT)) * dx
    L_T = Constant(msh, PETSc.ScalarType(0.0)) * vT * dx

    # Find the dofs of Dirichlet BC 
    # top face
    top_facets = locate_entities_boundary(msh, msh.topology.dim - 1, gamma_top_org)
    dofs_top = locate_dofs_topological(V, msh.topology.dim - 1, top_facets)


    # bottom face
    bottom_facets = locate_entities_boundary(msh, msh.topology.dim - 1, gamma_bottom_org)
    dofs_bottom = locate_dofs_topological(V, msh.topology.dim - 1, bottom_facets)


    # Solve the auxilary problem
    # Top = 1, Bottom = 0
    bc_top1 = dirichletbc(PETSc.ScalarType(1.0), dofs_top, V)
    bc_bottom1 = dirichletbc(PETSc.ScalarType(0.0), dofs_bottom, V)
    T_top = Function(V)
    problem_Ttop = LinearProblem(a_T, L_T, bcs=[bc_top1, bc_bottom1],
                                 petsc_options={"ksp_type": "cg", "pc_type": "hypre"})
    T_top.x.array[:] = problem_Ttop.solve().x.array

    # Top = 0, Bottom = 1
    bc_top2 = dirichletbc(PETSc.ScalarType(0.0), dofs_top, V)
    bc_bottom2 = dirichletbc(PETSc.ScalarType(1.0), dofs_bottom, V)
    T_bottom = Function(V)
    problem_Tbottom = LinearProblem(a_T, L_T, bcs=[bc_top2, bc_bottom2],
                                    petsc_options={"ksp_type": "cg", "pc_type": "hypre"})
    T_bottom.x.array[:] = problem_Tbottom.solve().x.array
    return T_top, T_bottom

def Init_Psi():
    # Locate DOFs on these boundaries
    facetsT = locate_entities_boundary(
        msh,
        dim=(msh.topology.dim - 1),
        marker=lambda x: np.isclose(x[1], y_top_org),
    )
    facetsB = locate_entities_boundary(
        msh,
        dim=(msh.topology.dim - 1),
        marker=lambda x: np.isclose(x[1], y_bottom_org),
    )

    dtype = dolfinx.default_scalar_type
    fdim = msh.topology.dim - 1
    msh.topology.create_connectivity(fdim, fdim + 1)
    psi_DT = Function(V, dtype=dtype)
    psi_DT.x.array[:] = psi_star_solution.x.array + ViT
    psi_DB = Function(V, dtype=dtype)
    psi_DB.x.array[:] = psi_star_solution.x.array + ViB
    dofs0T = locate_dofs_topological(V, fdim, facetsT)
    dofs0B = locate_dofs_topological(V, fdim, facetsB)

    bcs_psiT = dirichletbc(psi_DT, dofs0T)
    bcs_psiB = dirichletbc(psi_DB, dofs0B)
    bcs_psi = [bcs_psiT,bcs_psiB]

     
    # ------------------------------
    # Initial Conditions of Electrical Potentials 
    # ------------------------------
    dpsi  = Function(V) # Trial function
    vp  = TestFunction(V)  # Test function
    p_init = Function(V)
    n_init = Function(V)
    
    varphi_init_p = Function(V)
    varphi_init_n = Function(V)
    
    varphi_init_p.interpolate(lambda x: np.full(x.shape[1], 0))
    varphi_init_n.interpolate(lambda x: np.full(x.shape[1], 0))


    Fpsi =  inner(eps_e * grad(dpsi), grad(vp)) * dx   -   inner((C - n_elec(dpsi, varphi_init_n) + p_hole(dpsi, varphi_init_p)), vp) * dx 
    DFpsi =  derivative(Fpsi, dpsi)

    problem_psi = NonlinearProblem(Fpsi, dpsi, bcs=bcs_psi, J=DFpsi)
    solver_psi  = NewtonSolver(MPI.COMM_WORLD, problem_psi)
    solver_psi.convergence_criterion = "incremental"
    solver_psi.atol = 1e-10
    solver_psi.rtol = 1e-6
    solver_psi.max_it = 100
    solver_psi.report = True
    ksp = solver_psi.krylov_solver
    opts = PETSc.Options()
    option_prefix = ksp.getOptionsPrefix()
    opts[f"{option_prefix}ksp_type"] = "gmres"
    opts[f"{option_prefix}ksp_rtol"] = 1.0e-6
    opts[f"{option_prefix}pc_type"] = "hypre"
    opts[f"{option_prefix}pc_hypre_type"] = "boomeramg"
    opts[f"{option_prefix}pc_hypre_boomeramg_max_iter"] = 1
    opts[f"{option_prefix}pc_hypre_boomeramg_cycle_type"] = "v"
    ksp.setFromOptions()
    # log.set_log_level(log.LogLevel.INFO)
    r, converged = solver_psi.solve(dpsi)
    it_gmres = ksp.getIterationNumber()
    assert (converged)
    print(f"Initial Condition: num Newton iterations: {r}, num GMRES iterations (last step): {it_gmres}")
    
    expr_n = Expression(n_elec(dpsi, varphi_init_n), V.element.interpolation_points())
    expr_p = Expression(p_hole(dpsi, varphi_init_p), V.element.interpolation_points())
    
    n_init.interpolate(expr_n)
    p_init.interpolate(expr_p)
    
    return dpsi, n_init, p_init, varphi_init_n, varphi_init_p

# ------------------------------
# ------------------------------
# Mesh and Function Spaces
# ------------------------------
# ------------------------------

# Create mesh
with XDMFFile(MPI.COMM_WORLD, "data/Model1/2D/Sim_50-50/Precond_CH_OSC_nfa_2d_49800.xdmf", "r") as xdmf:  
    msh = xdmf.read_mesh()
    CG_elem1 = element("CG", msh.topology.cell_name(), 1)
    Vv = functionspace(msh, CG_elem1 )  # CG: Continous Galerkin (P1)

infile_p = Path("data/Model1/2D/Sim_50-50/Precond_CH_OSC_nfa_2d_49800.h5")

# read HDF5 
with h5py.File(infile_p, 'r') as h5file:
    def print_hdf5_structure(name, obj):
        print(name)
    
    h5file.visititems(print_hdf5_structure)  
   
data = read_mesh_data(infile_p, msh, "Function/f/9_9602000000034643")

# Create function and then assign the data
phi = Function(Vv)
phi.x.array[:]= data.x.array    

# Assign values to u_transfer function
grad_phi_norm = sqrt(inner(grad(phi), grad(phi))) 


# ------------------------------
# ------------------------------
# Define Function Spaced, Trial and Test Functions
# ------------------------------
# ------------------------------
# Define function spaces and mixed (product) space
P1 = element("Lagrange", msh.basix_cell(), 1)
R_elem = element("DG", msh.topology.cell_name(), 0)
CG_elem = element("CG", msh.topology.cell_name(), 1)

# Assemble mixed element space
V = functionspace(msh, CG_elem)

psi0, n0, p0, X0 = Function(V), Function(V), Function(V), Function(V)
psi1, n1, p1, X1 = Function(V), Function(V), Function(V), Function(V)
psih, nh, ph, Xh = TrialFunction(V), TrialFunction(V), TrialFunction(V), TrialFunction(V) # Trial function
v,    vn, vp, vx = TestFunction(V),  TestFunction(V),  TestFunction(V),  TestFunction(V)  # Test function
varphi_n = Function(V)
varphi_p = Function(V)
 
# ------------------------------
# ------------------------------
# Parameters
# ------------------------------
# ------------------------------
EL_nfa       = -4.10          # LOMO
EL_p         = -3.28          # LOMO
EH_nfa       = -5.65          # HOMO
EH_p         = -5.13          # HOMO
D_X          = 1e-2           # Diffusion coefficients
mu_n, mu_p   = 3 , 1          # Mobility
D_n,  D_p    = 3 , 1          # D_n = mu_n and D_p = mu_p
eps_e        = 1e-1           # Permittivity
G_opt        = 16990          # the photo-generation rate for excitons
gamm         = 0.6987 
dt           = 1e-4           # Time step
T            = 300            # Temperature 
t            = 0.0            # initial and final time
TT           = 5000*dt        # initial and final time
N_n          = 1              # total density of transport states
N_p          = 1              # total density of transport states  
sig_n        = 0.02           # dimensionless quantities of the variance
sig_p        = 0.02           # dimensionless quantities of the variance 
s_n          = 0.3868         # sig_n/(k_b*T)         # dimensionless quantities of the variance
s_p          = 0.3868         # sig_n/(k_b*T)         # dimensionless quantities of the variance 
n_re         = 0.2            # the rate of geminate recombination of the excitons
n_di         = 0.8            # the exciton dissociation rate
C            = 0.0            # the doping profile 
ViT          = 0.0            # the corresponding externally applied contact voltage on Γ_top/org
ViB          = 0.0            # the corresponding externally applied contact voltage on Γ_bot/org
N_intr       = 0              # or 1e-32

theta = 0.01 
alpha = 1
beta  = 1



# Domain coordinate
coords = msh.geometry.x     # shape (N, 3)

# Bounding box in 3D
x_min, y_min, z_min = np.min(coords, axis=0)
x_max, y_max, z_max = np.max(coords, axis=0)

# Domain sizes
Lx = x_max - x_min
Ly = y_max - y_min
Lz = z_max - z_min

# Useful boundary coordinates
y_top_org = y_max
y_bottom_org = y_min

# Create a boundary measures
ds = setup_boundary_measures(msh, Lx, Ly, y_top_org, y_bottom_org)



# -----------------------------------------------------------------------------
# -----------------------------------------------------------------------------
# Recombination term: R = r_0(n,p,T) * n * p * (1-exp((φ_n - φ_p)/T )) + |∇Φ|X  in Ω_org
# -----------------------------------------------------------------------------
# -----------------------------------------------------------------------------

R_n = gamm * (nh * p0 - N_intr)  
R_p = gamm * (n0 * ph - N_intr)  


# ------------------------------------------------------------
# ------------------------------------------------------------
# Coupled Electron-Hole Continuity Equations (Drift-Diffusion)
#  ∂n/∂t - ∇·( - μ_n * n * ∇φ_n ) = - R   OR   ∂n/∂t - ∇·( - μ_n * n * ∇φ  +  D_n * ∇n ) = - R 
#  ∂p/∂t + ∇·( - μ_p * p * ∇φ_p ) = - R   OR   ∂p/∂t + ∇·( - μ_p * p * ∇φ  -  D_p * ∇p ) = - R 
# ------------------------------------------------------------
# ------------------------------------------------------------
## For phi_nfa and time-dependet n and p    
# A_n = (1 / dt) * inner(nh, vn) * dx  + D_n * inner( grad(nh), grad(vn)) * dx \
#       - mu_n * inner( nh * grad(psi1), grad(vn)) * dx  \
#       - mu_n * inner( nh *(- (EL_nfa - EL_p)*grad(phi)), grad(vn)) * dx \
#       + gamm *inner( nh * p0 ,vn)*dx 
# b_n = (1 / dt) * inner(n0, vn) * dx  + inner(beta*grad_phi_norm * X0, vn) * dx


# A_p = (1 / dt) * inner(ph, vp) * dx  + D_p *  inner( grad(ph), grad(vp)) * dx \
#      +  mu_p* inner( ph * grad(psi1), grad(vp)) * dx \
#      +  mu_p* inner( ph * (- (EH_nfa - EH_p)*grad(phi)), grad(vp)) * dx \
#      + gamm * inner(n0 * ph,vp)*dx
     
# b_p = (1 / dt) * inner(p0, vp) * dx  + inner(beta*grad_phi_norm * X0, vp) * dx


# In gummel iterations, you could also solve stationary equations at each time-step
A_n =  D_n * inner( grad(nh), grad(vn)) * dx \
      - mu_n * inner( nh * grad(psi1), grad(vn)) * dx  \
      - mu_n * inner( nh *(- (EL_nfa - EL_p)*grad(phi)), grad(vn)) * dx \
      + gamm *inner( nh * p0 ,vn)*dx 
b_n =  inner(beta*grad_phi_norm * X0, vn) * dx


A_p =  D_p *  inner( grad(ph), grad(vp)) * dx \
     +  mu_p* inner( ph * grad(psi1), grad(vp)) * dx \
     +  mu_p* inner( ph * (- (EH_nfa - EH_p)*grad(phi)), grad(vp)) * dx \
     + gamm * inner(n0 * ph,vp)*dx
     
b_p =  inner(beta*grad_phi_norm * X0, vp) * dx

# ---------------------------------------------------------------------------------------
# ---------------------------------------------------------------------------------------
# Poisson Equation (Electrostatics interaction) - ∇·(ε∇φ) = C - n + p in Ω_org 
# --------------------------------------------------------------------------------------
# ---------------------------------------------------------------------------------------
A_psi =  inner(eps_e * grad(psih), grad(v)) * dx  
b_psi =   inner((C - n0 + p0), v) * dx  

# ------------------------------------------------------------------------------------------
# ------------------------------------------------------------------------------------------
# Exciton Continuity Equation: dX/dt = ∇·(D_X ∇X) + G - (η_re + η_di)X - |∇Φ|X in Ω_org 
# ------------------------------------------------------------------------------------------
# ------------------------------------------------------------------------------------------
# Bilinear Form
a_X = (1 / dt) * inner(Xh, vx) * dx + D_X * inner(grad(Xh), grad(vx)) * dx \
     + inner( alpha*grad_phi_norm * Xh , vx) * dx \
     + inner( (n_re + n_di) * Xh , vx) * dx  

#  Linear Form 
L_X = (1 / dt) *inner(X0 , vx) * dx + inner(G_opt , vx) * dx 


path = "results/Gummel"    
filename1 = f"{path}/psi/psi.xdmf"
file1 = XDMFFile(msh.comm, filename1, "w") 
file1.write_mesh(msh)       

filename2 = f"{path}/n/n.xdmf"
file2 = XDMFFile(msh.comm, filename2, "w") 
file2.write_mesh(msh)  

filename3 = f"{path}/p/p.xdmf"
file3 = XDMFFile(msh.comm, filename3, "w") 
file3.write_mesh(msh)  

filename4 = f"{path}/X/X.xdmf"
file4 = XDMFFile(msh.comm, filename4, "w") 
file4.write_mesh(msh)  

filename5 = f"{path}/varphi_n/varphi_n.xdmf"
file5 = XDMFFile(msh.comm, filename5, "w") 
file5.write_mesh(msh)

filename6 = f"{path}/varphi_p/varphi_p.xdmf"
file6 = XDMFFile(msh.comm, filename6, "w") 
file6.write_mesh(msh)


# ------------------------------
# Dirichlet Boundary Condition
# ------------------------------
# For psi*
psi_star_solution = Function(V)
# psi_star_solution.x.array[:] = 0.5*(np.log(N_p/N_n) + s_p-s_n + EH_nfa + (EH_p - EH_nfa)*phi.x.array + EL_nfa + (EL_p - EL_nfa)*phi.x.array)  # for phi_polymer
psi_star_solution.x.array[:] = 0.5*(np.log(N_p/N_n) + s_p-s_n + EH_p + (EH_nfa - EH_p)*phi.x.array + EL_p + (EL_nfa - EL_p)*phi.x.array)  # for phi_nfa


#------------------------
# Initial Cond of Electrical Potential and Fermi potentials
#------------------------
dpsi, n_init, p_init, varphi_init_n, varphi_init_p = Init_Psi()

psi1.x.array[:] = dpsi.x.array
n1.x.array[:]   = n_init.x.array
p1.x.array[:]   = p_init.x.array

psi0.x.array[:] = psi1.x.array
n0.x.array[:]   = n1.x.array
p0.x.array[:]   = p1.x.array

X1.x.array[:] = 0.0
X1.x.scatter_forward()

X0.x.array[:] = X1.x.array

#------------------------
# Auxilary function for contact terminal currents 
#------------------------
T_top, T_bottom = Aux_Function()


# Save the initial conditions
file1.write_function(psi1, t)
file2.write_function(n1, t)
file3.write_function(p1, t)
file4.write_function(X1, t)
file5.write_function(varphi_init_n, t)
file6.write_function(varphi_init_p, t)


# Setup iteration counter
it = 1   # for time iterations
iter = 1 # for the damped update

times     = []
currentsT, currentsB  = [], []
currentsT2, currentsB2  = [], []
currentsT3, currentsB3  = [], []


# np.set_printoptions(threshold=np.inf)
newton_iterations_psi = []
gmres_iterations_list_psi = []

newton_iterations_w = []
gmres_iterations_list_w = []
gmres_iterations_list_X = []
gmres_iterations_list_psi = []
gmres_iterations_list_n = []
gmres_iterations_list_p = []



# Time loop   
while ViT < 10:
    
    # Dirichlet Boundary Condition
    bcs_psi, bcs_n, bcs_p = define_boundary_condition(ViT, ViB)
    
    #------------------------
    # Solution of Electrical Potentials
    #------------------------
    problem_psi = LinearProblem(A_psi, b_psi, bcs=bcs_psi, u=psi1, petsc_options={"ksp_type": "gmres", "pc_type": "gamg",  "ksp_rtol": 1e-6, "ksp_atol": 1e-8})
    problem_psi.solve() 
    ksp = problem_psi.solver
    gmres_iterations_psi = ksp.getIterationNumber() 
    gmres_iterations_list_psi.append(gmres_iterations_psi) 
    print(f"Poisson Step {int(t / dt)}: num GMRES iterations (last step): {gmres_iterations_psi}")
    
    # Apply damping to each variable
    # Mix old and new solutions 
    if t > 0:
        psi1.x.array[:] = damped_update(psi0.x.array, psi1.x.array, iter)
    
    #------------------------------
    # Solution of Elec-Hole
    #------------------------------
    problem_n = LinearProblem(A_n, b_n, bcs=bcs_n, petsc_options={"ksp_type": "gmres", "pc_type": "gamg",  "ksp_rtol": 1e-6, "ksp_atol": 1e-8})
    n1 = problem_n.solve() 
    ksp = problem_n.solver
    gmres_iterations_n = ksp.getIterationNumber() 
    gmres_iterations_list_n.append(gmres_iterations_n) 
    print(f"Elec {int(t / dt)}: num GMRES iterations (last step): {gmres_iterations_n}")

    problem_p = LinearProblem(A_p, b_p, bcs=bcs_p, petsc_options={"ksp_type": "gmres", "pc_type": "gamg",  "ksp_rtol": 1e-6, "ksp_atol": 1e-8})
    p1 = problem_p.solve() 
    ksp = problem_p.solver
    gmres_iterations_p = ksp.getIterationNumber() 
    gmres_iterations_list_p.append(gmres_iterations_p) 
    print(f"Hole {int(t / dt)}: num GMRES iterations (last step): {gmres_iterations_p}")

    # Apply damping to each variable
    # Mix old and new solutions    
    if t > 0:
        n1.x.array[:] = damped_update(n0.x.array, n1.x.array, iter)
        p1.x.array[:] = damped_update(p0.x.array, p1.x.array, iter)
    
    #---------------------
    # Solution of Exciton
    #---------------------
    # Create  problem and solver
    problem_X = LinearProblem(a_X, L_X, petsc_options={"ksp_type": "gmres", "pc_type": "gamg",  "ksp_rtol": 1e-6, "ksp_atol": 1e-8})
    X1 = problem_X.solve() 
    ksp = problem_X.solver
    gmres_iterations = ksp.getIterationNumber() 
    gmres_iterations_list_X.append(gmres_iterations)
    print(f"Exciton Step {int(t / dt)}: num GMRES iterations (last step): {gmres_iterations}")      

    # Apply damping to each variable
    # Mix old and new solutions 
    X1.x.array[:]   = damped_update(X0.x.array,X1.x.array,   iter)
          
    
    t += dt
    file1.write_function(psi1, t)
    file2.write_function(n1, t)
    file3.write_function(p1, t)
    file4.write_function(X1, t)

    varphi_n_ex, varphi_p_ex = fvarphi_np(psi1, n1, p1)
    expr_vn = Expression(varphi_n_ex, V.element.interpolation_points())
    expr_vp = Expression(varphi_p_ex, V.element.interpolation_points())    
    
    varphi_n.interpolate(expr_vn)
    varphi_p.interpolate(expr_vp)
    
    file5.write_function(varphi_n, t)
    file6.write_function(varphi_p, t)    


    # Compute current
    I_top, I_bottom, I_top2, I_bottom2, I_top3, I_bottom3 = compute_current(psi1, varphi_n, varphi_p, n1, p1)

    times.append(t)
    
    err_n, err_p, err_psi, err_X = compute_error(n1, n0, p1, p0, psi1, psi0, X1, X0)
    
    error = max(err_n, err_p) # or error = max(err_n, err_p, err_psi, err_X) 
                              # but err_n, err_p are more dominant
    
    print(f"Iteration {int(t / dt)}: "
          f"err_n = {err_n:.3e}, "
          f"err_p = {err_p:.3e}, "
          f"max = {error:.3e}")
    
    tol = 1e-8
    if error < tol:
        print(f"Converged after {iter} iterations with error {error:.2e}")
        ViT         +=   0.02
        print(f"Current external voltage: {ViT}")
        currentsT.append(I_top)   
        currentsT2.append(I_top2) 
        currentsT3.append(I_top3)  
        currentsB.append(I_bottom)   
        currentsB2.append(I_bottom2) 
        currentsB3.append(I_bottom3)  
        iter = 0
        

       
    ## Update solution ##
    psi0.x.array[:] = psi1.x.array  
    n0.x.array[:] = n1.x.array 
    p0.x.array[:] = p1.x.array       
    X0.x.array[:] = X1.x.array 
       
    it +=1
    iter += 1
    
# Close files when done
file1.close()
file2.close()
file3.close()
file4.close()
file5.close()
file6.close()

np.save( f"{path}/currentsT.npy", currentsT)
np.save( f"{path}/currentsT2.npy", currentsT2)
np.save( f"{path}/currentsT3.npy", currentsT3)
np.save( f"{path}/currentsB.npy", currentsB)
np.save( f"{path}/currentsB2.npy", currentsB2)
np.save( f"{path}/currentsB3.npy", currentsB3)

np.save( f"{path}/gmresPsi.npy", gmres_iterations_list_psi)
np.save( f"{path}/gmresN.npy", gmres_iterations_list_n)
np.save( f"{path}/gmresP.npy", gmres_iterations_list_p)
np.save( f"{path}/gmresX.npy", gmres_iterations_list_X)
