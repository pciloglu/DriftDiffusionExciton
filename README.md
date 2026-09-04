# DriftDiffusionExciton

Finite element implementation of coupled Poisson, drift–diffusion, and exciton transport equations for organic photovoltaic (OPV) devices using DOLFINx.

The repository contains Newton, Gummel, and Semi-Newton/Gummel solvers for simulating charge transport and exciton dynamics in organic solar cells.

## Features

- Coupled Poisson and drift–diffusion equations
- Exciton transport model
- Newton solver
- Gummel iteration
- Semi-Newton/Gummel algorithm
- Finite element discretization
- Current–voltage (J–V) curve computation

## Repository Structure

```
data/           Data
results/        Output data
```
## Software Requirements

The code has been tested with

- DOLFINx 0.9.0
- PETSc
- mpi4py
- petsc4py
- UFL
- Basix
- NumPy
- h5py
- ADIOS2 / adios4dolfinx

## Running

```bash
python3 DD_Excition_SemiNewton.py
```

## References

If you use this repository, please cite our related publications.
