# DriftDiffusionExciton

This repository contains the code accompanying the paper

> **Modeling and Simulation of Device Performance in Organic Photovoltaics**\
> P. Çiloğlu, C. Tretmans, C. Deibel, R. MacKenzie, R. Herzog, J.-F. Pietschmann, M. Stoll\
> *SIAM Journal on Scientific Computing*, 48(6), B1037–B1064, 2026.
> [doi:10.1137/26M1839276](https://doi.org/10.1137/26M1839276) 

It provides a finite element implementation of the coupled Poisson, drift–diffusion, and exciton transport equations for organic photovoltaic (OPV) devices using DOLFINx, together with Newton, Gummel, and Semi-Newton/Gummel solvers. The code can be used to reproduce the numerical results of the paper.

If you use this code, please cite the paper (see [Citation](#citation)).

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

## Citation

If you use this code in your research, please cite:

> P. Çiloğlu, C. Tretmans, C. Deibel, R. MacKenzie, R. Herzog, J.-F. Pietschmann, M. Stoll,
> *Modeling and Simulation of Device Performance in Organic Photovoltaics*,
> SIAM Journal on Scientific Computing 2026 48:6, B1037-B1064 10.1137/26M1839276 

```bibtex
@article{doi:10.1137/26M1839276,
author = {{\c C}ilo{\u g}lu, Pelin and Tretmans, Carmen and Deibel, Carsten and MacKenzie, Roderick and Herzog, Roland and Pietschmann, Jan-F. and Stoll, Martin},
title = {Modeling and Simulation of Device Performance in Organic Photovoltaics},
journal = {SIAM Journal on Scientific Computing},
volume = {48},
number = {6},
pages = {B1037-B1064},
year = {2026},
doi = {10.1137/26M1839276},
URL = {https://doi.org/10.1137/26M1839276},
eprint = {https://doi.org/10.1137/26M1839276},
abstract = { Abstract. We present a pipeline to study the device performance of organic solar cells in silico. We introduce a mathematical model that includes the dynamics of excitons as well as their dissociation at bulk heterojunctions within the nanomorphology of the active layer. This is combined with realistic morphologies that we obtain from a detailed phase-field model. To solve the coupled nonlinear system, we use a finite element discretization, robust linear solvers, and three numerical schemes: Newton, Gummel, and semi-Newton–Gummel. This allows for an efficient simulation of the complete organic photovoltaic device and results in current-voltage curves that can readily be compared to measured data. }
}
```
