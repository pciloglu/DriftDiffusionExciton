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

## Citation

If you use this code in your research, please cite:

> P. Çiloğlu, C. Tretmans, C. Deibel, R. MacKenzie, R. Herzog, J.-F. Pietschmann, M. Stoll,
> *Modeling and Simulation of Device Performance in Organic Photovoltaics*,
> arXiv:2601.05596, 2026. [https://arxiv.org/abs/2601.05596](https://arxiv.org/abs/2601.05596)

```bibtex
@misc{Ciloglu2026arXiv,
  author        = {\c{C}ilo\u{g}lu, Pelin and Tretmans, Carmen and Deibel, Carsten and MacKenzie, Roderick and Herzog, Roland and Pietschmann, Jan-F. and Stoll, Martin},
  title         = {Modeling and Simulation of Device Performance in Organic Photovoltaics},
  year          = {2026},
  eprint        = {2601.05596},
  archivePrefix = {arXiv},
  primaryClass  = {math.NA},
  url           = {https://arxiv.org/abs/2601.05596}
}
```
