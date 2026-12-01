# Numerical methods and experiments for f(A)b

MATLAB implementations and numerical experiments accompanying the 
survey "Computing the action of matrix functions". The methods include 
prescribed polynomial and rational approximations, Lanczos and rational 
Krylov approximations, convergence bounds, and error estimators.

## Requirements

Base MATLAB, tested with R2026a. No additional toolboxes or input data are
required.

The [Rational Krylov Toolbox (RKToolbox)](https://guettel.com/rktoolbox/)
provides more general implementations of rational Krylov methods and RKFIT.
The experiments here use our self-contained implementations in `algorithms/`.

## Usage

To run all experiments from the project directory:

```matlab
cd experiments
run_experiments
```

Each experiment can also be run individually. Its **Problem setup** 
section defines the scalar function, matrix, and starting
vector; **Numerical settings** contains the method parameters.

## Contents

- [algorithms/](algorithms/README.md): numerical methods, calling syntax,
  and mathematical assumptions.
- [experiments/](experiments/README.md): experiment drivers, problem
  definitions, and output conventions.

Figures and tab-separated numerical tables are written to
`experiments/output/`.
