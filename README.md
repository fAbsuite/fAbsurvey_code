# Numerical methods and experiments for f(A)b
[![Version](https://img.shields.io/github/v/tag/fAbsuite/fAbsurvey_code?label=version)](https://github.com/fAbsuite/fAbsurvey_code/tags)
[![MATLAB](https://github.com/fAbsuite/fAbsurvey_code/actions/workflows/run-experiments.yml/badge.svg?branch=main)](https://github.com/fAbsuite/fAbsurvey_code/actions/workflows/run-experiments.yml)
[![License](https://img.shields.io/github/license/fabsuite/fabsurvey_code?label=license)](LICENSE.md)

MATLAB implementations and numerical experiments accompanying the survey:


> Kai Bergermann, Massimiliano Fasi, Stéphane Gaudreault, Xiaobo Liu, Kathryn
> Lund, Stefano Pozza, and Marcel Schweitzer, "Computing the Action of Matrix
> Functions," (2026).

The methods include a priori polynomial and rational approximations, Lanczos
and rational Krylov approximations, convergence bounds, and error estimators.

## Requirements

This code only requires a standard MATLAB installation and does not use any
toolboxes or external input data. It was tested with MATLAB R2020b, R2024b,
and R2026a.

The [Rational Krylov Toolbox (RKToolbox)](https://guettel.com/rktoolbox/)
provides more general implementations of rational Krylov methods and RKFIT.
The experiments here use our self-contained implementations in `algorithms/`.

## Usage

All experiments can be run with the following two commands from the project
directory:

```matlab
cd experiments
run_experiments
```

Each experiment can also be run individually. See `experiments/run_experiment.m`
for examples showing how the parameters can be set up.

## Contents

- [algorithms/](algorithms/README.md): numerical methods, calling syntax,
  and mathematical assumptions.
- [experiments/](experiments/README.md): experiment drivers, problem
  definitions, and output conventions.

Figures and tab-separated tables of numerical results are written to
`experiments/output/`.
