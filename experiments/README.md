# Numerical experiments

Experiments comparing prescribed approximations, Krylov methods,
convergence bounds, and error estimators for matrix-function actions.
The implementations are provided in
[`../algorithms/`](../algorithms/README.md).

## Requirements and execution

Base MATLAB, tested with R2026a. No additional toolboxes or input data are
required. From this directory, run:

```matlab
run_experiments
```

Each experiment adds `../algorithms` to the MATLAB path and can also be run
individually.

| Command | Experiment |
|---|---|
| `comparison_prescribed_polynomial_methods` | Taylor, Chebyshev, and Leja approximations to exp(-0.3A)b on equispaced and clustered spectra; an additional Leja curve uses the two cluster intervals. |
| `comparison_prescribed_rational_methods` | Gauss-Jacobi, sinc, Zolotarev, and BURA approximations to A^(-1/2)b on [0.1,10] and [0.01,100]. |
| `krylov_apriori_bounds` | Lanczos errors and a priori bounds for the exponential and inverse square root on both spectral intervals. |
| `krylov_error_estimators` | Lanczos error estimators for exp(-tA)b with t=0.1 and t=2, and for A^(-1/2)b. |
| `comparison_rational_krylov_methods` | Polynomial, shift-and-invert, extended, EDS, and residual-adaptive rational Krylov approximations to exp(-2A)b and A^(-1/2)b on the same matrix. |

## Problem definitions

Each driver contains two configuration sections:

- **Problem setup: edit this section.** defines the scalar functions,
  matrices, and starting vectors.
- **Numerical settings** specifies iteration limits, polynomial degrees,
  quadrature parameters, and estimator settings.

For example, a non-diagonal problem in
`comparison_rational_krylov_methods.m` can be specified by:

```matlab
A = gallery('poisson', 20);    % Sparse symmetric positive-definite matrix
b = (1:size(A, 1)).';
b = b / norm(b);               % Optional normalization
```

The two scalar functions are `f1` and `f2` in the same setup section. Drivers
with two matrices use the pairs `A1, b1` and `A2, b2`. Each starting vector
must be a nonzero column vector with the same number of rows as its matrix.

The experiments assume real symmetric or complex Hermitian
positive-definite matrices, supplied as sparse or full matrices. Default
matrices are diagonal to prescribe their spectra explicitly. The algorithms
use matrix-vector products and shifted linear solves. 

The Krylov action routines accept vectorized scalar function handles.
They evaluate `f(T)` through the eigendecomposition of the projected matrix
`T = V'*A*V`, giving the approximation `V*f(T)*V'*b`. Prescribed
approximations and function-specific error bounds use formulas for the
stated function families. Changing those functions requires corresponding
changes to the coefficients, quadrature rules, or bounds. Exponential time
parameters can be changed directly in the setup.

`private/reference_spectrum.m` computes a dense Hermitian
eigendecomposition of `(A + A')/2` in double precision for reference actions
and spectral endpoints. Given eigenvectors `Q` and eigenvalues `lambda`,
the reference action is `y_ref = Q*(f(lambda).*(Q'*b))`, also evaluated in
double precision.
Approximation routines receive the matrix, vector, and any required
spectral bounds independently of the reference decomposition.

## Output conventions

Figures are displayed and saved in `output/` as vector PDFs and PNGs.
Tab-separated `.dat` files contain the plotted values, including samples
outside the visible axis limits. Output names follow the driver names,
with a suffix identifying each problem or function.

Forward errors are measured against the computed reference action as
`norm(y_ref - y_m, 2)`. Tables for bounds and estimators label this column
`error`. The first table column records the abscissa:

| Experiment family | First column | Interpretation |
|---|---|---|
| Prescribed polynomial methods | `matvecs` | Number of matrix-vector products. |
| Prescribed rational methods | `solves` | Number of shifted linear solves. |
| Krylov methods, bounds, and estimators | `iter` | Krylov subspace dimension. |

These counts measure approximation work. Shifted solve counts exclude the
cost of constructing rational coefficients. Krylov methods have different
solve costs, and adaptive pole selection also requires Ritz value
computation and scalar maximization. `NaN` denotes an unavailable sample,
such as an odd product count for two-stage Taylor approximation.
