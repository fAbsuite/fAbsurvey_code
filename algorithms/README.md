# Numerical algorithms

MATLAB implementations of matrix-function approximations, Krylov basis
construction, convergence bounds, and error estimators. The functions use
base MATLAB and return numerical results independently of the experiment
drivers.

## Krylov subspace methods

From the directory containing `algorithms`:

```matlab
addpath algorithms
A = gallery('poisson', 10);       % Sparse, non-diagonal SPD matrix
b = (1:size(A, 1)).';
f = @(x) exp(-2*x);

y = lanczos_action(f, A, b, 30);
[y, history] = lanczos_action(f, A, b, 30);

poles = repmat([0, Inf], 1, 15);  % Extended Krylov: 30 extensions
y = rational_krylov_action(f, A, b, poles);
```

`f` is a vectorized scalar handle, applied to projected eigenvalues. The
action routines assume Hermitian `A` and a nonzero column vector `b`.
They retain its magnitude and support sparse/full and real/complex
Hermitian matrices. With one output, only the final projected action is
evaluated. The optional history contains dimensions `1,2,...`; invariant
subspace breakdown shortens it.

The Krylov routines provide basis construction and projected actions:

| Function | Contents |
|---|---|
| `lanczos(A,b,m)` | Full three-term recurrence with reorthogonalization; returns `[V,T,beta]`. |
| `lanczos_action(f,A,b,m)` | Calls Lanczos and evaluates `V*f(T)*V'*b`; optional outputs are `[y,history,V,T,beta]`. |
| `rational_arnoldi(A,b,poles)` | Shifted solves, orthogonalization, and the pencil `A*V*K = V*H`; returns `[V,H,K]`. Also supports non-Hermitian matrices. |
| `rational_krylov_action(f,A,b,poles)` | Builds a rational basis and evaluates `V*f(V'*A*V)*V'*b`; optional approximation history. |

Each finite pole uses `(A-xi*I)\v`, while infinity uses `A*v`; `m-1` poles
give at most dimension `m`. Finite poles must avoid the spectrum. Use
`help lanczos` for the extra next vector and terminal coupling coefficient.

## Prescribed approximations

The first argument selects the approximation method. The remaining
arguments specify the matrix, vector, and method parameters.

| Call | Approximation |
|---|---|
| `exponential_action('taylor',A,b,t,m,s,mu)` | Degree-`m` Taylor stages for `exp(-t*A)*b`, with `s=1`, `mu=0` if omitted. |
| `exponential_action('chebyshev',A,b,t,m,[a,z])` | Degree-`m` Chebyshev expansion, including Bessel coefficients and the recurrence. |
| `exponential_action('leja',A,b,t,m,[a,z])` | Degree-`m` Leja interpolation, including points, divided differences, and Newton evaluation. An optional last argument `[a1,z1; a2,z2]` supplies two cluster intervals. |
| `rational_action('gauss-jacobi',A,b,N,tau)` | `A^(-1/2)*b` using `N` quadrature nodes and substitution scale `tau`. |
| `rational_action('sinc',A,b,q)` | `A^(-1/2)*b` using `2*q+1` nodes, `q>=1`. |
| `rational_action('zolotarev',A,b,N,[a,z])` | Type-`(N-1,N)` inverse-square-root approximation. |
| `rational_action('bura',A,b,N,a)` | BURA inverse-square-root approximation using `N` shifted solves and a positive lower spectral bound `a`. |
| `rational_action('partial-fractions',A,b,shifts,weights)` | Sum of weighted shifted inverses; poles are `-shifts`. |

For example:

```matlab
[y, history] = exponential_action('chebyshev', A, b, 2, 40, [0.1, 8]);
y = rational_action('gauss-jacobi', A, b, 20, sqrt(0.1*8));
```

The exponential histories contain degrees `0:m`. Column `j+1` uses `j`
products for Chebyshev/Leja and `s*j` for Taylor. Taylor history evaluates
each degree separately. Quadrature rules at different node counts are
constructed separately, so the comparison calls the complete method once
per count.

Chebyshev and Leja assume Hermitian `A`, spectrum in `[a,z]`, and `t>=0`.
The inverse-square-root constructors require positive definiteness;
Zolotarev also uses both positive endpoints. Taylor and the partial-fraction
evaluator support non-Hermitian matrices too, provided the shifted systems
are invertible.

BURA constructs the type-`(N,N)` best uniform rational approximation `r`
to `sqrt(t)` on `[0,1]`, then evaluates `r(a*A^(-1))*b/sqrt(a)` through
partial fractions. It uses only the lower spectral bound, with
`0 < a <= lambda_min(A)`. A square-root specialization of
[Hofreither's BRASIL algorithm](https://doi.org/10.1007/s11075-020-01042-0)
equilibrates the scalar error peaks to relative tolerance `1e-6`.
The evaluation requires `N` shifted solves and a constant multiple of `b`.

## Bounds and estimators

```matlab
[y, history, V, T, beta] = lanczos_action(f, A, b, 30);
saad = exponential_estimators('saad', T, beta, norm(b), 2);
bound = lanczos_bounds('exponential', [0.1, 8], (1:30).', norm(b), 2);
```

| File | Methods |
|---|---|
| `lanczos_bounds.m` | `'exponential'` and `'invsqrt'` a priori bounds; the inverse square root omits the final time argument. |
| `exponential_estimators.m` | `'saad'`, `'jawecki'`, `'residual'`, and `'contour'`, each computed on request. The contour construction and integration are in the same file. |
| `invsqrt_estimators.m` | Inverse-square-root contour bounds and Gauss/Radau error-function bounds. |
| `iterate_difference.m` | Forward difference with a chosen delay, applied to an approximation history. |

Use `help exponential_estimators` and `help invsqrt_estimators` for the
complete calling syntax. The estimators use computed Lanczos data
and supplied spectral bounds, without a reference matrix-function action.
Contour integration and residual maximization are floating-point
evaluations, not interval-certified enclosures.

## Rational Krylov pole selection

`pole_selection.m` contains prescribed equidistributed Zolotarev sequences
and a residual-based online rule:

```matlab
interval = [0.1, 8];
poles = pole_selection('eds-laplace', interval, 29);
y = rational_krylov_action(f, A, b, poles);

choosePole = @(theta, used) pole_selection('adaptive', interval, theta, used);
[y, history, poles] = rational_krylov_action(f, A, b, choosePole, 30);
[V, H, K, poles] = rational_arnoldi(A, b, choosePole, 30);
```

`'eds-laplace'` is for Laplace-Stieltjes functions; `'eds-cauchy'` is for
Cauchy-Stieltjes functions. Both return prescribed nested sequences using
the elliptic maps of
[Massei and Robol, Section 3.5](https://arxiv.org/abs/1908.02032).

The adaptive callback receives the current Ritz values `theta` and
previously used poles `used`. It requires Hermitian positive-definite `A`
and spectral bounds `[a,z]`. It seeds the run with `-a` and `-z`, then
maximizes `prod(abs(x-used))/prod(abs(x-theta))` on `[-z,-a]`. The space
starts with `b`, so at dimension `m` there are `m` Ritz values and `m-1`
finite poles. Logarithms avoid overflowing products; `fminbnd` searches
between previously used poles in logarithmic coordinates. The rule uses
no function values or reference solution. It is the residual strategy of
Section 6.3.2; see also
[Druskin and Simoncini (2011), Section 2](https://www.dm.unibo.it/~simoncin/ratkr_revrev1.pdf).

Adaptive poles are chosen inside the Arnoldi loop. The optional last output
records attempted poles, including one that causes terminal breakdown.
For prescribed poles, the sequence length determines the maximum dimension;
omit the final dimension argument.

Problem settings, references, plotting, and output writing live in
[`../experiments/`](../experiments/README.md).
