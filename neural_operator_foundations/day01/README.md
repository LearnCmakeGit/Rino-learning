# Day 1 — Function-to-function mapping / Solution operator

Target: 30–60 minutes. No network or training today.

## 1. Mathematics (1D Poisson, homogeneous Dirichlet)

On x in [0,1], solve -u''(x) = f(x), u(0)=u(1)=0.

Generate a family of RHS functions by random Fourier sine amplitudes:

- f(x) = sum_{k=1}^K a_k sin(k*pi*x)
- u(x) = sum_{k=1}^K [a_k / (k*pi)^2] sin(k*pi*x)

Differentiating each sine twice and applying the minus sign recovers f; both endpoints satisfy the boundary condition. This is a supervised non-identity solution operator f -> u, i.e. an inverse differential operator for one fixed PDE. It is not yet evidence for general PDE or cross-resolution performance.

Use K=4, independent a_k ~ N(0,1). Each function has its own coefficient vector.

## 2. Representative PyTorch idioms

These examples are for learning, not a complete assignment solution.

Shared basis (same coordinates for all samples):

```python
import torch
coeff = torch.tensor([[1., 2.], [3., 4.]])  # [B=2, K=2]
basis = torch.tensor([[1., 0., 2.], [0., 1., 3.]])  # [K=2, N=3]
values = coeff @ basis  # [B, N]
print(values)
```

Per-sample basis (different query positions for each sample):

```python
coeff = torch.randn(2, 4)        # [B, K]
basis = torch.randn(2, 7, 4)     # [B, Q, K]
values = torch.einsum("bk,bqk->bq", coeff, basis)
assert values.shape == (2, 7)
```

A plain multiply followed by sum over the last axis is equivalent: `(coeff[:, None, :] * basis).sum(dim=-1)`. These are three common ways to express tensor contractions; matmul for a shared basis, einsum or broadcasting for per-sample bases. Use whichever is clearest today.

## 3. Your assignment

Create `data_prac.py` here. Write your own `MakeData(num_samp=512, num_input=16, num_queries=24, num_modes=4)`. Reuse routine PyTorch styles from Day14 freely.

1. Sample coefficients [B,K] independently with torch.randn.
2. Make 16 shared uniformly spaced input sensors in [0,1].
3. Generate f_sensor by evaluating f on these fixed sensors; **input is f, not u**.
4. Draw independent random query points in [0,1] for each sample.
5. Evaluate the analytic u for the same coefficients at the queries.
6. Return f_sensor, query_x, query_u.

Expected tensor shapes:

| Tensor | Shape | Default |
|---|---|---|
| coefficients (internal) | [B,K] | [512,4] |
| f_sensor | [B,N] | [512,16] |
| query_x | [B,Q,1] | [512,24,1] |
| query_u | [B,Q,1] | [512,24,1] |

Helpful hint: the sine basis for the random query points can have shape [B,Q,K]. The eigenvalue divisor has shape [K]. Decide where to divide by it and which axis to sum.

## 4. Checks in main()

- Set torch.manual_seed(0), call MakeData, print/assert the three shapes; check finite values.
- Independently check a single sine mode: choose a=(1,0,0,0) on a grid including 0, 0.5 and 1. Expected f(0.5)=1, u(0.5)=1/pi^2, u(0)=u(1)=0 (up to floating-point error). You may factor out a reusable analytic evaluation helper to make this easy.
- Change B to 3 and Q to 11 to ensure your shapes are not hard-coded.
- Optional: inspect one function, compare f and u amplitudes; verify the interior finite-difference residual with a finer uniform query grid, observing second-order error rather than expecting exact zero.

No model yet. On Day 2 we will use this implementation as the dataset for DeepONet; train, validation and test sets will use independent coefficient draws. Do not give the model the true coefficients as inputs for the main experiment.

## 5. Questions for review

- Why does high-frequency mode k shrink by 1/(k*pi)^2?
- Why must f_sensor and query_u be generated from the same a?
- Does changing only the number of query points establish input-resolution invariance? Why not?

Submit your file and console output for review. The assistant will inspect math, broadcasting, indexing, test logic and clarity rather than replace your code.
