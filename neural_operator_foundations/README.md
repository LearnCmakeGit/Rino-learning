# Neural Operator Foundations — 7-day short course

Started: 2026-12-19. Separate from the completed Day01–14 Python/PyTorch course and from RINO paper research.

Goal: develop practical scientific ML and operator-learning skills, with an explicit path toward learned preconditioning and GPU operator performance.

| Unit | Focus | Practice |
|---|---|---|
| 1 | Function-to-function mapping | Analytic 1D Poisson input/output dataset |
| 2 | DeepONet | Branch/trunk networks and supervised solution operator |
| 3 | FNO | rFFT, complex spectral weights, 1D spectral convolution |
| 4 | Resolution & sampling | Distinguish input and output resolution; controlled evaluation |
| 5 | Learned inverse operator | Residual-to-correction mapping; generalization |
| 6 | ML preconditioner | Compare iterative convergence, true residual and time against baselines; distinguish fixed linear and nonlinear/variable preconditioning |
| 7 | Operator performance | PyTorch matmul/einsum/attention; accurate timing and profiling where hardware permits |

Each day is a learning unit, not a mandatory calendar deadline (target ~30–60 min). A later CUDA C++ course may cover kernel implementation separately.

## Working agreement
- Read representative idiomatic examples first when they help. The learner does not need to reinvent routine boilerplate.
- Learner independently implements the core assigned mathematical operation or model in `*_prac.py`, using examples as reference.
- Assistant reviews actual GitHub code, mathematics, tensor shapes, numerical checks and experiment design, before giving stronger hints or a full solution.
- No silent overwrites of learner practice or earlier coursework.
- Use independent train/validation/test splits, checkpoint reload equality and meaningful numerical diagnostics as relevant.
- Day 1 is data generation, not model training; Day 2 consumes this dataset.
- Do not interpret educational experiments as RINO claims or as evidence of large-scale production solver acceleration.

## Progress
- [Day 1 — Function-to-function mapping](day01/README.md): assignment prepared; learner implementation pending.
