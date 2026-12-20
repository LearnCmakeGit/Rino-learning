# Day14 — Final integration assessment: nonlinear function-family reconstruction

**Purpose:** Finish the two-week Python / NumPy / PyTorch foundations course with an independent end-to-end implementation. **User-selected architecture:** retain the Day13-style **encoder → latent vector → coordinate-query decoder**. The project is motivated by possible future operator-learning work, but this assessment is about PyTorch practice, not proving RINO or operator properties.

**Status (2026-12-19):** Core two-week foundations practice **closed** after end-to-end training, saved-model inference and multi-latent batch testing. This does **not** mean every original acceptance item passed: validation during training, explicit save/reload prediction equality and five pointwise comparison values remain unverified. See [FINAL_EXPERIMENT_NOTES.md](FINAL_EXPERIMENT_NOTES.md) for results, limitations, and next-course handoff.

## Revised task: reconstruct a family of nonlinear functions

Keep the function family from the learner's `day14/train_prac.py` draft:

```python
def wave(freq, phase, x):
    return torch.sin(2 * torch.pi * freq * x + phase) + 3 * x**2
```

Here **`3 * x**2` is intentional** (the original Day14 scalar-regression assignment's `0.3 * x**2` is superseded). Suggested sampling consistent with the draft:

- `freq ∈ [0.5, 3.0]` via `0.5 + 2.5 * torch.rand(...)`.
- `phase ∈ [0, 1)` radians via `torch.rand(...)` (not the earlier Day13 `[-π, π]` interval).
- 16 fixed input sensor positions on `[0,1]`.
- Random target query coordinates; 24 per function during training.
- 512 training functions, batch size 32, and a fixed seed as a reproducible starting point. You may tune epochs and learning rate but document them.

**Learning objective:** from samples of one function, predict its values at arbitrary query coordinates using the same encoder/decoder structure as Day13. This is a function-family reconstruction/continuous decoder task, not a demonstrated nontrivial PDE solution operator.

## Architecture to retain

| Tensor | Shape | Meaning |
|---|---|---|
| `input_u` | `[B, 16]` | sampled values at fixed input sensors |
| `z = encoder(input_u)` | `[B, latent_dim]` | function representation |
| `query_x` | `[B, Q, 1]` | query coordinates |
| `pred_u = decoder(z, query_x)` | `[B, Q, 1]` | predicted field at query points |
| `target_u` | `[B, Q, 1]` | truth at query points |

Keep your encoder and coordinate-query decoder, including `unsqueeze`, `expand`, and `cat`. You own the fixes to `self.encode/decode`, spelling, broadcasting, loss, assertions, and model instance invocation; **no reference solution is supplied**.

## Independent coding requirements

1. **`day14/model_prac.py`** — repair and complete your existing module while preserving the architecture.
2. **`day14/train_prac.py`** — repair data generation and shape discipline. Use `TensorDataset`/`DataLoader`, MSE loss, Adam, `zero_grad → backward → step`. Log properly averaged training MSE, and add validation MSE on **different sampled functions**; do not perform optimizer updates on validation.
3. **`day14/infer_prac.py`** — save and reload `state_dict`, use `model.eval()` and `torch.no_grad()`, and evaluate a **held-out set of independently sampled (freq, phase) functions**, not only a single hand-picked curve. Change the number of query coordinates (for example, 41 or 101) to verify query flexibility.

### Reproducible data split

Use separate `train`, `validation`, and `test` function sets (for example 512/128/256), and keep the test set untouched until the final evaluation. Use dedicated `torch.Generator().manual_seed(...)` values or an equivalent documented procedure for reproducible separate splits. If separate scripts regenerate test cases, use the same explicit test seed, sampling recipe, and query scheme.

**Important:** for broadcasting, `freq` and `phase` should align with `[B,16]` sensor samples and `[B,Q]` query samples, while final query targets must have the extra trailing feature dimension `[B,Q,1]`. Confirm shapes explicitly; do not rely on broadcasting to mask a mismatch.

### Required report

- Train and validation MSE (not the raw summed epoch loss).
- Held-out test MSE, RMSE, and maximum absolute error over the test set.
- At least five `(x, prediction, truth)` comparisons for one or more unseen test functions; state which function(s).
- Assert predicted/target shape equality before loss.
- Demonstrate model save/reload, and verify predictions after reload match before-save predictions (`torch.allclose`, or a clearly described equivalent check).
- Brief explanation of `train()` vs `eval()`, `zero_grad/backward/step`, shape handling, and what generalization the test does or does not establish.

## Acceptance checklist (reviewed 2026-12-19; core practice closed, remaining strict checks deferred)

- [x] Existing `model_prac.py` code errors independently fixed
- [x] Dataset broadcasting and target shapes correct
- [ ] Training loss correctly averaged, **but separate validation loss not implemented**
- [ ] Separate training/validation/test functions: train vs independent test done, **no separate validation**. Fixed seed-2026 test was used for model comparison, so a new final test is needed if formally selecting a model.
- [ ] Checkpoint saved/reloaded and used for batch inference; **before/after `torch.allclose` not shown**
- [ ] Held-out batch MSE/RMSE/max error reported for latent 2, 3, 5; **five pointwise predictions not shown**
- [x] GitHub practice code reviewed; `COURSE_HANDOFF.md` updated with the honest closure/remaining gaps

## Workflow

Fix the existing `*_prac.py` files yourself, run the experiments, and commit. Then request a GitHub review. The reviewer should inspect the *current* repository code, focus on conceptual and numerical correctness, and **not overwrite learner-written practice files**.

A separate Neural Operator course can follow Day14. There is no requirement to change to a plain scalar-regression MLP merely to finish this foundations course.
