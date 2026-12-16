# jax-practice

Hands-on exercises, tutorials and unit tests for practicing core **JAX** concepts, for the ML framework JAX.

Code: https://github.com/jax-ml/jax
Documentation: https://docs.jax.dev/en/latest/

## Exercises

1. **`ex01_basics.py`**: Immutable array updates (`.at[].set`) and explicit PRNG key splitting (`jax.random.split`).
2. **`ex02_transforms.py`**: Core function transformations (`jax.jit`, `jax.grad`, `jax.vmap`).
3. **`ex03_linear_reg.py`**: End-to-end linear regression with `jax.value_and_grad` and `jax.tree.map`.

## Setup & Tests

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e . pytest
python -m pytest -v
```
