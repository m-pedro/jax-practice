# jax-practice

Hands-on exercises, short tutorials, and unit tests for practicing core **JAX** concepts. JAX is a machine learning framework.

- **JAX Code:** https://github.com/jax-ml/jax
- **Documentation:** https://docs.jax.dev/en/latest/

## Exercises & Tutorials

1. **`ex01_basics.py`** ([Tutorial](tutorials/01_basics.md)): Immutable array updates (`.at[].set`) and explicit PRNG key splitting (`jax.random.split`).
2. **`ex02_transforms.py`** ([Tutorial](tutorials/02_transforms.md)): Core function transformations (`jax.jit`, `jax.grad`, `jax.vmap`).
3. **`ex03_linear_reg.py`** ([Tutorial](tutorials/03_linear_reg.md)): End-to-end linear regression with `jax.value_and_grad` and `jax.tree.map`.
4. **`ex04_pytrees.py`** ([Tutorial](tutorials/04_pytrees.md)): Working with nested parameter structures (`jax.tree.leaves`, `jax.tree.map`).
5. **`ex05_control_flow.py`** ([Tutorial](tutorials/05_control_flow.md)): Branching and loops under `jit` (`jax.lax.cond`, `jax.lax.scan`).
6. **`ex06_mlp_xor.py`** ([Tutorial](tutorials/06_mlp_xor.md)): 2-layer MLP trained on XOR using pure JAX pytrees and `lax.scan`.
7. **`ex07_custom_vjp.py`** ([Tutorial](tutorials/07_custom_vjp.md)): Straight-through estimators (`jax.lax.stop_gradient`) and custom gradients (`jax.custom_vjp`).
8. **`ex08_sharding.py`** ([Tutorial](tutorials/08_sharding.md)): Multi-device data parallelism (`jax.sharding.Mesh`, `NamedSharding`, `PartitionSpec`).

## Setup & Tests

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e . pytest
python -m pytest -v
```
