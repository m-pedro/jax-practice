# Tutorial 2: Core Transforms (`ex02_transforms.py`)

JAX's power comes from composable function transformations that take a pure Python function and return a new transformed function.

## The Big Three

- **`jax.jit(fn)`**: Traces `fn` once and compiles it into an optimized XLA kernel. Subsequent calls with the same input shapes and dtypes skip Python overhead completely.
- **`jax.grad(fn)`**: Returns a function that computes the exact gradient of a scalar-valued function with respect to its first argument using reverse-mode automatic differentiation.
- **`jax.vmap(fn)`**: Automatically vectorizes a single-example function across a batch dimension without manually rewriting broadcasting logic.

```python
# Vectorize a 1D dot product across a batch of vector pairs
batched_dot = jax.vmap(jnp.dot)
```

All three compose freely—for example, `jax.jit(jax.vmap(jax.grad(loss_fn)))` computes compiled per-example gradients in one line.
