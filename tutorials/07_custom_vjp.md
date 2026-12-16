# Tutorial 7: Custom Gradients & `stop_gradient` (`ex07_custom_vjp.py`)

Sometimes automatic differentiation isn't enough—an operation might be non-differentiable (like quantization or `sign`), or its naive derivative might overflow to `NaN`. JAX gives you two clean escape hatches.

## 1. `jax.lax.stop_gradient` (Straight-Through Estimator)

`jax.lax.stop_gradient(y)` acts as the identity function in the forward pass, but zeroes out gradients in the backward pass.

You can use it to build a **Straight-Through Estimator (STE)**—a function that outputs a discrete value in the forward pass while passing gradients straight through as if it were the identity:

```python
hard = jnp.where(x >= 0.0, 1.0, -1.0)
out = x + jax.lax.stop_gradient(hard - x)
```

In the forward pass, `x` cancels out and `out == hard`. In the backward pass, `stop_gradient` drops the second term, leaving `d(out)/dx = 1`.

## 2. `jax.custom_vjp` (Custom Reverse-Mode Gradients)

The naive derivative of $\log(1 + e^x)$ is $\frac{e^x}{1 + e^x}$. For large values like `x = 100.0`, `exp(100.0)` overflows in float32, producing `inf / inf = NaN`.

With `@jax.custom_vjp`, you define two helper functions and attach them with `.defvjp(fwd, bwd)`:

1. **`fwd(x)`**: Returns `(output, residuals)` where `residuals` is whatever the backward pass needs.
2. **`bwd(res, g)`**: Receives the residuals and incoming cotangent `g`, and returns a **tuple** of gradients—one per input argument.

Using `jax.nn.sigmoid(x)` in `bwd` keeps the gradient exact and finite (`1.0`) even at `x = 100.0`.
