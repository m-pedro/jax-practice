# Tutorial 3: Linear Regression (`ex03_linear_reg.py`)

This exercise puts `jax.value_and_grad`, `jax.jit`, and `jax.tree.map` together into a minimal gradient-descent training loop for $y = wx + b$.

## Key Patterns

1. **Store parameters in a `dict`**: `params = {"w": jnp.array(0.0), "b": jnp.array(0.0)}`.
2. **Compute loss and gradients in one pass**: `loss, grads = jax.value_and_grad(loss_fn)(p)` avoids running the forward pass twice.
3. **Update all parameters functionally**: `jax.tree.map(lambda param, g: param - lr * g, p, grads)` applies the SGD step to every leaf in `params` and returns a new parameter dict.
4. **JIT the update step**: Decorating `update` with `@jax.jit` compiles the forward pass, backward pass, and parameter update into a single XLA call.
