# Tutorial 6: 2-Layer MLP on XOR (`ex06_mlp_xor.py`)

This exercise combines every core JAX primitive into a self-contained neural network:

1. **Explicit PRNG**: `jax.random.split` generates independent keys for each layer's weights.
2. **Pytree Parameters**: Weights and biases live in a plain Python `dict` (`w1`, `b1`, `w2`, `b2`).
3. **Autodiff**: `jax.value_and_grad(loss_fn)(p)` computes binary cross-entropy loss and gradients for every parameter in one pass.
4. **Compiled Training Loop**: Wrapping the update step in `jax.lax.scan` inside `@jax.jit` compiles the entire 1,000-step training loop into a single XLA call—eliminating Python overhead between steps.
