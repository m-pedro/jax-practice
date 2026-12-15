import jax
import jax.numpy as jnp


@jax.jit
def relu(x: jax.Array) -> jax.Array:
    """JIT-compiled ReLU activation."""
    return jnp.maximum(0.0, x)


def polynomial_grad(x: float) -> float:
    """Compute d/dx of f(x) = 3x^2 + 2x + 1 using jax.grad."""
    f = lambda t: 3.0 * t**2 + 2.0 * t + 1.0
    return float(jax.grad(f)(x))


def batched_dot(a: jax.Array, b: jax.Array) -> jax.Array:
    """Vectorize a 1D dot product across a batch dimension using jax.vmap."""
    return jax.vmap(jnp.dot)(a, b)
