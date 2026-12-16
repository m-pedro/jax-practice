import jax
import jax.numpy as jnp


def straight_through_sign(x: jax.Array) -> jax.Array:
    """Return +1 for x >= 0 and -1 for x < 0, with an identity gradient (STE)."""
    hard = jnp.where(x >= 0.0, 1.0, -1.0)
    return x + jax.lax.stop_gradient(hard - x)


@jax.custom_vjp
def safe_log1pexp(x: jax.Array) -> jax.Array:
    """Compute log(1 + exp(x)) with a numerically stable custom backward pass."""
    return jnp.logaddexp(0.0, x)


def _safe_log1pexp_fwd(x: jax.Array):
    return safe_log1pexp(x), x


def _safe_log1pexp_bwd(res: jax.Array, g: jax.Array):
    x = res
    return (g * jax.nn.sigmoid(x),)


safe_log1pexp.defvjp(_safe_log1pexp_fwd, _safe_log1pexp_bwd)
