import jax
import jax.numpy as jnp


@jax.jit
def safe_reciprocal(x: jax.Array) -> jax.Array:
    """Use lax.cond to branch on a traced value without breaking jit."""
    return jax.lax.cond(
        x == 0.0,
        lambda _: jnp.array(0.0),
        lambda v: 1.0 / v,
        operand=x,
    )


@jax.jit
def cumulative_sum(xs: jax.Array) -> jax.Array:
    """Compute a running sum using lax.scan instead of a Python for-loop."""
    def step(carry: jax.Array, x: jax.Array):
        new_carry = carry + x
        return new_carry, new_carry

    _, ys = jax.lax.scan(step, jnp.array(0.0), xs)
    return ys
