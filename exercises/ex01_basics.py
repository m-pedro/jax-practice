import jax
import jax.numpy as jnp


def update_index(arr: jax.Array, idx: int, value: float) -> jax.Array:
    """Return a new array with arr[idx] replaced (JAX arrays are immutable)."""
    return arr.at[idx].set(value)


def sample_two_normals(seed: int, shape: tuple[int, ...]) -> tuple[jax.Array, jax.Array]:
    """Split a PRNG key to draw two independent normal tensors."""
    key = jax.random.key(seed)
    k1, k2 = jax.random.split(key)
    return jax.random.normal(k1, shape), jax.random.normal(k2, shape)
