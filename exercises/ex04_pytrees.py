import jax
import jax.numpy as jnp


def count_params(tree) -> int:
    """Return the total number of scalar parameters in any nested pytree."""
    return sum(leaf.size for leaf in jax.tree.leaves(tree))


def l2_norm(tree) -> float:
    """Compute the global L2 norm across all leaves in a pytree."""
    sq_sum = sum(jnp.sum(leaf**2) for leaf in jax.tree.leaves(tree))
    return float(jnp.sqrt(sq_sum))


def sgd_step(params, grads, lr: float = 0.01):
    """Apply one SGD update to every leaf in a parameter pytree."""
    return jax.tree.map(lambda p, g: p - lr * g, params, grads)
