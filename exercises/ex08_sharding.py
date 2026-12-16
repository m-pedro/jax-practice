import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np


def make_data_mesh() -> Mesh:
    """Create a 1D device mesh named 'data' across all available devices."""
    devices = np.array(jax.devices())
    return Mesh(devices, axis_names=("data",))


def shard_batch(x: jax.Array, mesh: Mesh) -> jax.Array:
    """Shard a 2D batch (N, D) across the 'data' axis while replicating D."""
    sharding = NamedSharding(mesh, P("data", None))
    return jax.device_put(x, sharding)


def sharded_matmul(x: jax.Array, w: jax.Array, mesh: Mesh) -> jax.Array:
    """Run a data-parallel matmul: x is sharded on rows, w is replicated."""
    x_sharding = NamedSharding(mesh, P("data", None))
    w_sharding = NamedSharding(mesh, P(None, None))

    x_sharded = jax.device_put(x, x_sharding)
    w_replicated = jax.device_put(w, w_sharding)

    @jax.jit
    def matmul(a: jax.Array, b: jax.Array) -> jax.Array:
        return a @ b

    return matmul(x_sharded, w_replicated)
