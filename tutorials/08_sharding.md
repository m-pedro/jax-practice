# Tutorial 8: Multi-Device Sharding (`ex08_sharding.py`)

JAX's modern parallelism model (`jax.sharding`) lets you write standard single-device code while XLA's **GSPMD** compiler automatically partitions arrays and inserts cross-device communication.

## Simulating Multiple Devices on a Laptop

You don't need a multi-GPU node to practice sharding. Set `XLA_FLAGS` **before** importing JAX to split your CPU into virtual devices:

```bash
XLA_FLAGS="--xla_force_host_platform_device_count=4" python -m pytest -v
```

## Core Building Blocks

1. **`Mesh(devices, axis_names=("data",))`**: Arranges your physical or simulated devices into a named N-dimensional grid.
2. **`PartitionSpec("data", None)`** (aliased as `P`): Maps each tensor dimension to a mesh axis (`"data"` splits that dimension; `None` replicates it across all devices).
3. **`NamedSharding(mesh, spec)` + `jax.device_put(x, sharding)`**: Places each slice of `x` onto its assigned device.

## Data-Parallel Matmul

When `x` has sharding `P("data", None)` and weights `w` are replicated `P(None, None)`, running `x @ w` inside `@jax.jit` computes each device's slice locally with zero cross-device communication, and the output automatically inherits `P("data", None)` sharding.
