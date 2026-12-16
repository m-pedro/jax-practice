# Tutorial 5: Control Flow Under `jit` (`ex05_control_flow.py`)

When `@jax.jit` traces a function, it replaces concrete numbers with abstract **Tracers** (shape + dtype only). Because of this:

1. A Python `if x == 0:` raises a `TracerBoolConversionError`—the tracer has no concrete value at compile time.
2. A Python `for` loop with 1,000 iterations gets **unrolled** into 1,000 separate ops in the XLA graph, making compilation slow.

## The JAX Solution: `jax.lax`

- **`jax.lax.cond(pred, true_fn, false_fn, operand)`**: Compiles both branches and selects one at runtime.
- **`jax.lax.scan(step_fn, init_carry, xs)`**: Compiles the loop body *once* and runs it efficiently on-device, threading a `carry` state across steps.
