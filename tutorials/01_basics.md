# Tutorial 1: Immutability & Explicit PRNG (`ex01_basics.py`)

JAX follows a functional programming model so its compiler (XLA) can safely trace, optimize, and parallelize your code. Two differences from NumPy show up immediately:

## 1. Immutable Arrays (`.at[].set`)

In-place mutation like `arr[1] = 99.0` raises a `TypeError` in JAX. Instead, use the `.at` index-update syntax, which returns a new array:

```python
updated = arr.at[idx].set(value)
```

Under `@jax.jit`, XLA fuses or reuses the underlying buffer in-place automatically when the original array is no longer needed—so you get functional safety without extra memory copies.

## 2. Explicit PRNG Keys (`jax.random.split`)

NumPy hides a global mutable random state, which breaks reproducibility under parallel execution. JAX requires you to pass an explicit key and split it before every random draw:

```python
key = jax.random.key(seed)
k1, k2 = jax.random.split(key)
a = jax.random.normal(k1, shape)
b = jax.random.normal(k2, shape)
```

Never reuse the same key twice—reusing a key produces identical random numbers.
