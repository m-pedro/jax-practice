# Tutorial 4: Pytrees (`ex04_pytrees.py`)

In JAX, model weights are rarely a single flat array—they are nested Python containers (dicts, lists, tuples) holding `jax.Array` leaves. JAX calls any such nested structure a **pytree**.

## Key Functions

- **`jax.tree.leaves(tree)`**: Extracts a flat list of all array leaves. Useful for counting total parameters or computing a global L2 norm.
- **`jax.tree.map(fn, tree1, tree2)`**: Applies `fn` element-wise across matching leaves of one or more pytrees with the same structure.

## Why It Matters

`jax.grad` returns gradients with the exact same pytree structure as your input `params`. That lets you write a complete optimizer step in one line:

```python
new_params = jax.tree.map(lambda p, g: p - lr * g, params, grads)
```
