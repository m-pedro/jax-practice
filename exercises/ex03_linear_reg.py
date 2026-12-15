import jax
import jax.numpy as jnp


def fit_line(
    x: jax.Array,
    y: jax.Array,
    lr: float = 0.05,
    steps: int = 300,
) -> tuple[float, float]:
    """Fit y = w * x + b using jax.value_and_grad and jax.jit."""
    params = {"w": jnp.array(0.0), "b": jnp.array(0.0)}

    def loss_fn(p: dict[str, jax.Array]) -> jax.Array:
        preds = p["w"] * x + p["b"]
        return jnp.mean((preds - y) ** 2)

    @jax.jit
    def update(p: dict[str, jax.Array]) -> dict[str, jax.Array]:
        _, grads = jax.value_and_grad(loss_fn)(p)
        return jax.tree.map(lambda param, g: param - lr * g, p, grads)

    for _ in range(steps):
        params = update(params)

    return float(params["w"]), float(params["b"])
