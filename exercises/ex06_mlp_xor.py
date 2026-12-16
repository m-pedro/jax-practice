import jax
import jax.numpy as jnp


def init_mlp(key: jax.Array, hidden_dim: int = 8) -> dict[str, jax.Array]:
    """Initialize a 2-layer MLP for 2D -> 1D binary classification."""
    k1, k2 = jax.random.split(key)
    return {
        "w1": jax.random.normal(k1, (2, hidden_dim)) * 0.5,
        "b1": jnp.zeros((hidden_dim,)),
        "w2": jax.random.normal(k2, (hidden_dim, 1)) * 0.5,
        "b2": jnp.zeros((1,)),
    }


def forward(params: dict[str, jax.Array], x: jax.Array) -> jax.Array:
    """Forward pass returning probabilities in (0, 1)."""
    h = jnp.tanh(x @ params["w1"] + params["b1"])
    logits = h @ params["w2"] + params["b2"]
    return jax.nn.sigmoid(logits)


def train_xor(steps: int = 1000, lr: float = 0.2, seed: int = 0):
    """Train the MLP on XOR using jax.value_and_grad inside lax.scan."""
    xs = jnp.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    ys = jnp.array([[0.0], [1.0], [1.0], [0.0]])

    params = init_mlp(jax.random.key(seed))

    def loss_fn(p):
        preds = jnp.clip(forward(p, xs), 1e-6, 1.0 - 1e-6)
        return -jnp.mean(ys * jnp.log(preds) + (1.0 - ys) * jnp.log(1.0 - preds))

    @jax.jit
    def run_training(init_params):
        def body(p, _):
            loss, grads = jax.value_and_grad(loss_fn)(p)
            new_p = jax.tree.map(lambda w, g: w - lr * g, p, grads)
            return new_p, loss

        return jax.lax.scan(body, init_params, None, length=steps)

    final_params, losses = run_training(params)
    return final_params, losses
